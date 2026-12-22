"""Uzun eğitimden önce kısa ölçüm: bu GPU'da bir tohum yaklaşık kaç saat sürer? Yarı duyarlık (AMP)
sonucu değiştiriyor mu? Rastgele ağırlıklı modellerle ölçer; doğruluğa bakmaz."""
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from odak.data import XBDTiles, build_cache, to_device
from odak.inference import mc_mean
from odak.losses import building_loss, ce4_loss, ce_damage_loss
from odak.model import SiameseFastSCNN
from odak.teacher import BayeSiamTeacher
from run_seed import PRESETS

prep = sys.argv[1] if len(sys.argv) > 1 else "data/xbd_prep"
cache = sys.argv[2] if len(sys.argv) > 2 else "work/cache"
assert torch.cuda.is_available(), "GPU yok: Çalışma zamanı > Çalışma zamanı türünü değiştir > T4 GPU"
c = PRESETS["full"]
rows = list(csv.DictReader(open(os.path.join(prep, "index.csv"))))
n = {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}
print("GPU:", torch.cuda.get_device_name(0), "· CPU:", os.cpu_count(), "·", n, flush=True)
build_cache(prep, cache)


def loader(N):
    torch.manual_seed(0)
    ds = XBDTiles(prep, "train", samples_per_epoch=N * c["batch"], cache=cache)
    return DataLoader(ds, batch_size=c["batch"], num_workers=os.cpu_count(), pin_memory=True)


def load_time(N=150, warm=20):
    for i, b in enumerate(loader(N + warm)):
        if i == warm:
            t = time.time()
        to_device(b, "cuda")
    torch.cuda.synchronize()
    return (time.time() - t) / (N - 1)


def step_time(model, stage, N=60, warm=10):
    """Yalnızca GPU: aynı birkaç batch ile eğitim adımı ve ileri geçiş (doğrulama) süresi."""
    model.cuda().train()
    if stage == "det":
        model.unet.requires_grad_(False)
    params = model.unet.parameters() if stage == "seg" else [p for p in model.parameters() if p.requires_grad]
    opt, sc = torch.optim.Adam(params, 1e-5), torch.amp.GradScaler("cuda")

    def loss_of(b):
        with torch.autocast("cuda", dtype=torch.float16):
            out = (model.unet.seg(model.unet.enc(b["pre"])),) if stage == "seg" else model(b["pre"], b["post"])
        out = [o.float() for o in out]
        if stage == "det":
            return ce4_loss(out[1], b["dmg4"])
        l = building_loss(out[0], b["bld"])
        if stage == "bayes":
            l = l + ce4_loss(out[1], b["dmg4"]) + 1e-6 * model.kl()
        elif stage == "student":
            l = l + ce_damage_loss(out[1], b["y"], b["dmask"])
        return l

    res = []
    for train in (True, False):
        for i in range(N + warm):
            if i == warm:
                torch.cuda.synchronize()
                t = time.time()
            with torch.set_grad_enabled(train):
                l = loss_of(B[i % len(B)])
            if train:
                opt.zero_grad()
                sc.scale(l).backward()
                sc.step(opt)
                sc.update()
            l.item()
        torch.cuda.synchronize()
        res.append((time.time() - t) / N)
    model.requires_grad_(True)
    return res


B = [to_device(b, "cuda") for b in loader(4)]
ld = load_time()
det = BayeSiamTeacher()
st = {"seg": step_time(det, "seg"), "det": step_time(det, "det")}
teacher = det.make_bayesian(moped=True)
st["bayes"] = step_time(teacher, "bayes")
student = SiameseFastSCNN(head="ce")
st["student"] = step_time(student, "student")

x = torch.randn(16, 3, 256, 256)
mc_mean(teacher, x, x, 3, True)
torch.cuda.synchronize()


def mc_time(m, T):
    t = time.time()
    mc_mean(m, x, x, T, True)
    torch.cuda.synchronize()
    return (time.time() - t) / T


tp, sp = mc_time(teacher, 20), mc_time(student, 20)
amp_, fp1, fp2 = (mc_mean(teacher, x, x, 30, m)[1] for m in (True, False, False))

# Öğretmen yalnızca bina içeren karolarda örneklenir: gerçek maskelerden oran
frac = {}
for s in ("train", "test"):
    rs = [r for r in rows if r["split"] == s][::max(1, n[s] // 150)]
    frac[s] = np.mean([(cv2.imread(os.path.join(prep, "masks", r["stem"] + "_bld.png"), 0).reshape(4, 256, 4, 256) > 0)
                       .any((1, 3)).mean() for r in rs])

step = lambda s: max(st[s][0], ld)  # veri hazırlama ve GPU aynı anda çalışır; yavaş olan belirler
val = lambda s: n["val"] * max(st[s][1], ld)
h = {"öğretmen eğitimi": sum(c[s] * (c["steps"] * step(s) + val(s)) for s in ("seg", "det", "bayes")),
     "yumuşak etiket": n["train"] * (c["Tsoft"] * tp * frac["train"] + 0.1),
     "4 öğrenci": 4 * c["student"] * (c["steps"] * step("student") + val("student")),
     "tam test": n["test"] * (c["Tteach"] * tp * frac["test"] + 4 * c["T"] * sp + 5 * 0.1)}
print(f"veri hazırlama: {ld:.3f} sn/adım")
print("GPU adımı (eğitim / ileri): " + " · ".join(f"{k} {v[0]:.3f}/{v[1]:.3f}" for k, v in st.items()))
print(f"MC geçişi (16 karo): öğretmen {tp:.3f}, öğrenci {sp:.3f} sn · binalı karo oranı: eğitim {frac['train']:.2f}, test {frac['test']:.2f}")
print(f"AMP farkı {(amp_ - fp1).abs().mean():.4f} · yalnızca rastgelelik {(fp1 - fp2).abs().mean():.4f} (yakın olmalı)")
print("Kaba tahmin (erken durdurma olmazsa):")
for k, v in h.items():
    print(f"  {k:17s} {v / 3600:4.1f} saat")
print(f"  1 tohum ≈ {sum(h.values()) / 3600:.1f} saat · 3 tohum ≈ {3 * sum(h.values()) / 3600:.1f} saat")
