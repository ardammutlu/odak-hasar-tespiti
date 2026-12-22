"""Uzun eğitimden önce kısa ölçüm: bu GPU'da bir tohum yaklaşık kaç saat sürer? Yarı duyarlık (AMP)
sonucu değiştiriyor mu? Rastgele ağırlıklı modellerle ölçer; test setine bakmaz."""
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch.utils.data import DataLoader

from odak.data import XBDTiles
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


def step_time(model, teacher, N=60, warm=15):
    ds = XBDTiles(prep, "train", samples_per_epoch=(N + warm) * c["batch"], cache=cache)
    dl = DataLoader(ds, batch_size=c["batch"], num_workers=os.cpu_count())
    model.cuda().train()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], 1e-4)
    sc = torch.amp.GradScaler("cuda")
    for i, b in enumerate(dl):
        if i == warm:
            torch.cuda.synchronize()
            t = time.time()
        b = {k: v.cuda() for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.float16):
            seg, d = model(b["pre"], b["post"])
        seg, d = seg.float(), d.float()
        loss = building_loss(seg, b["bld"]) + (ce4_loss(d, b["dmg4"]) + 1e-6 * model.kl() if teacher
                                               else ce_damage_loss(d, b["y"], b["dmask"]))
        opt.zero_grad()
        sc.scale(loss).backward()
        sc.step(opt)
        sc.update()
    torch.cuda.synchronize()
    return (time.time() - t) / N


teacher = BayeSiamTeacher().make_bayesian(moped=True)
print("GPU:", torch.cuda.get_device_name(0), "·", n)
st, ss = step_time(teacher, True), step_time(SiameseFastSCNN(head="ce"), False)
x = torch.randn(16, 3, 256, 256)
mc_mean(teacher, x, x, 3, True)
t = time.time()
mc_mean(teacher, x, x, 20, True)
torch.cuda.synchronize()
tp = (time.time() - t) / 20
# AMP farkı, iki tam duyarlıklı koşunun kendi rastgele örnekleme farkından büyük olmamalı
amp_, fp1, fp2 = (mc_mean(teacher, x, x, 30, m)[1] for m in (True, False, False))

h = {"öğretmen": (c["seg"] + c["det"] + c["bayes"]) * c["steps"] * st,
     "yumuşak etiket": n["train"] * (c["Tsoft"] * tp + 0.15),
     "4 öğrenci": 4 * c["student"] * c["steps"] * ss,
     "tam test": n["test"] * (c["Tteach"] * tp + 4 * 0.4)}
print(f"adım: öğretmen {st:.3f} sn, öğrenci {ss:.3f} sn · öğretmen MC geçişi (16 karo) {tp:.3f} sn")
print(f"AMP farkı {(amp_ - fp1).abs().mean():.4f} · yalnızca rastgelelik {(fp1 - fp2).abs().mean():.4f} (yakın olmalı)")
print("Kaba tahmin (erken durdurma olmazsa, doğrulama hariç):")
for k, v in h.items():
    print(f"  {k:15s} {v / 3600:4.1f} saat")
print(f"  1 tohum ≈ {sum(h.values()) / 3600:.1f} saat · 3 tohum ≈ {3 * sum(h.values()) / 3600:.1f} saat")
