"""Öğretmenin 100 MC örneklemesinden öğrenci için yumuşak etiketler (2209-A Bölüm 2.3.1, 1. aşama).

Her eğitim görüntüsü için 256x256 çakışmasız karolarda öğretmen T kez örneklenir; bina koşullu
hasar olasılıklarının ortalamasından eşik olasılıkları [P(y>hasarsız), P(y>hasarlı)] hesaplanır ve
uint8 olarak <out>/<stem>.npz'ye yazılır (thr: 2x1024x1024, bld: 1024x1024).

  python make_soft_labels.py --teacher runs/teacher_bayes/best.pt --out data/soft/teacher --T 100

--sparse: KD kaybı yalnızca geçerli bina piksellerinde hesaplandığı için yalnızca o pikseller saklanır
(<out>/<stem>.npy, uint8 [K-1,n]; sıra: maskenin satır-sütun sırası). Dosyalar ~10 kat küçülür.
--mirror: her --part görüntüde bir tar parçası kalıcı klasöre yazılır; yeniden başlatınca oradan devam eder.
"""
import argparse
import csv
import glob
import os
import tarfile
import time

import cv2
import numpy as np
import torch

from odak.checkpoint import load_model
from odak.inference import from_tiles, mc_forward, mc_mean, pick_device, preprocess, to_tiles
from odak.losses import class_probs_to_thresholds as thr_of

ap = argparse.ArgumentParser()
ap.add_argument("--teacher", required=True)
ap.add_argument("--prep", default="data/xbd_prep")
ap.add_argument("--out", default="data/soft/teacher")
ap.add_argument("--splits", nargs="+", default=["train"])
ap.add_argument("--T", type=int, default=100)
ap.add_argument("--tile", type=int, default=256)
ap.add_argument("--device", default=None)
ap.add_argument("--overwrite", action="store_true")
ap.add_argument("--sparse", action="store_true")
ap.add_argument("--bld", action="store_true", help="--sparse ile: öğretmenin bina olasılığını da sakla (<stem>_bld.png)")
ap.add_argument("--views", action="store_true", help="Her MC geçişinde farklı yön ve karo ızgarası (bkz. mc_mean)")
ap.add_argument("--amp", action="store_true")
ap.add_argument("--mirror", default=None)
ap.add_argument("--part", type=int, default=300)
ap.add_argument("--seed", type=int, default=11)
a = ap.parse_args()
torch.manual_seed(a.seed)

device = a.device or pick_device()
model, meta = load_model(a.teacher, device)
if not meta["trained"]:
    raise SystemExit("Ağırlık bulunamadı: " + a.teacher)
if meta.get("arch") != "teacher" and meta.get("net", "fast") != "convnext_tiny":
    print("UYARI: --teacher bir öğretmen kontrol noktası değil.")
K = getattr(model, "num_classes", 3)
if K != 3 and not (a.sparse and a.views):
    ap.error("dört dereceli öğretmen için --sparse --views gerekir")
os.makedirs(a.out, exist_ok=True)
rows = [r for r in csv.DictReader(open(os.path.join(a.prep, "index.csv"))) if r["split"] in a.splits]
t0 = time.time()

if a.sparse:
    rd = lambda r, s: cv2.cvtColor(cv2.imread(os.path.join(r["img_dir"], f"{r['stem']}_{s}_disaster.png")), cv2.COLOR_BGR2RGB)
    if a.mirror:
        os.makedirs(a.mirror, exist_ok=True)
        for p in sorted(glob.glob(os.path.join(a.mirror, "part_*.tar"))):
            try:
                with tarfile.open(p) as t:
                    t.extractall(a.out, filter="data")
            except (tarfile.TarError, EOFError, OSError):
                print("Bozuk parça atlandı:", p)
    todo = [r for r in rows if a.overwrite or not os.path.exists(os.path.join(a.out, f"{r['stem']}.npy"))]
    print(f"{len(rows) - len(todo)}/{len(rows)} hazır · {len(todo)} üretilecek", flush=True)
    new = []

    def flush():
        if a.mirror and new:
            p = os.path.join(a.mirror, f"part_{int(time.time())}.tar")
            with tarfile.open(p, "w") as t:
                for f in new:
                    t.add(f, arcname=os.path.basename(f))
            new.clear()

    for k, r in enumerate(todo):
        dmg = cv2.imread(os.path.join(a.prep, "masks", f"{r['stem']}_dmg.png"), cv2.IMREAD_GRAYSCALE)
        m = (dmg >= 1) & (dmg <= K)
        vec = np.zeros((K - 1, int(m.sum())), np.uint8)
        if a.bld or a.views:
            H, W = dmg.shape
            b, c = mc_mean(model, to_tiles(rd(r, "pre"), a.tile), to_tiles(rd(r, "post"), a.tile), a.T, a.amp,
                           grid=(H // a.tile, W // a.tile) if a.views else None)
            q8 = lambda x: (from_tiles(x, H, W).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
            vec = q8(thr_of(c))[:, m]
            if a.bld:
                p = os.path.join(a.out, f"{r['stem']}_bld.png")
                cv2.imwrite(p, q8(b[:, None])[0], [cv2.IMWRITE_PNG_COMPRESSION, 1])
                new.append(p)
        # Yalnızca bina içeren karolar öğretmenden geçer
        need = () if a.bld or a.views else np.flatnonzero(m.reshape(dmg.shape[0] // a.tile, a.tile, -1, a.tile).any((1, 3)).ravel())
        if len(need):
            _, c = mc_mean(model, to_tiles(rd(r, "pre"), a.tile)[need], to_tiles(rd(r, "post"), a.tile)[need], a.T, a.amp)
            full = torch.zeros((dmg.size // a.tile ** 2, 2, a.tile, a.tile), device=c.device)
            full[torch.as_tensor(need, device=c.device)] = thr_of(c)
            vec = (from_tiles(full, *dmg.shape).cpu().numpy()[:, m] * 255).round().clip(0, 255).astype(np.uint8)
        dst = os.path.join(a.out, f"{r['stem']}.npy")
        np.save(dst, vec)
        new.append(dst)
        if (k + 1) % a.part == 0:
            flush()
        if (k + 1) % 50 == 0 or k + 1 == len(todo):
            el = (time.time() - t0) / (k + 1)
            print(f"{k + 1}/{len(todo)} · {el:.2f} sn/görüntü · kalan ≈ {el * (len(todo) - k - 1) / 60:.0f} dk", flush=True)
    flush()
    open(os.path.join(a.out, "DONE"), "w").write("ok")
    rows = []

for k, r in enumerate(rows):
    dst = os.path.join(a.out, f"{r['stem']}.npz")
    if os.path.exists(dst) and not a.overwrite:
        continue
    pre = cv2.cvtColor(cv2.imread(os.path.join(r["img_dir"], f"{r['stem']}_pre_disaster.png")), cv2.COLOR_BGR2RGB)
    post = cv2.cvtColor(cv2.imread(os.path.join(r["img_dir"], f"{r['stem']}_post_disaster.png")), cv2.COLOR_BGR2RGB)
    H, W = pre.shape[:2]
    thr = np.zeros((2, H, W), np.float32)
    bld = np.zeros((H, W), np.float32)
    for y in range(0, H, a.tile):
        for x in range(0, W, a.tile):
            sl = (slice(y, y + a.tile), slice(x, x + a.tile))
            bT, cT, _ = mc_forward(model, preprocess(pre[sl]), preprocess(post[sl]), a.T, batched=True)
            c = cT.mean(0).numpy()  # 3,h,w
            thr[0][sl] = c[1] + c[2]
            thr[1][sl] = c[2]
            bld[sl] = bT.mean(0).numpy()
    np.savez_compressed(dst, thr=(thr * 255).round().astype(np.uint8), bld=(bld * 255).round().astype(np.uint8))
    if (k + 1) % 20 == 0 or k + 1 == len(rows):
        el = time.time() - t0
        print(f"{k + 1}/{len(rows)} · {el / (k + 1):.1f} sn/görüntü · kalan ≈ {el / (k + 1) * (len(rows) - k - 1) / 60:.0f} dk",
              flush=True)
print("Bitti:", a.out)
