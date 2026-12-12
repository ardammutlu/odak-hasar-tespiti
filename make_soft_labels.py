"""Öğretmenin 100 MC örneklemesinden öğrenci için yumuşak etiketler (2209-A Bölüm 2.3.1, 1. aşama).

Her eğitim görüntüsü için 256x256 çakışmasız karolarda öğretmen T kez örneklenir; bina koşullu
hasar olasılıklarının ortalamasından eşik olasılıkları [P(y>hasarsız), P(y>hasarlı)] hesaplanır ve
uint8 olarak <out>/<stem>.npz'ye yazılır (thr: 2x1024x1024, bld: 1024x1024).

  python make_soft_labels.py --teacher runs/teacher_bayes/best.pt --out data/soft/teacher --T 100
"""
import argparse
import csv
import os
import time

import cv2
import numpy as np
import torch

from odak.checkpoint import load_model
from odak.inference import mc_forward, pick_device, preprocess

ap = argparse.ArgumentParser()
ap.add_argument("--teacher", required=True)
ap.add_argument("--prep", default="data/xbd_prep")
ap.add_argument("--out", default="data/soft/teacher")
ap.add_argument("--splits", nargs="+", default=["train"])
ap.add_argument("--T", type=int, default=100)
ap.add_argument("--tile", type=int, default=256)
ap.add_argument("--device", default=None)
ap.add_argument("--overwrite", action="store_true")
a = ap.parse_args()

device = a.device or pick_device()
model, meta = load_model(a.teacher, device)
if meta.get("arch") != "teacher":
    print("UYARI: --teacher bir öğretmen kontrol noktası değil.")
os.makedirs(a.out, exist_ok=True)
rows = [r for r in csv.DictReader(open(os.path.join(a.prep, "index.csv"))) if r["split"] in a.splits]
t0 = time.time()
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
