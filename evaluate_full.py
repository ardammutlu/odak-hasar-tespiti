"""Tam test seti değerlendirmesi. evaluate.py'den farkı: görüntü başına istatistik saklar; böylece güven
aralığı, afet bazında sonuç ve eşleştirilmiş karşılaştırma sonradan (journal_stats.py) hesaplanabilir.
ECE/NLL örneklenmez, bütün geçerli bina piksellerinden hesaplanır.

  python evaluate_full.py --model runs/x/best.pt --out results/journal/seed11/s1.npz --T 10
"""
import argparse
import csv
import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from odak.checkpoint import load_model
from odak.inference import from_tiles, mc_mean, pick_device, to_tiles
from odak.metrics import confusion4

BINS = 15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prep", default="data/xbd_prep")
    ap.add_argument("--split", default="test")
    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    device = a.device or pick_device()
    model, meta = load_model(a.model, device)
    rows = sorted((r for r in csv.DictReader(open(os.path.join(a.prep, "index.csv"))) if r["split"] == a.split),
                  key=lambda r: r["stem"])
    stems = np.array([r["stem"] for r in rows])
    N = len(rows)
    R = {"cm": np.zeros((N, 4, 4), np.int64),       # satır: gerçek, sütun: tahmin
         "bins": np.zeros((N, BINS, 3)),            # adet, güven toplamı, doğru sayısı
         "nll": np.zeros(N), "done": np.zeros(N, bool)}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if os.path.exists(a.out):
        try:
            old = np.load(a.out)
            if np.array_equal(old["stems"], stems) and int(old["T"]) == a.T:
                R = {k: old[k].copy() for k in R}
                print(f"Devam: {int(R['done'].sum())}/{N} hazır")
        except Exception:
            print("Eski dosya okunamadı, baştan başlanıyor")

    def save():
        with open(a.out, "wb") as f:
            np.savez_compressed(f, stems=stems, disaster=[r["disaster"] for r in rows],
                                region=[r.get("region", r["stem"]) for r in rows], T=a.T, **R)

    def read(i):
        r = rows[i]
        rd = lambda s: to_tiles(cv2.cvtColor(cv2.imread(os.path.join(r["img_dir"], f"{r['stem']}_{s}_disaster.png")),
                                             cv2.COLOR_BGR2RGB))
        return i, rd("pre"), rd("post"), cv2.imread(os.path.join(a.prep, "masks", f"{r['stem']}_dmg.png"), 0)

    todo = [i for i in range(N) if not R["done"][i]]
    t0 = time.time()
    with ThreadPoolExecutor(2) as ex:
        ahead = [ex.submit(read, i) for i in todo[:4]]
        for k in range(len(todo)):
            i, pre, post, gt = ahead.pop(0).result()
            if k + 4 < len(todo):
                ahead.append(ex.submit(read, todo[k + 4]))
            torch.manual_seed(a.seed * 100_003 + i)  # görüntü başına tohum: devam edilince de aynı sonuç
            H, W = gt.shape
            m = (gt >= 1) & (gt <= 3)
            t = pre.shape[-1]
            must = torch.from_numpy(m.reshape(H // t, t, W // t, t).any((1, 3)).ravel())
            b, c = mc_mean(model, pre, post, a.T, a.amp, must)
            b = from_tiles(b[:, None], H, W)[0]
            c = from_tiles(c, H, W)
            pred = torch.where(b > 0.5, c.argmax(0) + 1, 0).cpu().numpy()
            R["cm"][i] = confusion4(gt, pred)
            if m.any():
                p = c.cpu().numpy()[:, m]
                y = gt[m].astype(np.int64) - 1
                conf, hit = p.max(0), p.argmax(0) == y
                j = np.clip(np.ceil(conf * BINS).astype(int) - 1, 0, BINS - 1)  # (alt, üst] aralıkları
                R["bins"][i] = np.stack([np.bincount(j, minlength=BINS), np.bincount(j, conf, BINS),
                                         np.bincount(j, hit, BINS)], 1)
                R["nll"][i] = -np.log(p[y, np.arange(len(y))] + 1e-12).sum()
            R["done"][i] = True
            if (k + 1) % a.save_every == 0:
                save()
            if (k + 1) % 50 == 0 or k + 1 == len(todo):
                el = (time.time() - t0) / (k + 1)
                print(f"{k + 1}/{len(todo)} · {el:.2f} sn/görüntü · kalan ≈ {el * (len(todo) - k - 1) / 60:.0f} dk", flush=True)
    save()
    print("Bitti:", a.out)


if __name__ == "__main__":
    main()
