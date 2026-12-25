"""Aşırı örneklemenin sınıf oranlarını ne kadar kaydırdığını ölçer ve düzeltme çarpanlarını yazar.

Eğitimde hasarlı bölgeler daha sık kırpılır (odak/data.py). Bu, seyrek sınıfları öğrenmeyi kolaylaştırır ama modele
"hasarlı" ve "yıkık" sınıflarını gerçekte olduğundan sık gösterir. Çıkarımda bu kayma geri alınır:
    p'(y|x) ∝ p(y|x) · π_doğal(y) / π_örneklenen(y)
Yalnızca eğitim bölümü kullanılır; doğrulama ya da test etiketiyle ayarlanan bir değer yoktur.

  python class_prior.py --prep data/xbd_prep --cache work/cache --out prior.json
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np

from odak.data import XBDTiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="data/xbd_prep")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8000, help="Örneklenecek kırpma sayısı")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(os.path.join(a.prep, "index.csv"))) if r["split"] == "train"]
    ds = XBDTiles(a.prep, "train", samples_per_epoch=a.n, cache=a.cache)
    count = lambda g: np.bincount(g[(g >= 1) & (g < 255)].ravel(), minlength=5).astype(float)
    nat = sum(count(cv2.imread(os.path.join(a.prep, "masks", f"{r['stem']}_dmg.png"), 0)) for r in rows)
    ds._rng = np.random.default_rng(a.seed)
    smp = sum(count(ds[i]["raw"][..., 7].numpy()) for i in range(a.n))
    K = int(np.flatnonzero(nat)[-1])  # 3 ya da 4 hasar sınıfı
    nat, smp = nat[1:K + 1] / nat.sum(), smp[1:K + 1] / smp.sum()
    w = nat / smp
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"natural": nat.tolist(), "sampled": smp.tolist(), "w": (w / w[0]).tolist(), "n": a.n, "seed": a.seed},
              open(a.out, "w"), indent=1)
    print("Bina piksellerinin payı (hasarsızdan yıkığa) %: doğal", np.round(100 * nat, 1),
          "· örneklenen", np.round(100 * smp, 1), "· çarpan", np.round(w / w[0], 3))


if __name__ == "__main__":
    main()
