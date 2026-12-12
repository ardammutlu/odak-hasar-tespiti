"""xBD -> eğitim maskeleri + bölümleme listesi.

xBD klasör yapısı (xview2.org'dan indirilen):
  <xbd>/train|tier3|test|hold/images/<olay>_<id>_{pre,post}_disaster.png
  <xbd>/train|tier3|test|hold/labels/<olay>_<id>_{pre,post}_disaster.json

Çıktı (--out, varsayılan data/xbd_prep):
  masks/<stem>_bld.png  : bina ayak izi (0/1)
  masks/<stem>_dmg.png  : 0 arka plan, 1 hasarsız, 2 hasarlı (minor+major), 3 yıkık, 255 sınıflandırılmamış
  index.csv             : stem, split(train/val/test), img_dir, disaster, sınıf piksel sayıları

Bölümleme: resmi xBD 'test' -> test (Tablo 5 ile karşılaştırma için). train+tier3 -> her olaydan
%10 doğrulama (seed 11). Not: Hertel vd. Tablo 4'te olay başına %20'lik kendi bölümlemelerini
kullanır (ek materyal); bu fark makalede belirtilmelidir.

Örnek (küçük alt küme, hızlı deney):
  python prepare_xbd.py --xbd /veri/xbd --disasters mexico-earthquake palu-tsunami hurricane-michael \
      --max-per-disaster 300
"""
import argparse
import csv
import glob
import json
import os
import random
from collections import defaultdict

import cv2
import numpy as np
from shapely import wkt

SUB = {"no-damage": 1, "minor-damage": 2, "major-damage": 2, "destroyed": 3, "un-classified": 255}


def rasterize(label_path: str, size=(1024, 1024)):
    lab = json.load(open(label_path))
    bld = np.zeros(size, np.uint8)
    dmg = np.zeros(size, np.uint8)
    feats = lab["features"]["xy"]
    # Önce sınıflandırılmamışlar, sonra artan hasar: çakışmada daha ağır sınıf kalır
    cls_of = lambda f: SUB.get(f["properties"].get("subtype", "no-damage"), 1)
    order = sorted(feats, key=lambda f: -1 if cls_of(f) == 255 else cls_of(f))
    for f in order:
        if f["properties"].get("feature_type", "building") != "building":
            continue
        g = wkt.loads(f["wkt"])
        polys = getattr(g, "geoms", [g])
        cls = cls_of(f)
        for p in polys:
            pts = np.round(np.asarray(p.exterior.coords)).astype(np.int32)
            if len(pts) < 3:
                continue
            cv2.fillPoly(bld, [pts], 1)
            cv2.fillPoly(dmg, [pts], int(cls))
    return bld, dmg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xbd", required=True, help="xBD kök klasörü")
    ap.add_argument("--out", default="data/xbd_prep")
    ap.add_argument("--train-splits", nargs="+", default=["train", "tier3"])
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--disasters", nargs="*", default=None, help="Yalnızca bu olaylar (boşsa hepsi)")
    ap.add_argument("--max-per-disaster", type=int, default=0, help="Olay başına en fazla görüntü (0 = sınırsız)")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()

    os.makedirs(os.path.join(a.out, "masks"), exist_ok=True)
    rng = random.Random(a.seed)
    rows = []

    def collect(split):
        items = defaultdict(list)
        for lp in sorted(glob.glob(os.path.join(a.xbd, split, "labels", "*_post_disaster.json"))):
            stem = os.path.basename(lp)[: -len("_post_disaster.json")]
            disaster = stem.rsplit("_", 1)[0]
            if a.disasters and disaster not in a.disasters:
                continue
            img_dir = os.path.join(a.xbd, split, "images")
            if not os.path.exists(os.path.join(img_dir, f"{stem}_pre_disaster.png")):
                continue
            items[disaster].append((stem, lp, img_dir))
        return items

    plan = []
    for split in a.train_splits:
        for disaster, its in collect(split).items():
            rng.shuffle(its)
            if a.max_per_disaster:
                its = its[: a.max_per_disaster]
            n_val = max(1, int(len(its) * a.val_frac)) if len(its) > 1 else 0
            plan += [("val", disaster, i) for i in its[:n_val]]
            plan += [("train", disaster, i) for i in its[n_val:]]
    for disaster, its in collect(a.test_split).items():
        if a.max_per_disaster:
            its = sorted(its)[: max(1, a.max_per_disaster // 4)]
        plan += [("test", disaster, i) for i in its]

    if not plan:
        raise SystemExit(f"Hiç görüntü bulunamadı. --xbd yolunu kontrol edin: {a.xbd}")
    for k, (split, disaster, (stem, lp, img_dir)) in enumerate(plan):
        bld, dmg = rasterize(lp)
        cv2.imwrite(os.path.join(a.out, "masks", f"{stem}_bld.png"), bld)
        cv2.imwrite(os.path.join(a.out, "masks", f"{stem}_dmg.png"), dmg)
        rows.append({"stem": stem, "split": split, "img_dir": os.path.abspath(img_dir), "label": os.path.abspath(lp),
                     "disaster": disaster, "px_no": int((dmg == 1).sum()), "px_dmg": int((dmg == 2).sum()),
                     "px_des": int((dmg == 3).sum()), "px_uncl": int((dmg == 255).sum())})
        if (k + 1) % 200 == 0:
            print(f"{k + 1}/{len(plan)}")
    with open(os.path.join(a.out, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    by = defaultdict(int)
    for r in rows:
        by[r["split"]] += 1
    print("Bitti:", dict(by), "->", os.path.join(a.out, "index.csv"))


if __name__ == "__main__":
    main()
