"""xBD -> eğitim maskeleri + bölümleme listesi.

xBD klasör yapısı (xview2.org'dan indirilen):
  <xbd>/train|tier3|test|hold/images/<olay>_<id>_{pre,post}_disaster.png
  <xbd>/train|tier3|test|hold/labels/<olay>_<id>_{pre,post}_disaster.json

Çıktı (--out, varsayılan data/xbd_prep):
  masks/<stem>_bld.png  : bina ayak izi (0/1)
  masks/<stem>_dmg.png  : 0 arka plan, 1 hasarsız, 2 hasarlı (minor+major), 3 yıkık, 255 sınıflandırılmamış
                          (--classes 4: 1 hasarsız, 2 az hasarlı, 3 ağır hasarlı, 4 yıkık)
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
SUB4 = {"no-damage": 1, "minor-damage": 2, "major-damage": 3, "destroyed": 4, "un-classified": 255}  # xView2'nin resmî dereceleri


def rasterize(label_path: str | dict, size=(1024, 1024), sub=SUB):
    lab = label_path if isinstance(label_path, dict) else json.load(open(label_path))
    bld = np.zeros(size, np.uint8)
    dmg = np.zeros(size, np.uint8)
    feats = lab["features"]["xy"]
    # Önce sınıflandırılmamışlar, sonra artan hasar: çakışmada daha ağır sınıf kalır
    cls_of = lambda f: sub.get(f["properties"].get("subtype", "no-damage"), 1)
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


def tile_geo(label_path: str):
    """Karonun merkezi ve boyutu (enlem/boylam). Piksel ↔ enlem/boylam köşe eşleşmelerinden afin
    dönüşüm; yeterli bina köşesi yoksa None. Dönüş: (lon, lat, |dlon|, |dlat|)."""
    f = json.load(open(label_path))["features"]
    P, G = [], []
    for a, b in list(zip(f["xy"], f["lng_lat"]))[:60]:
        p, g = wkt.loads(a["wkt"]), wkt.loads(b["wkt"])
        p, g = getattr(p, "geoms", [p])[0], getattr(g, "geoms", [g])[0]
        if len(p.exterior.coords) == len(g.exterior.coords):
            P += [c[:2] for c in p.exterior.coords]
            G += [c[:2] for c in g.exterior.coords]
    if len(P) < 3:
        return None
    A = np.c_[np.asarray(P), np.ones(len(P))]
    if np.linalg.matrix_rank(A) < 3:
        return None
    M, *_ = np.linalg.lstsq(A, np.asarray(G), rcond=None)
    lon, lat = np.array([512, 512, 1]) @ M
    dlon, dlat = 1024 * np.abs(M[:2]).max(0)
    return float(lon), float(lat), float(dlon), float(dlat)


def region_of(stem: str, disaster: str, geo, cell_km: float) -> str:
    """Yaklaşık cell_km x cell_km'lik coğrafi hücre. Konumu bilinmeyen (binasız) karo kendi bölgesidir."""
    if geo is None:
        return f"{disaster}|?{stem}"
    lat0 = geo[1]
    kx, ky = 111.32 * np.cos(np.radians(round(lat0))), 110.57
    return f"{disaster}|{int(np.floor(geo[0] * kx / cell_km))}_{int(np.floor(lat0 * ky / cell_km))}"


def overlap_report(rows: list[dict]) -> dict:
    """Test ve eğitim karolarının yerde ne kadar örtüştüğü (veri sızıntısı denetimi)."""
    by = defaultdict(list)
    for r in rows:
        if r["split"] != "test" and r["lon"] != "":
            by[r["disaster"], r["split"]].append((r["lon"], r["lat"]))
    out = {"test": 0, "konumlu": 0, "ortusen_%10+": 0, "ortusen_%50+": 0, "stems_%10+": []}
    for r in rows:
        if r["split"] != "test":
            continue
        out["test"] += 1
        T = by.get((r["disaster"], "train"), []) + by.get((r["disaster"], "val"), [])
        if r["lon"] == "" or not T:
            continue
        out["konumlu"] += 1
        d = np.abs(np.asarray(T) - [r["lon"], r["lat"]]) / [r["dlon"], r["dlat"]]
        ov = float((np.clip(1 - d[:, 0], 0, 1) * np.clip(1 - d[:, 1], 0, 1)).max())
        out["ortusen_%10+"] += ov > 0.1
        out["ortusen_%50+"] += ov > 0.5
        if ov > 0.1:
            out["stems_%10+"].append(r["stem"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xbd", required=True, help="xBD kök klasörü")
    ap.add_argument("--out", default="data/xbd_prep")
    ap.add_argument("--train-splits", nargs="+", default=["train", "tier3"])
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--disasters", nargs="*", default=None, help="Yalnızca bu olaylar (boşsa hepsi)")
    ap.add_argument("--max-per-disaster", type=int, default=0, help="Olay başına en fazla görüntü (0 = sınırsız)")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=11, help="Bölümleme tohumu (eğitim tohumundan bağımsız)")
    ap.add_argument("--val-mode", choices=["random", "region"], default="random",
                    help="region: doğrulama, eğitimden coğrafi olarak ayrı hücrelerden seçilir")
    ap.add_argument("--cell-km", type=float, default=2.0, help="region kipinde hücre kenarı")
    ap.add_argument("--classes", type=int, choices=[3, 4], default=3, help="4: az ve ağır hasar ayrı (resmî xView2 puanı için)")
    a = ap.parse_args()
    sub, top = (SUB, 3) if a.classes == 3 else (SUB4, 4)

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

    plan, geo = [], {}
    for split in a.train_splits:
        for disaster, its in collect(split).items():
            rng.shuffle(its)
            if a.max_per_disaster:
                its = its[: a.max_per_disaster]
            n_val = max(1, int(len(its) * a.val_frac)) if len(its) > 1 else 0
            if a.val_mode == "region":
                cells = defaultdict(list)
                for it in its:
                    geo[it[0]] = tile_geo(it[1])
                    cells[region_of(it[0], disaster, geo[it[0]], a.cell_km)].append(it)
                keys = sorted(cells)
                rng.shuffle(keys)
                val = []
                for c in keys:  # hedefi aşmayan hücreleri ekle; tek büyük hücre tüm afeti yutmasın
                    if len(val) + len(cells[c]) <= max(n_val, 1):
                        val += cells[c]
                if not val and len(keys) > 1:
                    val = min((cells[c] for c in keys), key=len)
                vs = {i[0] for i in val}
                its, n_val = val + [i for i in its if i[0] not in vs], len(val)
            plan += [("val", disaster, i) for i in its[:n_val]]
            plan += [("train", disaster, i) for i in its[n_val:]]
    for disaster, its in collect(a.test_split).items():
        if a.max_per_disaster:
            its = sorted(its)[: max(1, a.max_per_disaster // 4)]
        plan += [("test", disaster, i) for i in its]

    if not plan:
        raise SystemExit(f"Hiç görüntü bulunamadı. --xbd yolunu kontrol edin: {a.xbd}")

    def geo_cols(stem, disaster, lp):
        g = geo.get(stem) or tile_geo(lp)
        lon, lat, dlon, dlat = g or ("", "", "", "")
        return {"region": region_of(stem, disaster, g, a.cell_km), "lon": lon, "lat": lat, "dlon": dlon, "dlat": dlat}

    for k, (split, disaster, (stem, lp, img_dir)) in enumerate(plan):
        bld, dmg = rasterize(lp, sub=sub)
        cv2.imwrite(os.path.join(a.out, "masks", f"{stem}_bld.png"), bld)
        cv2.imwrite(os.path.join(a.out, "masks", f"{stem}_dmg.png"), dmg)
        rows.append({"stem": stem, "split": split, "img_dir": os.path.abspath(img_dir), "label": os.path.abspath(lp),
                     "disaster": disaster, **geo_cols(stem, disaster, lp), "px_no": int((dmg == 1).sum()), "px_dmg": int(((dmg >= 2) & (dmg < top)).sum()),
                     "px_des": int((dmg == top).sum()), "px_uncl": int((dmg == 255).sum())})
        if (k + 1) % 200 == 0:
            print(f"{k + 1}/{len(plan)}")
    with open(os.path.join(a.out, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    by = defaultdict(int)
    for r in rows:
        by[r["split"]] += 1
    ov = overlap_report(rows)
    json.dump(ov, open(os.path.join(a.out, "overlap.json"), "w"), indent=1)
    print("Test–eğitim yer örtüşmesi:", {k: v for k, v in ov.items() if not k.startswith("stems")})
    print("Bitti:", dict(by), "->", os.path.join(a.out, "index.csv"))


if __name__ == "__main__":
    main()
