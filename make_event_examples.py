"""2023 deprem görüntülerinden uygulama için örnek sahneler (evaluate_event.py'nin görüntüleri gerekir).

Her kentten, gerçekte kapanan yolların en yoğun olduğu 1024×1024 piksellik (625 m) pencere kesilir ve xBD biçiminde bir etiket yazılır:
uzman derecesi olan ayak izleri (Copernicus EMS), derecesizler "un-classified" ve "closures" altında uzmanların işaretlediği kapalı yollar.
Model bu görüntüleri eğitimde görmemiştir. Görüntüler: Maxar Open Data (CC BY-NC 4.0); ayak izleri: OpenStreetMap (ODbL).

  python make_event_examples.py --raw data/event_raw --out data/examples
"""
import argparse
import gzip
import json
import os

import cv2
import numpy as np
from pyproj import Transformer

from evaluate_roads import load

SUB, SIZE = {0: "un-classified", 1: "no-damage", 2: "major-damage", 3: "destroyed"}, 1024
NAMES = {"AOI04": "kahramanmaras-earthquake-2023", "AOI05": "malatya-earthquake-2023"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="AOI04_pre.jpg, AOI04_post.jpg, … (evaluate_event.py ile aynı klasör)")
    ap.add_argument("--event", default="data/event")
    ap.add_argument("--roads", default="data/roads")
    ap.add_argument("--out", default="data/examples")
    a = ap.parse_args()
    for aoi, name in NAMES.items():
        e, r = json.loads(gzip.open(os.path.join(a.event, f"{aoi}.json.gz"), "rb").read()), load(aoi, a.roads)
        img = {k: cv2.imread(os.path.join(a.raw, f"{aoi}_{k}.jpg")) for k in ("pre", "post")}
        (x0, _, _, y1), gsd = e["box"], e["gsd"]
        px = lambda q: np.stack([(q[:, 0] - x0) / gsd, (y1 - q[:, 1]) / gsd], 1)
        poly, grade = [px(np.asarray(b["xy"])) for b in e["buildings"]], np.array([b["grade"] for b in e["buildings"]])
        mid = np.array([p.mean(0) for p in poly])
        roads = [px(np.asarray(l.coords)) for l, y in zip(r["lines"], r["y"]) if y]
        half = np.array([px(np.asarray(l.interpolate(.5, normalized=True).coords))[0] for l, y in zip(r["lines"], r["y"]) if y])
        H, W = img["post"].shape[:2]
        inside = lambda P, x, y, m=20: ((P > (x + m, y + m)) & (P < (x + SIZE - m, y + SIZE - m))).all(1)
        # her kapalı yol 1, uzman derecesi olan her bina 0,1 puan
        _, x, y = max((inside(half, x, y).sum() + 0.1 * inside(mid[grade > 0], x, y).sum(), x, y)
                      for y in range(0, H - SIZE, 64) for x in range(0, W - SIZE, 64))
        ll = Transformer.from_crs(e["crs"], 4326, always_xy=True).transform
        lnglat = lambda P: np.stack(ll(x0 + P[:, 0] * gsd, y1 - P[:, 1] * gsd), 1).round(7)
        wkt = lambda P: "POLYGON ((" + ", ".join(f"{u:.7g} {v:.7g}" if abs(u) > 180 else f"{u:.7f} {v:.7f}" for u, v in P) + "))"
        F = {"xy": [], "lng_lat": []}
        for i in np.flatnonzero(inside(mid, x, y, 0)):
            p = np.vstack([poly[i], poly[i][:1]]) if (poly[i][0] != poly[i][-1]).any() else poly[i]
            prop = {"feature_type": "building", "subtype": SUB[int(grade[i])], "uid": f"{aoi}-{i}"}
            F["xy"].append({"properties": prop, "wkt": "POLYGON ((" + ", ".join(f"{u:.2f} {v:.2f}" for u, v in p - (x, y)) + "))"})
            F["lng_lat"].append({"properties": prop, "wkt": wkt(lnglat(p))})
        lab = {"features": F, "closures": [lnglat(q).tolist() for q, k in zip(roads, inside(half, x, y, 0)) if k],
               "metadata": {"disaster": name, "roads_date": "2023-02-05", "width": SIZE, "height": SIZE, "gsd": gsd, "window": [int(x), int(y)],
                            "source": "Maxar Open Data (CC BY-NC 4.0); Copernicus EMS EMSR648; OpenStreetMap contributors"}}
        os.makedirs(a.out, exist_ok=True)
        for k in img:
            cv2.imwrite(os.path.join(a.out, f"{name}_{k}_disaster.png"), img[k][y:y + SIZE, x:x + SIZE])
        json.dump(lab, open(os.path.join(a.out, f"{name}_post_disaster.json"), "w"), ensure_ascii=False)
        n = np.bincount(grade[inside(mid, x, y, 0)], minlength=4)
        print(name, "pencere", (int(x), int(y)), "bina", len(F["xy"]), "dereceli", n[1:].tolist(), "kapalı yol", len(lab["closures"]))


if __name__ == "__main__":
    main()
