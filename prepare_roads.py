"""Yol riski kuralının gerçek olayla ölçümü için veri: 6 Şubat 2023 depremleri, Copernicus EMS EMSR648.

Kaynaklar (oturum gerektirmez):
  - Copernicus EMS Rapid Mapping EMSR648 vektör paketleri: uzmanların işaretlediği bina hasarı, yol ağı ve
    "Blocked road / interruption" noktaları (© European Union, Copernicus Emergency Management Service)
  - OpenStreetMap bina ayak izleri, 20 Mart 2023 tarihli durum (© OpenStreetMap katkıcıları, ODbL), Overpass API

Her kent için data/roads/<AOI>.json.gz yazar: kavşaklar arası yol parçaları (UTM 37N, metre), genişlik, uzman
"kapalı" işareti ve yıkık/hasarlı bina poligonları. Hazır dosyalar depoda olduğundan bu adım yalnızca veriyi
yeniden üretmek için gerekir.

Kullanım:  python prepare_roads.py --work data/roads_raw
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import os
import subprocess
import time
import zipfile

import numpy as np
import shapefile  # pyshp
from pyproj import Transformer
from shapely.geometry import LineString, Polygon, shape
from shapely.ops import transform
from shapely.strtree import STRtree

S3 = "https://cems-mapping-website.s3.eu-west-1.amazonaws.com/static/activations/EMSR648/"
CITIES = {"AOI04": ("Kahramanmaraş", "EMSR648_AOI04_GRA_MONIT01_r1_RTP01_v1_vector.zip"),
          "AOI05": ("Malatya", "EMSR648_AOI05_GRA_PRODUCT_r1_VECTORS_v1_vector.zip"),
          "AOI18": ("Kırıkhan", "EMSR648_AOI18_GRA_PRODUCT_r1_RTP01_v1_vector.zip"),
          "AOI12": ("Erdemoğlu", "EMSR648_AOI12_GRA_MONIT01_r1_RTP01_v1_vector.zip"),
          "AOI20": ("Elbistan", "EMSR648_AOI20_GRA_MONIT01_r1_RTP01_v1_vector.zip")}
WIDTH_M = {"2111": 18, "21120": 14, "21121": 12, "21122": 7, "21123": 5, "21124": 5}  # EMS yol sınıfı -> genişlik
GRADE = {"Destroyed": 3, "Damaged": 2, "Possibly damaged": 2}
TO_UTM = Transformer.from_crs(4326, 32637, always_xy=True).transform
TO_LL = Transformer.from_crs(32637, 4326, always_xy=True).transform


def layer(folder: str, name: str):
    for p in glob.glob(os.path.join(folder, "**", f"*{name}*.shp"), recursive=True):
        for s in shapefile.Reader(p, encoding="utf-8", encodingErrors="replace").iterShapeRecords():
            if s.shape.shapeType:
                yield transform(TO_UTM, shape(s.shape.__geo_interface__)), s.record.as_dict()


def parts(g):
    return list(g.geoms) if g.geom_type.startswith("Multi") else [g]


def split_at_junctions(roads):
    """Yol çizgilerini ortak köşelerden (kavşaklardan) böler: demodaki OSMnx kenarlarıyla aynı birim."""
    seen, L = collections.Counter(), []
    for g, w in roads:
        for l in parts(g):
            xy = [(round(x, 2), round(y, 2)) for x, y in np.asarray(l.coords)[:, :2]]
            xy = [p for i, p in enumerate(xy) if i == 0 or p != xy[i - 1]]
            if len(xy) > 1:
                L.append((xy, w))
                seen.update(set(xy))
                seen.update([xy[0], xy[-1]])
    out = []
    for xy, w in L:
        s = [xy[0]]
        for p in xy[1:]:
            s.append(p)
            if seen[p] >= 2 or p == xy[-1]:
                out.append((s, w))
                s = [p]
    return out


def osm_buildings(points, path):
    """Hasar noktalarını kapsayan alandaki OSM bina poligonları (Overpass; sunucu doluysa bekleyip dener)."""
    if not os.path.exists(path):
        ll = np.array([TO_LL(p.x, p.y) for p in points])
        (w, s), (e, n) = ll.min(0) - 1e-3, ll.max(0) + 1e-3
        box = f"({s:.5f},{w:.5f},{n:.5f},{e:.5f})"
        q = (f'[out:json][timeout:120][date:"2023-03-20T00:00:00Z"];(way["building"]{box};'
             f'way["destroyed:building"]{box};);out tags geom qt;')
        for k in range(8):
            r = subprocess.run(["curl", "-s", "--compressed", "-m", "170", "-A", "odak-road-validation/1.0", "--data-urlencode",
                                "data=" + q, "https://overpass-api.de/api/interpreter"], capture_output=True)
            try:
                assert json.loads(r.stdout)["elements"]
                with open(path, "wb") as f:
                    f.write(r.stdout)
                break
            except (ValueError, AssertionError, KeyError):
                time.sleep(20 * 2 ** min(k, 4))
    P = []
    with open(path) as f:
        for e in json.load(f)["elements"]:
            if len(e.get("geometry") or []) > 3:
                q = Polygon([TO_UTM(v["lon"], v["lat"]) for v in e["geometry"]]).buffer(0)
                if 10 < q.area < 20000:
                    P.append(q)
    return P


def build(aoi: str, work: str) -> dict:
    name, pack = CITIES[aoi]
    folder = os.path.join(work, "_".join(pack.split("_")[:4]))
    if not glob.glob(os.path.join(folder, "**", "*.shp"), recursive=True):
        os.makedirs(folder, exist_ok=True)
        z = folder + ".zip"
        subprocess.run(["curl", "-s", "-f", "-o", z, S3 + pack], check=True)
        zipfile.ZipFile(z).extractall(folder)
    blocked = [g for g, d in layer(folder, "ancillaryCrisisInfoP") if "road" in str(d.get("obj_desc")).lower()]
    roads = [(g, WIDTH_M.get(str(d["info"]).split("-")[0], 7)) for g, d in layer(folder, "transportationL")
             if "211" in d["obj_type"]]
    bld = [(g, GRADE[d["damage_gra"]]) for g, d in layer(folder, "builtUp") if d["damage_gra"] in GRADE]
    seg = split_at_junctions(roads)
    lines = [LineString(s) for s, _ in seg]
    tree, hit = STRtree(lines), collections.Counter()
    for b in blocked:  # işaret, 12 m içindeki en yakın yol parçasına bağlanır
        i = int(tree.nearest(b))
        if lines[i].distance(b) <= 12:
            hit[i] += 1
    matched = None
    if bld[0][0].geom_type == "Point":  # nokta işaretler: 8 m içindeki OSM ayak izi, yoksa 8 m yarıçaplı daire
        pts = [g for g, _ in layer(folder, "builtUp")]
        F = osm_buildings(pts, os.path.join(work, f"{aoi}_osm.json"))
        t, out, matched = STRtree(F), [], 0
        for p, k in bld:
            i = int(t.nearest(p))
            ok = F[i].distance(p) <= 8
            matched += ok
            out.append((F[i] if ok else p.buffer(8), k))
        bld = out
    xy = lambda c: [[round(float(x), 1), round(float(y), 1)] for x, y in np.asarray(c)[:, :2]]
    return {"aoi": aoi, "name": name, "crs": "EPSG:32637", "n_marks": len(blocked), "n_marks_used": sum(hit.values()),
            "footprint_match": None if matched is None else round(matched / len(bld), 3),
            "segments": [{"xy": xy(s), "w": w, "blocked": int(hit[i] > 0)} for i, (s, w) in enumerate(seg)],
            "buildings": [{"xy": xy(max(parts(g), key=lambda q: q.area).exterior.coords), "cls": k} for g, k in bld]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="data/roads_raw")
    ap.add_argument("--out", default="data/roads")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    for c in CITIES:
        d = build(c, a.work)
        with gzip.GzipFile(os.path.join(a.out, f"{c}.json.gz"), "wb", mtime=0) as f:
            f.write(json.dumps(d, ensure_ascii=False, separators=(",", ":")).encode())
        n = collections.Counter(b["cls"] for b in d["buildings"])
        print(f"{c} {d['name']}: {len(d['segments'])} yol parçası, {sum(s['blocked'] for s in d['segments'])} kapalı "
              f"({d['n_marks_used']}/{d['n_marks']} işaret), {n[3]} yıkık, {n[2]} hasarlı, ayak izi eşleşmesi {d['footprint_match']}",
              flush=True)
