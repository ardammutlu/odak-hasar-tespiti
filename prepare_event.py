"""Görülmemiş olay sınaması için veri: 6 Şubat 2023 depremleri, Kahramanmaraş ve Malatya (xBD'de bulunmayan bir olay).

Kaynaklar (oturum gerektirmez):
  - Maxar Open Data Program, "Kahramanmaras-turkey-earthquake-23" (CC BY-NC 4.0): öncesi ve sonrası görüntü. Yalnızca
    gereken pencerenin 0,61 m'lik özet katmanı okunur; iki kent için toplam ≈65 MB iner.
  - OpenStreetMap bina ayak izleri (© OpenStreetMap katkıcıları, ODbL), 20 Mart 2023 durumu
  - Copernicus EMS EMSR648 bina dereceleri (© European Union); prepare_roads.py ile aynı paketler

Yazdıkları: <work>/<AOI>_pre.jpg, <work>/<AOI>_post.jpg (öncesine hizalı) ve <out>/<AOI>.json.gz (pencere, ayak izleri,
uzman derecesi: 0 derecelenmemiş, 1 görünür hasar yok, 2 hasarlı ya da olası hasarlı, 3 yıkık).

  python prepare_event.py --work data/event_raw --out data/event
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import io
import json
import os
import ssl
import time
import urllib.request

import cv2
import numpy as np
import shapely
import tifffile
from PIL import Image
from shapely.strtree import STRtree

import prepare_roads as pr

BASE = "https://maxar-opendata.s3.amazonaws.com/events/Kahramanmaras-turkey-earthquake-23/ard/37/"
MAL = ("031131312231", "031131312233", "031131312320", "031131312322")
KAH = ("031131233233", "031133011011")
# kent: UTM 37N penceresi (m), öncesi ve sonrası için (tarih, katalog no) ve görüntü karoları
EVENTS = {"AOI04": dict(name="Kahramanmaraş", box=(314830, 4158740, 319740, 4163070), quads=KAH,
                        pre=[("2022-07-26", "10300100D797E100")],
                        post=[("2023-02-11", "10300100E19A4400"), ("2023-02-11", "10300100E291D100")]),
          "AOI05": dict(name="Malatya", box=(437000, 4243000, 441300, 4245700), quads=MAL,
                        pre=[("2021-08-18", "104001006D138700")], post=[("2023-02-10", "10300100E29F9100")])}
GRADE = {"Destroyed": 3, "Damaged": 2, "Possibly damaged": 2, "No visible damage": 1}
AGENT = {"User-Agent": "odak-event-test/1.0"}


def _context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


CTX = _context()


def fetch(url, a, b):
    for k in range(5):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={**AGENT, "Range": f"bytes={a}-{b - 1}"}),
                                          timeout=40, context=CTX).read()
        except OSError:
            if k == 4:
                raise
            time.sleep(1 + 2 * k)


class RangeFile(io.RawIOBase):
    """Uzak dosyayı 64 KB'lik bloklarla okur; tifffile yalnızca başlıkları istediği için dosyanın tamamı inmez."""
    BLOCK = 65536

    def __init__(self, url):
        head = urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=AGENT), timeout=40, context=CTX)
        self.url, self.pos, self.size, self.cache = url, 0, int(head.headers["Content-Length"]), {}

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, o, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + o
        return self.pos

    def readinto(self, buf):
        end = min(self.pos + len(buf), self.size)
        out = b""
        for k in range(self.pos // self.BLOCK, max(end - 1, self.pos) // self.BLOCK + 1):
            if k not in self.cache:
                self.cache[k] = fetch(self.url, k * self.BLOCK, min((k + 1) * self.BLOCK, self.size))
            out += self.cache[k][max(self.pos - k * self.BLOCK, 0):max(end - k * self.BLOCK, 0)]
        self.pos = end
        buf[:len(out)] = out
        return len(out)


def window(urls, x0, y0, x1, y1, level=1):
    """Bulut dostu GeoTIFF'lerden UTM penceresini okur; ilk dosyada veri yoksa sonraki doldurur. Dönüş: RGB, piksel boyu."""
    out, s = None, None
    for u in urls:
        pages = [p for p in tifffile.TiffFile(RangeFile(u)).pages if p.photometric.name != "MASK" and not p.subfiletype & 4]
        full, p = pages[0], pages[level]
        ox, oy = full.tags[33922].value[3:5]
        s = full.tags[33550].value[0] * full.imagewidth / p.imagewidth
        H, W = round((y1 - y0) / s), round((x1 - x0) / s)
        out = np.zeros((H, W, 3), np.uint8) if out is None else out
        tables, tw = (p.tags if 347 in p.tags else full.tags)[347].value, p.tilewidth
        nx, ny, cx, cy = -(-p.imagewidth // tw), -(-p.imagelength // tw), (x0 - ox) / s, (oy - y1) / s
        todo = [(i, j) for j in range(max(int(cy // tw), 0), min(int((cy + H) // tw) + 1, ny))
                for i in range(max(int(cx // tw), 0), min(int((cx + W) // tw) + 1, nx)) if p.databytecounts[j * nx + i]]

        def tile(ij):
            k = ij[1] * nx + ij[0]
            b = fetch(u, p.dataoffsets[k], p.dataoffsets[k] + p.databytecounts[k])
            return ij, np.asarray(Image.open(io.BytesIO(tables[:-2] + b[2:])).convert("RGB"))  # JPEG tabloları + karo

        with cf.ThreadPoolExecutor(8) as ex:
            for (i, j), a in ex.map(tile, todo):
                X, Y = round(i * tw - cx), round(j * tw - cy)
                a = a[max(0, -Y):H - Y, max(0, -X):W - X]
                q = out[max(Y, 0):max(Y, 0) + a.shape[0], max(X, 0):max(X, 0) + a.shape[1]]
                m = (q.max(2) < 8) & (a.max(2) >= 8)
                q[m] = a[m]
    return out, s


def offset(pre, post, n=512):
    """Sonrası görüntünün öncesine göre kayması (piksel): kenar haritalarında faz korelasyonu, güvenilir parçaların medyanı."""
    def edges(im):
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return np.minimum(cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)), 400)
    w, R = cv2.createHanningWindow((n, n), cv2.CV_32F), []
    for y in range(0, pre.shape[0] - n, n):
        for x in range(0, pre.shape[1] - n, n):
            a, b = pre[y:y + n, x:x + n], post[y:y + n, x:x + n]
            if max((a.max(2) < 8).mean(), (b.max(2) < 8).mean()) <= 0.05:
                (dx, dy), r = cv2.phaseCorrelate(edges(a), edges(b), w)
                R.append((dx, dy, r))
    R = np.array(R)
    return np.median(R[R[:, 2] > np.median(R[:, 2]), :2], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="data/event_raw")
    ap.add_argument("--roads-raw", default="data/roads_raw", help="prepare_roads.py --work klasörü (EMS paketleri)")
    ap.add_argument("--out", default="data/event")
    a = ap.parse_args()
    for d in (a.work, a.out):
        os.makedirs(d, exist_ok=True)
    for aoi, e in EVENTS.items():
        im = {}
        for k in ("pre", "post"):
            f = os.path.join(a.work, f"{aoi}_{k}.jpg")
            if not os.path.exists(f):
                im[k], gsd = window([f"{BASE}{q}/{d}/{c}-visual.tif" for d, c in e[k] for q in e["quads"]], *e["box"])
                if k == "post":
                    pre = im.get("pre")
                    pre = cv2.cvtColor(cv2.imread(os.path.join(a.work, f"{aoi}_pre.jpg")), cv2.COLOR_BGR2RGB) if pre is None else pre
                    dx, dy = offset(pre, im[k])
                    H, W = im[k].shape[:2]
                    im[k] = cv2.warpAffine(im[k], np.float32([[1, 0, -dx], [0, 1, -dy]]), (W, H))
                    print(f"{e['name']}: sonrası görüntü {dx:.1f}, {dy:.1f} piksel kaydırıldı")
                cv2.imwrite(f, cv2.cvtColor(im[k], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 93])
        size = Image.open(os.path.join(a.work, f"{aoi}_pre.jpg")).size
        x0, y0, x1, y1 = e["box"]
        gsd = (x1 - x0) / size[0]
        pack = pr.CITIES[aoi][1]
        marks = [(g, GRADE[d["damage_gra"]]) for g, d in pr.layer(os.path.join(a.roads_raw, "_".join(pack.split("_")[:4])), "builtUp")
                 if d["damage_gra"] in GRADE]
        inner = shapely.box(x0 + 30, y0 + 30, x1 - 30, y1 - 30)
        F = [f for f in pr.osm_buildings([g.representative_point() for g, _ in marks], os.path.join(a.roads_raw, f"{aoi}_osm.json"))
             if inner.contains(f)]
        F = [max(pr.parts(f), key=lambda q: q.area) for f in F]
        tree, grade = STRtree(F), np.zeros(len(F), int)
        for g, k in marks:  # uzman işareti: 8 m içindeki en yakın ayak izi
            p = g.representative_point()
            i = int(tree.nearest(p))
            if inner.contains(p) and F[i].distance(p) <= 8:
                grade[i] = max(grade[i], k)
        xy = lambda c: [[round(float(x), 1), round(float(y), 1)] for x, y in np.asarray(c)[:, :2]]
        d = {"aoi": aoi, "name": e["name"], "crs": "EPSG:32637", "box": e["box"], "gsd": gsd, "pre": e["pre"], "post": e["post"],
             "buildings": [{"xy": xy(f.exterior.coords), "grade": int(k)} for f, k in zip(F, grade)]}
        with gzip.GzipFile(os.path.join(a.out, f"{aoi}.json.gz"), "wb", mtime=0) as f:
            f.write(json.dumps(d, ensure_ascii=False, separators=(",", ":")).encode())
        print(f"{e['name']}: {size[0]}x{size[1]} piksel ({gsd:.2f} m), {len(F)} bina; dereceler", np.bincount(grade, minlength=4).tolist())


if __name__ == "__main__":
    main()
