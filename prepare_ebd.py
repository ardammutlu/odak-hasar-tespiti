"""EBD veri setini (12 afet, hiçbiri xBD'de yok) evaluate_full.py'nin beklediği düzene çevirir: eğitilmiş modeller, uyarlanmadan,
hiç görmedikleri olaylarda sınanır (run_v2.py --unseen).

EBD: Wang, Wu, Zhang ve Xia (2025), Journal of Remote Sensing 5:0733; veri: https://doi.org/10.6084/m9.figshare.25285009
512x512 görüntü çiftleri (Maxar Open Data) ve dört hasar derecesi. Etiketler, xBD ile ön eğitilmiş bir modelin çıktısının insan
denetimiyle düzeltilmesiyle üretilmiştir; elle çizilmiş referans sayılmaz. Konum bilgisi yayımlanmamıştır.

  python prepare_ebd.py --out /content/ebd --events EARTHQUAKE-TURKEY HURRICANE-IDA
Çıktı (<out>): <afet>/images, prep4/ ve prep3/ (index.csv, masks/<ad>_dmg.png: 0 arka plan, dört ya da üç hasar sınıfı, 255 derecesi yok),
targets/<ad>_{pre,post}_disaster_target.png. Bölüm adı "test"tir; bitmiş afetler yeniden indirilmez.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

API = "https://api.figshare.com/v2/articles/25285009"
UC = np.arange(256, dtype=np.uint8)  # dört derece -> üç sınıf (az ve ağır hasar birleşir)
UC[3], UC[4] = 2, 3


def acik(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research)"}), timeout=120)


def indir(f, path):
    """Dosyayı indirir ve MD5 özetini doğrular; kopan bağlantıda baştan dener."""
    for n in range(4):
        try:
            h = hashlib.md5()
            with acik(f["download_url"]) as r, open(path, "wb") as o:
                while b := r.read(1 << 20):
                    o.write(b)
                    h.update(b)
            if h.hexdigest() == f["supplied_md5"]:
                return
            print(f"{f['name']}: MD5 tutmadı, yeniden deneniyor", flush=True)
        except OSError as e:
            print(f"{f['name']}: {e}, yeniden deneniyor", flush=True)
    raise SystemExit(f"İndirilemedi: {f['name']}")


def cevir(stem, d, out):
    """Bir çiftin maskelerini yazar; dizin satırını döndürür (boyutu 256'nın katı değilse ya da dosyası eksikse None)."""
    p = [os.path.join(d, k, f"{stem}_{t}_disaster.png") for k in ("masks", "images") for t in ("pre", "post")]
    if not all(map(os.path.exists, p)):
        return None
    pre, post = [m if m is None or m.ndim == 2 else m[..., 0] for m in (cv2.imread(q, cv2.IMREAD_UNCHANGED) for q in p[:2])]
    if pre is None or post is None or pre.shape != post.shape or pre.shape[0] % 256 or pre.shape[1] % 256:
        return None
    if post.max() > 4:
        raise SystemExit(f"Beklenmeyen hasar kodu: {stem} {np.unique(post)}")
    bina = pre > 0
    dmg = np.where(post > 0, post, np.where(bina, 255, 0)).astype(np.uint8)
    cv2.imwrite(os.path.join(out, "prep4", "masks", f"{stem}_dmg.png"), dmg)
    cv2.imwrite(os.path.join(out, "prep3", "masks", f"{stem}_dmg.png"), UC[dmg])
    cv2.imwrite(os.path.join(out, "targets", f"{stem}_pre_disaster_target.png"), bina.astype(np.uint8))
    cv2.imwrite(os.path.join(out, "targets", f"{stem}_post_disaster_target.png"), post)
    n = np.bincount(post.ravel(), minlength=5)
    return {"stem": stem, "split": "test", "img_dir": os.path.abspath(os.path.join(d, "images")), "disaster": stem.rsplit("_", 1)[0].lower(),
            "region": stem, **{f"px_{k}": int(n[k]) for k in range(1, 5)}, "px_uncl": int((dmg == 255).sum()),
            "px_disi": int(((post > 0) & ~bina).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/ebd")
    ap.add_argument("--events", nargs="*", default=None, help="Afet adları (figshare'deki zip adları); boşsa on ikisi")
    ap.add_argument("--no-download", action="store_true", help="<out>/<afet>/ zaten açılmış")
    a = ap.parse_args()
    for d in ("prep3/masks", "prep4/masks", "targets"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    if a.no_download:
        files = {e: None for e in a.events or [os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(a.out, "*", "images"))]}
    else:
        with acik(API) as r:
            files = {f["name"][:-4]: f for f in json.load(r)["files"]}
        files = {e: files[e] for e in a.events or sorted(files, key=lambda e: files[e]["size"])}
    rows = []
    for e, f in files.items():
        d, kayit = os.path.join(a.out, e), os.path.join(a.out, e + ".json")
        if os.path.exists(kayit):
            rows += json.load(open(kayit))
            continue
        if f is not None:
            z = os.path.join(a.out, f["name"])
            print(f"{e}: {f['size'] / 1e9:.1f} GB indiriliyor", flush=True)
            indir(f, z)
            shutil.rmtree(d, ignore_errors=True)
            with zipfile.ZipFile(z) as q:
                q.extractall(a.out)
            os.remove(z)
        stems = sorted(os.path.basename(p)[:-len("_post_disaster.png")] for p in glob.glob(os.path.join(d, "images", "*_post_disaster.png")))
        with ThreadPoolExecutor(8) as ex:
            r = list(ex.map(lambda s: cevir(s, d, a.out), stems))
        ok = [x for x in r if x]
        json.dump(ok, open(kayit, "w"))
        px = {k: sum(x[k] for x in ok) for k in ok[0] if k.startswith("px_")} if ok else {}
        print(f"{e}: {len(ok)} çift ({len(r) - len(ok)} atlandı), binalı {sum(any(x[f'px_{k}'] for k in range(1, 5)) for x in ok)} · piksel {px}", flush=True)
        rows += ok
    if not rows:
        raise SystemExit("Hazır çift yok")
    for k in ("prep3", "prep4"):
        with open(os.path.join(a.out, k, "index.csv"), "w", newline="") as o:
            w = csv.DictWriter(o, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"Bitti: {len(files)} afet, {len(rows)} çift -> {a.out}")


if __name__ == "__main__":
    main()
