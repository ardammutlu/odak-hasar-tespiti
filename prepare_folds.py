"""Daha çok afetle eğitim: xBD'nin eğitim bölümüne EBD'nin 12 afetinin yarısı katılır, model öbür yarısında sınanır; sonra yarılar yer
değiştirir. Böylece her EBD afeti, onu hiç görmemiş ama daha çok afet görmüş bir modelle sınanmış olur.

Katlar sonuçlara bakılmadan belirlendi: afetler türe göre (kasırga, yanardağ, öbürleri), tür içinde alfabetik dizildi ve sırayla
bir A'ya bir B'ye dağıtıldı. 2023 Türkiye depremi yalnızca B katının eğitiminde vardır; Kahramanmaraş ve Malatya sınaması A ile yapılır.

  python prepare_folds.py --ebd /content/ebd --prep /content/prep4 --cache /content/work/cache4 --out /content/kat
  for k in A B; do python run_v2.py --seed 11 --store <depo>/kat/$k --prep4 /content/kat/$k/prep --work /content/kat/$k/work --targets <xBD>/test/targets --only m1_ce; done

Çıktı (<out>/<kat>/): prep/ (index.csv, masks/: xBD'nin üç bölümü + EBD'nin eğitim afetleri), work/cache4 (xBD'nin hazır görüntü deposuna
bağlantılar), yeni/ (sınama afetleri; afet başına, öbür modellerin sınandığı aynı 300 çift). Kopya görüntü yazılmaz.
"""
import argparse
import csv
import glob
import json
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

KAT = {"A": ["hurricane-delta", "hurricane-ian", "hurricane-irma", "mount-semeru-eruption", "tonga-volcano", "pakistan-flooding"],
       "B": ["hurricane-dorian", "hurricane-ida", "hurricane-laura", "stvincent-volcano", "earthquake-turkey", "texas-tornadoes"]}


def bagla(src, dst):
    if not os.path.lexists(dst):
        os.symlink(os.path.abspath(src), dst)


def yaz(path, rows):
    alan = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=alan, restval="")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ebd", required=True, help="prepare_ebd.py çıktısı")
    ap.add_argument("--prep", required=True, help="prepare_xbd.py --classes 4 çıktısı")
    ap.add_argument("--cache", default=None, help="xBD'nin hazır görüntü deposu (varsa yeniden üretilmez)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-event", type=int, default=300)
    a = ap.parse_args()
    xbd = [{**r, "area": 1} for r in csv.DictReader(open(os.path.join(a.prep, "index.csv")))]
    ebd = sorted(csv.DictReader(open(os.path.join(a.ebd, "prep4", "index.csv"))), key=lambda r: r["stem"])
    ad = np.array([r["disaster"] for r in ebd])
    if set(ad) - set(sum(KAT.values(), [])):
        raise SystemExit(f"Kata atanmamış afet: {set(ad) - set(sum(KAT.values(), []))}")
    rng = np.random.default_rng(0)  # evaluate_full.py ve evaluate_buildings.py --per-event ile aynı seçim
    secili = {i for u in np.unique(ad) for i in rng.permutation(np.flatnonzero(ad == u))[:a.per_event]}
    for kat, afet in KAT.items():
        d = os.path.join(a.out, kat)
        for k in ("prep/masks", "work/cache4", "yeni"):
            os.makedirs(os.path.join(d, k), exist_ok=True)
        ek = [r for r in ebd if r["disaster"] in afet and sum(int(r[f"px_{k}"]) for k in range(1, 5))]  # yalnızca bina içeren çiftler

        def maske(r):
            src, dst = os.path.join(a.ebd, "prep4", "masks", f"{r['stem']}_dmg.png"), os.path.join(d, "prep", "masks", r["stem"])
            m = cv2.imread(src, cv2.IMREAD_GRAYSCALE)
            bagla(src, dst + "_dmg.png")
            cv2.imwrite(dst + "_bld.png", (m > 0).astype(np.uint8))
            return m.size / 1024 ** 2

        with ThreadPoolExecutor(8) as ex:
            alan = list(ex.map(maske, ek))
        for p in glob.glob(os.path.join(a.prep, "masks", "*.png")):
            bagla(p, os.path.join(d, "prep", "masks", os.path.basename(p)))
        for p in glob.glob(os.path.join(a.cache, "*.npy")) if a.cache else []:
            bagla(p, os.path.join(d, "work", "cache4", os.path.basename(p)))
        satir = [{"stem": r["stem"], "split": "train", "img_dir": r["img_dir"], "label": "", "disaster": r["disaster"], "region": r["region"],
                  "px_no": r["px_1"], "px_dmg": int(r["px_2"]) + int(r["px_3"]), "px_des": r["px_4"], "px_uncl": r["px_uncl"], "area": s}
                 for r, s in zip(ek, alan)]
        yaz(os.path.join(d, "prep", "index.csv"), xbd + satir)
        yaz(os.path.join(d, "yeni", "index.csv"), [r for i, r in enumerate(ebd) if i in secili and r["disaster"] not in afet])
        bagla(os.path.join(a.ebd, "prep4", "masks"), os.path.join(d, "yeni", "masks"))
        n = sum(r["split"] == "train" for r in xbd)
        json.dump({"egitim": afet, "sinama": sorted(set(ad) - set(afet)), "xbd_cift": n, "ebd_cift": len(ek), "ebd_alan": sum(alan)},
                  open(os.path.join(d, "kat.json"), "w"), indent=1)
        print(f"{kat}: xBD {n} çift + EBD {len(ek)} çift (alanı {sum(alan):.0f} xBD çifti kadar): {', '.join(afet)}", flush=True)


if __name__ == "__main__":
    main()
