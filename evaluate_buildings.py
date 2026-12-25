"""Bina bazında olasılık tablosu: her binanın gerçek derecesi ve modelin ortalama olasılıkları tek satır.

evaluate_full.py toplam sayımları saklar; bu tablo ise ağ yeniden çalıştırılmadan bina düzeyinde her çözümlemeye yeter
(yıkık bina sayısı, etiketsiz doğruluk tahmini, bir afetin sınıf payına uyarlama, denetim eşiği). Olasılıklar düzeltmesizdir;
sınıf oranı düzeltmesi sonradan uygulanır. Çıkarım evaluate_full.py ile aynıdır (T geçiş, her geçişte farklı görünüm, aynı tohum).

  gercek  gerçek bina alanları: bitişik ve aynı dereceli pikseller, en az 16 piksel
  tahmin  modelin bulduğu bina alanları (bina olasılığı > 0,5): sahada, etiket yokken elde olan budur
Sütunlar: goruntu, derece (gerçek; tahminde alandaki en sık gerçek derece, 0 = zemin, 255 = değerlendirilmemiş), alan (piksel),
          bina (ortalama bina olasılığı), p (K derece), H (geçişlerin entropi ortalaması)

  python evaluate_buildings.py --model runs/x/best.pt --prep data/xbd_prep4 --split test --views --out results/buildings/test_11.npz
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from odak.adapt import EventAdapter, event_tiles
from odak.checkpoint import load_model
from odak.inference import from_tiles, mc_mean, pick_device, to_tiles

MIN_AREA = 16


def areas(lab, n, v):
    """Etiketli alanların pikselleri üzerinde ortalama. lab [H,W] 0..n (0 yok), v [C,H,W] -> alan [n], ortalama [n,C]."""
    m = lab > 0
    i = lab[m] - 1
    a = np.bincount(i, minlength=n)
    return a, np.stack([np.bincount(i, x[m], n) for x in v], 1) / np.maximum(a, 1)[:, None]


def true_areas(gt, K):
    lab, g = np.zeros(gt.shape, np.int32), []
    for k in range(1, K + 1):
        q, z = cv2.connectedComponents((gt == k).astype(np.uint8))
        lab += np.where(z > 0, z + len(g), 0)
        g += [k] * (q - 1)
    return lab, np.array(g, np.uint8)


def pred_areas(b, gt, K):
    n, lab = cv2.connectedComponents((b > 0.5).astype(np.uint8))
    g = np.where(gt > K, K + 1, gt).ravel()
    c = np.bincount(lab.ravel() * (K + 2) + g, minlength=n * (K + 2)).reshape(n, K + 2)[1:]
    top = np.where(c[:, 1:].sum(1) > 0, c[:, 1:].argmax(1) + 1, 0)  # bina pikseli varsa en sık derece
    return lab, np.where(top == K + 1, 255, top).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prep", default="data/xbd_prep4")
    ap.add_argument("--split", default="test")
    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--views", action="store_true")
    ap.add_argument("--per-event", type=int, default=0, help="Afet başına en çok bu kadar görüntü (sabit tohumla rastgele); 0: hepsi")
    ap.add_argument("--adapt", type=float, default=0.0, help="Afete etiketsiz uyarlama (evaluate_full.py ile aynı); 0: kapalı")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--save-every", type=int, default=1500)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    model, meta = load_model(a.model, a.device or pick_device())
    if not meta["trained"]:
        raise SystemExit("Ağırlık bulunamadı: " + " ".join(a.model))
    rows = sorted((r for r in csv.DictReader(open(os.path.join(a.prep, "index.csv"))) if r["split"] == a.split), key=lambda r: r["stem"])
    if a.per_event:
        r, ad = np.random.default_rng(0), np.array([q["disaster"] for q in rows])
        rows = [rows[i] for i in sorted(i for u in np.unique(ad) for i in r.permutation(np.flatnonzero(ad == u))[:a.per_event])]
    stems, K = np.array([r["stem"] for r in rows]), meta.get("classes", 3)
    names = ("goruntu", "derece", "alan", "bina", "p", "H")
    T = {s: {k: [] for k in names} for s in ("gercek", "tahmin")}
    start = 0
    if os.path.exists(a.out):
        z = np.load(a.out)
        if np.array_equal(z["stems"], stems) and int(z["T"]) == a.T and bool(z["views"]) == a.views and float(z["adapt"] if "adapt" in z.files else 0) == a.adapt:
            start = int(z["n"])
            T = {s: {k: [z[f"{s}_{k}"]] for k in names} for s in T}
            print(f"Devam: {start}/{len(rows)}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    def save(n):
        d = {f"{s}_{k}": np.concatenate(v) if v else np.zeros(0) for s, q in T.items() for k, v in q.items()}
        with open(a.out + ".yeni", "wb") as f:
            np.savez_compressed(f, stems=stems, disaster=[r["disaster"] for r in rows], region=[r.get("region", r["stem"]) for r in rows],
                                T=a.T, views=a.views, adapt=a.adapt, n=n, K=K, **d)
        os.replace(a.out + ".yeni", a.out)

    def read(i):
        r = rows[i]
        rd = lambda s: to_tiles(cv2.cvtColor(cv2.imread(os.path.join(r["img_dir"], f"{r['stem']}_{s}_disaster.png")), cv2.COLOR_BGR2RGB))
        return rd("pre"), rd("post"), cv2.imread(os.path.join(a.prep, "masks", f"{r['stem']}_dmg.png"), 0)

    adapter, events, current = EventAdapter(model, a.adapt) if a.adapt else None, np.array([r["disaster"] for r in rows]), None
    t0, ahead = time.time(), []
    with ThreadPoolExecutor(a.workers) as ex:
        for i in range(start, len(rows)):
            while len(ahead) < 2 * a.workers and i + len(ahead) < len(rows):
                ahead.append(ex.submit(read, i + len(ahead)))
            pre, post, gt = ahead.pop(0).result()
            if a.adapt and events[i] != current:  # görüntüler ada göre sıralı, yani afet afet
                current = events[i]
                print(f"{current}: {adapter.fit(event_tiles(lambda j: read(j)[:2], np.flatnonzero(events == current)))} karoyla uyarlandı", flush=True)
            torch.manual_seed(a.seed * 100_003 + i)
            H, W, t = *gt.shape, pre.shape[-1]
            b, c, e = mc_mean(model, pre, post, a.T, a.amp, None, (H // t, W // t) if a.views else None, entropy=True)
            b, c, e = [from_tiles(v if v.ndim == 4 else v[:, None], H, W).cpu().numpy() for v in (b, c, e)]
            v = np.concatenate([b[:1], c, e[:1]])
            for s, (lab, g) in (("gercek", true_areas(gt, K)), ("tahmin", pred_areas(b[0], gt, K))):
                if not len(g):
                    continue
                area, mean = areas(lab, len(g), v)
                ok = area >= MIN_AREA
                for k, x in (("goruntu", np.full(ok.sum(), i, np.int32)), ("derece", g[ok]), ("alan", area[ok].astype(np.int32)),
                             ("bina", mean[ok, 0].astype(np.float32)), ("p", mean[ok, 1:-1].astype(np.float32)), ("H", mean[ok, -1].astype(np.float32))):
                    T[s][k].append(x)
            n = i + 1 - start
            if n % a.save_every == 0:
                save(i + 1)
            if n % 250 == 0 or i + 1 == len(rows):
                el = (time.time() - t0) / n
                print(f"{i + 1}/{len(rows)} · {el:.3f} sn/görüntü · kalan ≈ {el * (len(rows) - i - 1) / 60:.0f} dk", flush=True)
    save(len(rows))
    print("Bitti:", a.out, {s: int(sum(map(len, q["derece"]))) for s, q in T.items()})


if __name__ == "__main__":
    main()
