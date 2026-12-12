"""Test değerlendirmesi: piksel düzeyi F1 (ağırlıklı/makro/sınıf bazlı), ECE (M=15), NLL, karmaşıklık
matrisi, güvenilirlik diyagramı verisi, hız. İsteğe bağlı MC örnek sayısı taraması (Hertel vd. Şekil 4a benzeri).

  python evaluate.py --model runs/student_full/best.pt --tag student_full --T 10 --ablation-row 4
  python evaluate.py --model runs/teacher_bayes/best.pt --tag teacher --T 100 --batched --comparison-col reproduced
  python evaluate.py --model runs/student_full/best.pt --tag student_full --t-sweep 1 2 5 10 20

Not: F1, toplanmış karmaşıklık matrisinden piksel düzeyinde hesaplanır (Hertel vd. 3.6). Bizim test kümemiz
resmi xBD 'test' bölümüdür; Hertel vd. Tablo 4 kendi %20'lik bölümlemesini kullanır.
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np

from odak.checkpoint import load_model
from odak.inference import pick_device, predict_image
from odak.metrics import LABELS4, confusion4, ece, nll, reliability_bins, scores_from_confusion
from odak.model import count_gmacs, count_params

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--prep", default="data/xbd_prep")
ap.add_argument("--split", default="test")
ap.add_argument("--T", type=int, default=10)
ap.add_argument("--batched", action="store_true", help="MC geçişlerini tek batch'te çalıştır (öğretmen için önerilir)")
ap.add_argument("--stride", type=int, default=128, help="128: önerideki çakışmalı karo; 256: daha hızlı")
ap.add_argument("--max-images", type=int, default=0)
ap.add_argument("--px-per-image", type=int, default=5000, help="ECE/NLL için görüntü başına örneklenen bina pikseli")
ap.add_argument("--t-sweep", type=int, nargs="*", default=None)
ap.add_argument("--ablation-row", type=int, default=None, help="results.json ablasyon satırı (1-4)")
ap.add_argument("--comparison-col", choices=["reproduced", "proposed"], default=None)
ap.add_argument("--device", default=None)
a = ap.parse_args()

device = a.device or pick_device()
model, meta = load_model(a.model, device)
rows = [r for r in csv.DictReader(open(os.path.join(a.prep, "index.csv"))) if r["split"] == a.split]
if a.max_images and len(rows) > a.max_images:  # tüm afetlerden dengeli ve deterministik alt örnek
    rows = sorted(rows, key=lambda r: r["stem"])
    rows = [rows[int(i * len(rows) / a.max_images)] for i in range(a.max_images)]
rng = np.random.default_rng(11)


def run(T):
    cm = np.zeros((4, 4), np.int64)
    P, Y, ms = [], [], []
    for k, r in enumerate(rows):
        rd = lambda s: cv2.cvtColor(cv2.imread(os.path.join(r["img_dir"], f"{r['stem']}_{s}_disaster.png")), cv2.COLOR_BGR2RGB)
        gt = cv2.imread(os.path.join(a.prep, "masks", f"{r['stem']}_dmg.png"), cv2.IMREAD_GRAYSCALE)
        res = predict_image(model, rd("pre"), rd("post"), T=T, stride=a.stride, batched=a.batched)
        cm += confusion4(gt, res["label"])
        ms.append(res["ms_per_tile"])
        ys, xs = np.nonzero((gt >= 1) & (gt <= 3))
        if len(ys):
            j = rng.choice(len(ys), min(a.px_per_image, len(ys)), replace=False)
            P.append(res["class_probs"][:, ys[j], xs[j]].T)
            Y.append(gt[ys[j], xs[j]].astype(np.int64) - 1)
        if (k + 1) % 25 == 0:
            print(f"  T={T}: {k + 1}/{len(rows)}", flush=True)
    P = np.concatenate(P) if P else np.zeros((0, 3))
    Y = np.concatenate(Y) if Y else np.zeros(0, np.int64)
    out = scores_from_confusion(cm)
    out.update({
        "ece": ece(P, Y) if len(Y) else None, "nll": nll(P, Y) if len(Y) else None,
        "reliability": reliability_bins(P, Y) if len(Y) else [],
        "confusion": cm.tolist(), "labels": LABELS4,
        "ms_per_tile": float(np.median(ms)), "fps_per_tile": 1000.0 / float(np.median(ms)),
    })
    return out


print(f"Model: {a.model} ({meta.get('arch')}, baş={meta.get('head')}) · {len(rows)} görüntü · cihaz={device}")
main = run(a.T)
res = {"tag": a.tag, "model": a.model, "meta": {k: v for k, v in meta.items()}, "T": a.T, "batched": a.batched,
       "stride": a.stride, "split": a.split, "n_images": len(rows), "device": device,
       "params_M": count_params(model) / 1e6, "gmac_single": count_gmacs(model), **main}
if a.t_sweep:
    res["t_sweep"] = []
    for t in a.t_sweep:
        s = run(t)
        res["t_sweep"].append({"T": t, "f1_weighted": s["f1_weighted"], "f1_macro": s["f1_macro"], "ece": s["ece"],
                               "nll": s["nll"], "ms_per_tile": s["ms_per_tile"]})
os.makedirs("results", exist_ok=True)
path = f"results/eval_{a.tag}.json"
json.dump(res, open(path, "w"), ensure_ascii=False, indent=2)
print(f"F1w={res['f1_weighted']:.2f} · F1m={res['f1_macro']:.2f} · sınıf={res['f1_per_class']} · "
      f"ECE={res['ece']} · NLL={res['nll']} · {res['ms_per_tile']:.1f} ms/karo -> {path}")

# ------------------------------------------------------------------ results.json güncelle
if a.ablation_row or a.comparison_col:
    rp = "results/results.json"
    data = json.load(open(rp))
    r2 = lambda v: None if v is None else round(float(v), 4 if abs(float(v)) < 1 else 2)
    if a.ablation_row:
        row = data["ablation"][a.ablation_row - 1]
        row.update({"f1_weighted": r2(res["f1_weighted"]), "f1_macro": r2(res["f1_macro"]), "ece": r2(res["ece"])})
    if a.comparison_col:
        vals = {
            "F1 (ağırlıklı": res["f1_weighted"], "F1 (makro": res["f1_macro"],
            "F1 Hasarsız": res["f1_per_class"]["Hasarsız"], "F1 Hasarlı": res["f1_per_class"]["Hasarlı"],
            "F1 Yıkık": res["f1_per_class"]["Yıkık"], "ECE": res["ece"], "NLL": res["nll"],
            "Parametre": res["params_M"], "GMAC": res["gmac_single"], "MC geçiş": a.T,
            "FPS": res["fps_per_tile"],
        }
        for row in data["comparison"]:
            for k, v in vals.items():
                if row["metric"].startswith(k):
                    row[a.comparison_col] = r2(v)
    json.dump(data, open(rp, "w"), ensure_ascii=False, indent=2)
    print("results.json güncellendi.")
