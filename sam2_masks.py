"""SAM 2 ile bina ayak izi maskelerini keskinleştirme (yalnızca eğitim için, önerideki 2.2.2).

Her xBD bina poligonunun sınırlayıcı kutusu, afet ÖNCESİ görüntüde SAM 2'ye kutu istemi olarak verilir.
Güvenlik kuralı: SAM 2 maskesi poligonla IoU < --min-iou ise (yanlış nesne / taşma) poligon korunur.
Çıktı: masks/<stem>_bld_sam2.png ve masks/<stem>_dmg_sam2.png (aynı sınıf kodları), sam2_stats.csv.

Kurulum (GPU önerilir):
  pip install "git+https://github.com/facebookresearch/sam2.git" huggingface_hub
Kullanım:
  python sam2_masks.py --prep data/xbd_prep --model facebook/sam2-hiera-small --splits train val
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np
import torch
from shapely import wkt

from prepare_xbd import SUB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="data/xbd_prep")
    ap.add_argument("--model", default="facebook/sam2-hiera-small",
                    help="HF model adı: sam2-hiera-tiny / -small / -base-plus / -large")
    ap.add_argument("--splits", nargs="+", default=["train", "val"], help="Test kümesine uygulamayın")
    ap.add_argument("--min-iou", type=float, default=0.5)
    ap.add_argument("--box-pad", type=int, default=3, help="Kutuya eklenecek piksel payı")
    ap.add_argument("--batch", type=int, default=64, help="Tek seferde verilen kutu sayısı")
    a = ap.parse_args()

    from sam2.sam2_image_predictor import SAM2ImagePredictor

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    pred = SAM2ImagePredictor.from_pretrained(a.model, device=device)
    rows = list(csv.DictReader(open(os.path.join(a.prep, "index.csv"))))
    rows = [r for r in rows if r["split"] in a.splits]
    stats = []
    for k, r in enumerate(rows):
        img = cv2.cvtColor(cv2.imread(os.path.join(r["img_dir"], f"{r['stem']}_pre_disaster.png")), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        lab = json.load(open(r["label"]))
        blds = []
        for f in lab["features"]["xy"]:
            g = wkt.loads(f["wkt"])
            for p in getattr(g, "geoms", [g]):
                pts = np.round(np.asarray(p.exterior.coords)).astype(np.int32)
                if len(pts) >= 3:
                    blds.append((pts, SUB.get(f["properties"].get("subtype", "no-damage"), 1)))
        bld = np.zeros((H, W), np.uint8)
        dmg = np.zeros((H, W), np.uint8)
        n_sam, ious = 0, []
        if blds:
            with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                pred.set_image(img)
                masks = []
                for s in range(0, len(blds), a.batch):
                    chunk = blds[s:s + a.batch]
                    boxes = np.array([[max(0, p[:, 0].min() - a.box_pad), max(0, p[:, 1].min() - a.box_pad),
                                       min(W - 1, p[:, 0].max() + a.box_pad), min(H - 1, p[:, 1].max() + a.box_pad)]
                                      for p, _ in chunk], np.float32)
                    m, _, _ = pred.predict(box=boxes, multimask_output=False)
                    m = np.asarray(m)
                    masks += list(m.reshape(len(chunk), H, W) > 0)
            # sınıflandırılmamış önce, sonra artan hasar (çakışmada ağır sınıf kalır)
            order = sorted(range(len(blds)), key=lambda i: -1 if blds[i][1] == 255 else blds[i][1])
            for i in order:
                pts, cls = blds[i]
                poly = np.zeros((H, W), np.uint8)
                cv2.fillPoly(poly, [pts], 1)
                sm = masks[i]
                inter = np.logical_and(sm, poly).sum()
                iou = inter / max(np.logical_or(sm, poly).sum(), 1)
                ious.append(iou)
                use = sm if iou >= a.min_iou else poly.astype(bool)
                n_sam += iou >= a.min_iou
                bld[use] = 1
                dmg[use] = cls
        cv2.imwrite(os.path.join(a.prep, "masks", f"{r['stem']}_bld_sam2.png"), bld)
        cv2.imwrite(os.path.join(a.prep, "masks", f"{r['stem']}_dmg_sam2.png"), dmg)
        stats.append({"stem": r["stem"], "n_buildings": len(blds), "n_sam_used": int(n_sam),
                      "mean_iou": float(np.mean(ious)) if ious else ""})
        if (k + 1) % 50 == 0:
            print(f"{k + 1}/{len(rows)}  ort. IoU={np.mean([s['mean_iou'] for s in stats if s['mean_iou'] != '']):.3f}")
    with open(os.path.join(a.prep, "sam2_stats.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)
    tot = sum(s["n_buildings"] for s in stats)
    used = sum(s["n_sam_used"] for s in stats)
    print(f"Bitti. {len(stats)} görüntü, {tot} bina, SAM 2 maskesi kullanılan: {used} (%{100 * used / max(tot, 1):.1f})")


if __name__ == "__main__":
    main()
