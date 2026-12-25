"""Resmî xView2 puanı için karar ağırlıkları. Yalnızca doğrulama bölümü kullanılır.

Resmî puanın hasar kısmı dört derecenin F1'inin harmonik ortalamasıdır; en seyrek derece (az hasarlı) sonucu tek başına
belirleyebilir. Sınıf oranı düzeltmesi olasılıkları doğrular ama bu dereceyi neredeyse hiç seçtirmez. Bu yüzden yalnızca bu
ölçüt için derece olasılıkları birer ağırlıkla çarpılır ve en büyüğü seçilir. Ağırlıklar koordinat aramasıyla bulunur
(hasarsız = 1). Bölgeler arası 5 katlı çapraz doğrulama, kazancın yeni bölgelerde de sürüp sürmediğini gösterir.

  python decision_weights.py --model runs_v2/seed11/m1_ce/best.pt --prep data/xbd_prep4 --out decision.json
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np
import torch

from odak.checkpoint import load_model
from odak.inference import from_tiles, mc_mean, pick_device, to_tiles


def score(P, G, B, w):
    """P [n,4] olasılık, G [n] gerçek derece (0: arka plan), B [n] bina tahmini -> resmî puan, bina F1, hasar F1, derece F1'leri (%)."""
    h, t = np.where(B, (P * w).argmax(1) + 1, 0), G > 0
    f = np.array([2 * ((h == k) & (G == k)).sum() / max(((h == k) & t).sum() + (G == k).sum(), 1) for k in range(1, P.shape[1] + 1)])
    d, l = len(f) / (1 / np.maximum(f, 1e-9)).sum(), 2 * (B & t).sum() / max(B.sum() + t.sum(), 1)
    return [float(100 * v) for v in (0.3 * l + 0.7 * d, l, d)] + [(100 * f).round(1).tolist()]


def search(P, G, B):
    """Çarpanların koordinat araması; başlangıç: ham olasılıklar."""
    w = np.ones(P.shape[1], np.float32)
    best = score(P, G, B, w)[0]
    for step in (1.6, 1.25, 1.1):
        better = True
        while better:
            better = False
            for k in range(1, len(w)):
                for c in (step, 1 / step):
                    q = w.copy()
                    q[k] *= c
                    if 0.05 <= q[k] <= 20 and (s := score(P, G, B, q)[0]) > best + 1e-3:
                        best, w, better = s, q, True
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", required=True, help="Birden çok dosya verilirse geçişler ağlara sırayla dağıtılır")
    ap.add_argument("--prep", default="data/xbd_prep4")
    ap.add_argument("--split", default="val", choices=["val"])  # test bölümünde ayar yapılmaz
    ap.add_argument("--out", required=True)
    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--stride", type=int, default=4, help="Her yönde kaç pikselde bir örnek alınır")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true")
    a = ap.parse_args()
    model, meta = load_model(a.model, pick_device())
    K, t = meta.get("classes", 3), a.stride
    rows = sorted((r for r in csv.DictReader(open(os.path.join(a.prep, "index.csv"))) if r["split"] == a.split), key=lambda r: r["stem"])
    P, G, B, R = [], [], [], []
    for i, r in enumerate(rows):
        pre, post = (to_tiles(cv2.cvtColor(cv2.imread(os.path.join(r["img_dir"], f"{r['stem']}_{s}_disaster.png")),
                                           cv2.COLOR_BGR2RGB)) for s in ("pre", "post"))
        gt = cv2.imread(os.path.join(a.prep, "masks", f"{r['stem']}_dmg.png"), 0)
        H, W = gt.shape
        torch.manual_seed(a.seed * 100_003 + i)
        s = pre.shape[-1]
        must = torch.from_numpy(((gt >= 1) & (gt <= K)).reshape(H // s, s, W // s, s).any((1, 3)).ravel())  # öğretmende hız; sonucu değiştirmez
        b, c = mc_mean(model, pre, post, a.T, a.amp, must, (H // s, W // s))
        b, c = (from_tiles(v if v.ndim == 4 else v[:, None], H, W)[:, t // 2::t, t // 2::t].cpu().numpy() for v in (b, c))
        g, b = gt[t // 2::t, t // 2::t], b[0] > 0.5
        m = ((g >= 1) & (g <= K)) | (b & (g == 0))  # belirsiz etiketler dışarıda
        P.append(c[:, m].T.astype(np.float32)); G.append(g[m]); B.append(b[m]); R += [r.get("region", r["stem"])] * int(m.sum())
    P, G, B, R = np.concatenate(P), np.concatenate(G), np.concatenate(B), np.array(R)
    w, u = search(P, G, B), np.random.default_rng(0).permutation(np.unique(R))
    Q = P.copy()
    for k in range(5):  # her kat, diğer dört katta seçilen ağırlıklarla
        te = np.isin(R, u[k::5])
        if te.any() and not te.all():
            Q[te] = P[te] * search(P[~te], G[~te], B[~te])
    one = np.ones(K, np.float32)
    out = {"w": w.tolist(), "ham": score(P, G, B, one), "secilen": score(P, G, B, w), "capraz": score(Q, G, B, one), "n_images": len(rows), "T": a.T}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"Karar ağırlıkları {np.round(w, 3).tolist()} · doğrulamada yaklaşık resmî puan: ham {out['ham'][0]:.1f}, seçilen {out['secilen'][0]:.1f}, "
          f"bölgeler arası çapraz doğrulama {out['capraz'][0]:.1f}")


if __name__ == "__main__":
    main()
