"""MC geçiş sayısının (T) etkisi, doğrulama bölümünde: aynı görünümle ve her geçişte başka bir görünümle.
F1 ve kalibrasyonun yanında, belirsizliğin hataları ne kadar iyi gösterdiği de ölçülür (journal_stats.UNCM).
Tek koşuda en büyük T kadar geçiş yapılır; ara T değerleri ilk geçişlerin ortalamasıdır. T=1: dropout kapalı tek geçiş.

  python evaluate_passes.py --ckpt runs_v2/seed11/m1_ce/best.pt --prep data/xbd_prep --prior prior.json --out results/passes.json
"""
import argparse
import csv
import json
import os
import time

import cv2
import numpy as np
import torch

from evaluate_full import NU, UNC, calibration, uncertainty
from journal_stats import UNCM, metrics, unc_scores
from odak.checkpoint import load_model
from odak.inference import adjust_prior, from_tiles, pick_device, prior_weights, student_pass, to_tiles
from odak.metrics import confusion4
from odak.model import set_mc


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True, help="Aynı modelin tohumları")
    ap.add_argument("--prep", default="data/xbd_prep")
    ap.add_argument("--prior", required=True)
    ap.add_argument("--Ts", type=int, nargs="+", default=[1, 2, 5, 10, 20])
    ap.add_argument("--every", type=int, default=1, help="Hızlı deneme için her kaçıncı görüntü")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    w, dev, res = prior_weights(a.prior), a.device or pick_device(), []
    rows = sorted((r for r in csv.DictReader(open(os.path.join(a.prep, "index.csv"))) if r["split"] == "val"), key=lambda r: r["stem"])[::a.every]
    for q, ck in enumerate(a.ckpt):
        model, meta = load_model(ck, dev, merge=True)  # üç sınıf; dört dereceli modelde az ve ağır hasar toplanır
        assert meta["trained"], ck
        K, t0 = 3, time.time()
        S = {(v, T): [np.zeros((K + 1, K + 1)), np.zeros((15, 3)), 0.0, np.zeros((K, 15, 3)), np.zeros((len(UNC), 2, NU))] for v in (0, 1) for T in a.Ts}
        for n, r in enumerate(rows):
            pre, post = (to_tiles(cv2.cvtColor(cv2.imread(os.path.join(r["img_dir"], f"{r['stem']}_{s}_disaster.png")), cv2.COLOR_BGR2RGB)).to(dev)
                         for s in ("pre", "post"))
            gt = cv2.imread(os.path.join(a.prep, "masks", f"{r['stem']}_dmg.png"), 0)  # üç sınıflı maske (prepare_xbd.py --classes 3)
            H, W = gt.shape
            grid, m = (H // pre.shape[-1], W // pre.shape[-1]), (gt >= 1) & (gt <= K)

            ent = lambda p: -(p * torch.log(p.clamp_min(1e-12))).sum(1)

            def add(v, T, b, c, e):
                b, ham, e = [from_tiles(q if q.ndim == 4 else q[:, None], H, W).cpu().numpy() for q in (b, c, e)]
                b, c, x = b[0], adjust_prior(ham, w), S[v, T]
                x[4] += uncertainty(b, c, ham, e[0], gt, K)
                x[0] += confusion4(gt, np.where(b > 0.5, c.argmax(0) + 1, 0), K + 1)
                if m.any():
                    u, uk, nll = calibration(c[:, m], gt[m].astype(np.int64) - 1)
                    x[1] += u
                    x[2] += nll
                    x[3] += uk

            torch.manual_seed(100_003 * (q + 1) + n)
            for v in (0, 1):
                B = C = E = 0
                for i in range(max(a.Ts)):
                    if i == 0 and 1 in a.Ts:
                        set_mc(model, False)
                        b, c = student_pass(model.eval(), pre, post, 0, grid if v else None, K)
                        add(v, 1, b, c, ent(c))
                    set_mc(model, True)
                    b, c = student_pass(model, pre, post, i, grid if v else None, K)
                    B, C, E = B + b, C + c, E + ent(c)
                    if i and i + 1 in a.Ts:
                        add(v, i + 1, B / (i + 1), C / (i + 1), E / (i + 1))
            if (n + 1) % 25 == 0 or n + 1 == len(rows):
                print(f"{ck} · {n + 1}/{len(rows)} · {(time.time() - t0) / (n + 1):.1f} sn/görüntü", flush=True)
        set_mc(model, False)
        res.append({f"{'gorunum' if v else 'sabit'}_{T}": {**{k: float(x) for k, x in metrics(*s[:4]).items() if np.ndim(x) == 0},
                                                           **{k: float(unc_scores(s[4])[t][i]) for k, (i, t) in UNCM.items()}} for (v, T), s in S.items()})
        for k, x in res[-1].items():
            print(f"  {k:11s} F1 ağırlıklı {x['f1w']:.2f} makro {x['f1m']:.2f} bina {x['f1_loc']:.2f} ECE {x['ece']:.3f} sınıf bazlı {x['cwece']:.3f} NLL {x['nll']:.3f} · "
                  f"AUROC H {x['auc_H']:.1f} MI {x['auc_MI']:.1f} · bina: hata {x['bina_hata']:.1f} en belirsiz %20'de H {x['bina_bul20_H']:.1f} MI {x['bina_bul20_MI']:.1f}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"ckpt": a.ckpt, "Ts": a.Ts, "n": len(rows), "runs": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
