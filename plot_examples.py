"""Örnek sahneler şekli: afet öncesi, afet sonrası, uzman etiketi, ilk öğrenci, önerilen öğrenci ve belirsizlik.

Sahneler elle seçilmez. Test bölümünde üç hasar sınıfından da en az --min-px piksel bulunan sahneler alınır; her afet için
önerilen modelin ağırlıklı F1'i o afetin ortancasına en yakın sahne gösterilir. Kırpma, en çok bina pikseli içeren penceredir.

  python plot_examples.py --images <test klasörü: images/, targets/> --index prep/index.csv \
      --first runs/seed11/s1_baseline/best.pt --proposed runs_v2/seed11/m1_ce/best.pt --prior prior.json --out figures --lang tr
"""
import argparse
import csv
import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch

from odak.checkpoint import load_model
from odak.inference import adjust_prior, from_tiles, pick_device, prior_weights, set_mc, student_pass, to_tiles

RENK = np.array([[0, 0, 0], [46, 160, 67], [245, 158, 11], [220, 38, 38]], np.float32)
AFET = {"hurricane-michael": ("Michael Kasırgası", "Hurricane Michael"), "hurricane-harvey": ("Harvey Kasırgası, sel", "Hurricane Harvey, flood"),
        "palu-tsunami": ("Palu, deprem ve tsunami", "Palu, earthquake and tsunami"), "socal-fire": ("Güney Kaliforniya yangını", "Southern California wildfire"),
        "hurricane-matthew": ("Matthew Kasırgası", "Hurricane Matthew"), "santa-rosa-wildfire": ("Santa Rosa yangını", "Santa Rosa wildfire")}
METIN = {"tr": (["Afet öncesi", "Afet sonrası", "Uzman etiketi", "İlk öğrenci", "Önerilen öğrenci", "Belirsizlik"], ["Hasarsız", "Hasarlı", "Yıkık"]),
         "en": (["Before", "After", "Expert labels", "First student", "Proposed student", "Uncertainty"], ["Intact", "Damaged", "Destroyed"])}


@torch.no_grad()
def predict(model, pre, post, w, T, dev):
    """[H,W,3] uint8 çifti -> sınıf haritası (0-3), karşılıklı bilgi (0-1). Her geçiş başka görünüm; düzeltme ortalamadan sonra."""
    K, (H, W) = 3, pre.shape[:2]
    a, b, grid = to_tiles(pre).to(dev), to_tiles(post).to(dev), (H // 256, W // 256)
    B = C = E = 0.0
    set_mc(model, True)
    for i in range(T):
        p, c = student_pass(model, a, b, i, grid, K)
        p, c = from_tiles(p[:, None], H, W)[0], from_tiles(c, H, W)
        B, C, E = B + p / T, C + c / T, E - (c * (c + 1e-8).log()).sum(0) / T
    set_mc(model, False)
    mi = (-(C * (C + 1e-8).log()).sum(0) - E).clamp_min(0) / np.log(K)
    lab = torch.where(B > 0.5, adjust_prior(C, w).argmax(0) + 1, 0).cpu().numpy()
    return lab, (mi * (B > 0.5)).cpu().numpy()


def f1w(t, p):
    n = np.array([(t == k).sum() for k in (1, 2, 3)])
    f = np.array([2 * ((t == k) & (p == k)).sum() / max((t == k).sum() + (p == k).sum(), 1) for k in (1, 2, 3)])
    return 100 * float((n * f).sum() / n.sum())


def pencere(t, b=512, adim=64):
    s = cv2.integral((t > 0).astype(np.uint8))
    return max(((s[y + b, x + b] - s[y, x + b] - s[y + b, x] + s[y, x], -y, -x) for y in range(0, t.shape[0] - b + 1, adim)
                for x in range(0, t.shape[1] - b + 1, adim)))[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--first", required=True)
    ap.add_argument("--proposed", required=True)
    ap.add_argument("--prior", required=True)
    ap.add_argument("--prior-first", default=None)
    ap.add_argument("--disasters", nargs="+", default=["hurricane-michael", "hurricane-harvey", "palu-tsunami", "socal-fire"])
    ap.add_argument("--min-px", type=int, default=3000)
    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="figures")
    ap.add_argument("--lang", nargs="+", default=["tr"])
    a = ap.parse_args()
    dev = a.device or pick_device()
    oku = lambda s, k: cv2.imread(os.path.join(a.images, "images", f"{s}_{k}_disaster.png"))[..., ::-1].copy()
    P = {"y": (load_model(a.proposed, dev, merge=True)[0], prior_weights(a.prior)),
         "i": (load_model(a.first, dev, merge=True)[0], prior_weights(a.prior_first or a.prior))}
    torch.manual_seed(0)
    R = [r for r in csv.DictReader(open(a.index)) if r["split"] == "test" and min(int(r[k]) for k in ("px_no", "px_dmg", "px_des")) >= a.min_px]
    sec = []
    for d in a.disasters:
        S = []
        for r in (r for r in R if r["disaster"] == d):
            t = np.array([0, 1, 2, 2, 3])[cv2.imread(os.path.join(a.images, "targets", r["stem"] + "_post_disaster_target.png"), 0)]
            lab, mi = predict(P["y"][0], oku(r["stem"], "pre"), oku(r["stem"], "post"), P["y"][1], a.T, dev)
            S.append((f1w(t, lab), r["stem"], t, lab, mi))
        med = np.median([s[0] for s in S])
        s = min(S, key=lambda s: (abs(s[0] - med), s[1]))
        print(f"{d}: {len(S)} sahne, ortanca F1 {med:.1f} -> {s[1]} ({s[0]:.1f})", flush=True)
        sec.append((d, *s))
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "pdf.fonttype": 42})
    satir = []
    for d, f, stem, t, lab, mi in sec:
        pre, post = oku(stem, "pre"), oku(stem, "post")
        ilk, _ = predict(P["i"][0], pre, post, P["i"][1], a.T, dev)
        y, x = (-v for v in pencere(t))
        c = (slice(y, y + 512), slice(x, x + 512))
        boya = lambda m: (np.where((m > 0)[..., None], 0.35 * post + 0.65 * RENK[m], 0.75 * post + 40)[c]).astype(np.uint8)
        satir.append((d, [pre[c], post[c], boya(t), boya(ilk), boya(lab), mi[c]], f1w(t, ilk), f))
    vmax = np.quantile(np.concatenate([s[1][5][s[1][5] > 0] for s in satir]), 0.98)
    for l in a.lang:
        bas, sin = METIN[l]
        n = len(satir)
        fig, ax = plt.subplots(n, 6, figsize=(6.85, 1.13 * n + 0.42), gridspec_kw=dict(wspace=0.03, hspace=0.04, left=0.035, right=0.998, top=1 - 0.2 / (1.13 * n + 0.42), bottom=0.24 / (1.13 * n + 0.42)))
        for i, (d, G, f0, f1) in enumerate(satir):
            for j, g in enumerate(G):
                q = ax[i, j]
                q.imshow(g, cmap="magma", vmin=0, vmax=vmax) if j == 5 else q.imshow(g)
                q.set_xticks([]), q.set_yticks([])
                for s in q.spines.values():
                    s.set_visible(False)
                if i == 0:
                    q.set_title(bas[j], fontsize=7.5, pad=3)
            ax[i, 0].set_ylabel(AFET[d][l == "en"].replace(", ", ",\n"), fontsize=6.6, labelpad=2)
            for j, v in ((3, f0), (4, f1)):
                ax[i, j].text(0.03, 0.03, ("F1 " + f"{v:.0f}"), transform=ax[i, j].transAxes, fontsize=6.4, color="white", va="bottom",
                              bbox=dict(fc="black", ec="none", alpha=0.6, pad=1.2))
        fig.legend(handles=[Patch(color=RENK[k] / 255, label=sin[k - 1]) for k in (1, 2, 3)], loc="lower center", ncols=3, frameon=False, fontsize=7.2,
                   handlelength=1, handleheight=1, borderaxespad=0.1)
        os.makedirs(a.out if len(a.lang) == 1 else os.path.join(a.out, l), exist_ok=True)
        fig.savefig(os.path.join(a.out if len(a.lang) == 1 else os.path.join(a.out, l), "s11_ornekler.pdf"), dpi=300)
        plt.close(fig)
    json.dump([dict(disaster=d, stem=s, f1w=f) for d, f, s, *_ in sec], open(os.path.join(a.out, "s11_ornekler.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
