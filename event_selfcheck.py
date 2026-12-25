"""Etiketsiz öz denetim: model, bir afetteki haritasının ne kadar doğru olduğunu ve hasarın toplamını kendi olasılıklarından
söyleyebiliyor mu?

Okunan: evaluate_full.py çıktıları (<dir>/seed*/<model>.npz). Ek hesap gerekmez; güvenilirlik kutularındaki toplamlar yeter.
Her afet için, gerçek bina piksellerinde:
  güven      en olası sınıfın olasılıklarının ortalaması  -> gerçek doğrulukla karşılaştırılır (etiketsiz doğruluk tahmini)
  pay        her sınıfın olasılıklarının ortalaması       -> gerçek sınıf payıyla karşılaştırılır (hasarın toplamı)
Aynı güven, 2 km'lik bölgelerde de sınanır: doğruluğu %80'in altında kalan bölgeleri ayırabiliyor mu (AUROC)?
Güven aralıkları tohumlar ve afetler (bölgeler) yeniden örneklenerek bulunur.

  python event_selfcheck.py --dirs test=results/results_v2 gorulmemis=results/results_v2_unseen --out results/selfcheck.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

MODELS = ("m1_ce", "s1_baseline", "teacher", "t2_convnext", "b1_fcsiam", "b2_tinycd", "f1_fast", "f2_teacher", "m1_ens")
LOW, MIN_PX = 80.0, 2000  # "düşük doğruluk" sınırı (%) ve bir bölgede aranan en az bina pikseli


def rank(x):
    o = np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)
    u, i = np.unique(x, return_inverse=True)
    return (np.bincount(i, o) / np.bincount(i))[i]  # eşit değerlere ortalama sıra


corr = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else float("nan")


def auroc(score, pos):
    r, n = rank(score) + 1, pos.sum()
    return float((r[pos].sum() - n * (n + 1) / 2) / (n * (~pos).sum())) if 0 < n < len(pos) else float("nan")


def totals(z, ek, key):
    """Grup başına: güven, doğruluk (%), sınıf olasılıklarının ortalaması ve gerçek paylar (%), bina pikseli sayısı."""
    u, g = np.unique(z[key], return_inverse=True)
    S = lambda v: np.stack([np.bincount(g, v[:, j], len(u)) for j in range(v.shape[1])], 1)
    b, k = S(z["bins" + ek].sum(1)), z["bins_k" + ek].sum(2)
    p, y, n = S(k[..., 1]), S(k[..., 2]), np.maximum(b[:, :1], 1)
    return u, 100 * b[:, 1] / n[:, 0], 100 * b[:, 2] / n[:, 0], 100 * p / n, 100 * y / n, b[:, 0]


def boot(f, n_seed, n_group, n=5000, seed=0):
    r = np.random.default_rng(seed)
    v = [f(r.integers(0, n_seed, n_seed), r.integers(0, n_group, n_group)) for _ in range(n)]
    return np.nanpercentile(v, [2.5, 97.5]).round(3).tolist()


def olc(Z, ek, n=5000):
    T = [totals(z, ek, "disaster") for z in Z]
    ev, C, A, P, Y = T[0][0], *(np.stack([t[i] for t in T]) for i in (1, 2, 3, 4))
    mae = lambda s, g: float(np.abs(C[s][:, g] - A[s][:, g]).mean())
    pay = lambda k: lambda s, g: float(np.abs(P[s][:, g, k] - Y[s][:, g, k]).mean())
    r = lambda f: lambda s, g: float(np.mean([f(C[i, g], A[i, g]) for i in s]))
    s0, g0 = np.arange(len(Z)), np.arange(len(ev))
    M = {"sapma": mae, "pearson": r(corr), "spearman": r(lambda a, b: corr(rank(a), rank(b))),
         **{f"pay_{ad}": pay(k) for ad, k in (("hasarli", 1), ("yikik", 2))}}
    out = {k: {"mean": round(f(s0, g0), 3), "ci95": boot(f, len(Z), len(ev), n)} for k, f in M.items()}
    out["en_buyuk_sapma"] = {"deger": round(float(np.abs((C - A).mean(0)).max()), 1), "afet": str(ev[np.abs((C - A).mean(0)).argmax()])}
    out["afetler"] = {str(e): {"guven": round(float(C[:, i].mean()), 1), "dogruluk": round(float(A[:, i].mean()), 1),
                               "tahmin_pay": P[:, i].mean(0).round(1).tolist(), "gercek_pay": Y[:, i].mean(0).round(1).tolist()}
                      for i, e in enumerate(ev)}
    B = [totals(z, ek, "region") for z in Z]
    if len(B[0][0]) > len(ev):
        keep = B[0][5] >= MIN_PX
        c, d = (np.stack([b[i][keep] for b in B]) for i in (1, 2))
        f = lambda s, g: float(np.nanmean([auroc(-c[i, g], d[i, g] < LOW) for i in s]))
        out["bolge"] = {"n": int(keep.sum()), "dusuk": round(float((d < LOW).sum(1).mean()), 1), "sinir": LOW,
                        "auc": {"mean": round(f(s0, np.arange(keep.sum())), 3), "ci95": boot(f, len(Z), int(keep.sum()), n // 5)}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True, help="ad=klasör (içinde seed*/<model>.npz)")
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    for item in a.dirs:
        ad, d = item.split("=", 1)
        for m in a.models:
            Z = [np.load(p) for p in sorted(glob.glob(os.path.join(d, "topluluk" if m == "m1_ens" else "seed*", m + ".npz")))]
            if not Z or not all(z["done"].all() for z in Z):
                continue
            for ek, karar in (("_adj", "duzeltmeli"), ("", "ham")):
                r = res.setdefault(ad, {}).setdefault(m, {})[karar] = {"n_tohum": len(Z), **olc(Z, ek, a.n)}
                b = r.get("bolge")
                print(f"{ad:10s} {m:12s} {karar:10s} tohum {len(Z)} · güven–doğruluk sapması {r['sapma']['mean']:.1f} puan {r['sapma']['ci95']} "
                      f"(en büyük {r['en_buyuk_sapma']}) · Pearson {r['pearson']['mean']:.2f} · Spearman {r['spearman']['mean']:.2f} · pay sapması: "
                      f"hasarlı {r['pay_hasarli']['mean']:.1f}, yıkık {r['pay_yikik']['mean']:.1f}"
                      + (f" · {b['n']} bölgede düşük doğruluğu ayırma AUROC {b['auc']['mean']:.3f} {b['auc']['ci95']}" if b else ""), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
