"""Sahada bakılacak 25 bina nasıl seçilmeli? Rastgele seçim ile iki akıllı seçimin karşılaştırması (xBD doğrulama bölümü).

  rastgele      her bina aynı olasılıkla (field_reports.py'deki kural)
  derece        haritadaki her dereceden eşit sayıda bina; düzeltmede her bina temsil ettiği pay kadar ağırlık alır
  belirsizlik   seçilme olasılığı entropiyle orantılı; ağırlık olasılığın tersi
Düzeltme odak/field.py'deki gibidir, yalnızca hata toplamı ağırlıklıdır. Ölçüler kalan binalarda, 12 çekilişin, tohumların ve afetlerin ortalaması.

  python field_choice.py --tables results/buildings --prior checkpoints/prior.json
"""
import argparse
import json
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize

from field_reports import score, tables
from odak.field import LAM, apply
from odak.inference import prior_weights

YOL = ("rastgele", "derece", "belirsizlik")


def fit(L, y, w, lam=LAM):
    K = L.shape[1]
    Y = np.eye(K)[y]

    def f(t):
        s = L * t[:K] + t[K:]
        s = s - s.max(1, keepdims=True)
        z = np.exp(s).sum(1, keepdims=True)
        g = w[:, None] * (np.exp(s) / z - Y)
        return (-(w * (s - np.log(z))[np.arange(len(y)), y]).sum() + lam / 2 * (4 * ((t[:K] - 1) ** 2).sum() + (t[K:] ** 2).sum()),
                np.r_[(g * L).sum(0) + 4 * lam * (t[:K] - 1), g.sum(0) + lam * t[K:]])

    return minimize(f, np.r_[np.ones(K), np.zeros(K)], jac=True, method="L-BFGS-B").x


def choose(p, n, yol, r):
    """-> seçilen binalar ve ağırlıkları (toplamı n)"""
    if yol == "rastgele":
        return r.permutation(len(p))[:n], np.ones(n)
    if yol == "derece":
        d, al = p.argmax(1), [0, 0, 0]
        havuz = [r.permutation(np.flatnonzero(d == c)) for c in range(3)]
        for _ in range(n):  # her seferinde en az alınan dereceden (bina kaldıysa)
            al[min((c for c in range(3) if al[c] < len(havuz[c])), key=lambda c: al[c])] += 1
        return (np.concatenate([h[:a] for h, a in zip(havuz, al)]),
                np.concatenate([np.full(a, len(h) / len(p) * n / a) for h, a in zip(havuz, al) if a]))
    q = -(p * np.log(p.clip(1e-9))).sum(1) + .05
    q /= q.sum()
    i = r.choice(len(p), n, replace=False, p=q)
    return i, n / q[i] / (1 / q[i]).sum()


def one(job):
    (p, y, _), n, key, yol = job
    L, r, out = np.log(p.clip(1e-6)), np.random.default_rng(zlib.crc32(f"{key}|{n}".encode())), []
    for _ in range(12):
        i, w = choose(p, n, yol, r)
        k = np.setdiff1d(np.arange(len(y)), i)
        out.append(score(apply(p[k], fit(L[i], y[i], w), 1), y[k]))
    return np.mean(out, 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True)
    ap.add_argument("--prior", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = {}
    D = tables(a.tables, a.split, prior_weights(a.prior, 4))
    with ProcessPoolExecutor(4) as ex:
        for yol in YOL:
            v = np.mean([np.mean(list(ex.map(one, [(q, a.n, f"{u}{s}", yol) for s, q in enumerate(D[u])])), 0) for u in D], 0)
            print(f"{yol:12s} doğruluk {v[0]:.1f} · makro F1 {v[1]:.1f} · |güven − doğruluk| {v[2]:.1f}")
            res[yol] = dict(zip(("dogruluk", "makro", "sapma"), map(float, v)))
    if a.out:
        json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
