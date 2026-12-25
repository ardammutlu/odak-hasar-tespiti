"""İki modeli aynı afetlerde karşılaştırır: her afet eşit ağırlıkta, farklar eşleştirilmiş, aralıklar %95 bootstrap (tohumlar ve afetler).

Kullanıldığı yerler
  1. Daha çok afetle eğitim (prepare_folds.py): yalnızca xBD ile eğitilen model ile xBD + 6 afetle eğitilen modelin, ikisinin de görmediği
     afetlerdeki sonucu. Bir afet, onu eğitimde görmemiş kattan alınır; 12 afetin tamamı böylece bir kez sınanır.
  2. Etiketsiz uyarlama (evaluate_full.py --adapt): aynı ağın uyarlanmış ve uyarlanmamış hâli.

  python fold_stats.py --once sonuc/uyum/a0_{t}.npz --sonra sonuc/uyum/a0.5_{t}.npz --seeds 11 22 33 --out uyum.json
  python fold_stats.py --once buildings/ebd_{t}.npz --sonra kat/A/results_v2/seed{t}/yeni_bina.npz kat/B/results_v2/seed{t}/yeni_bina.npz --prior prior.json \
      --prior-sonra kat/A/prior.json kat/B/prior.json --seeds 11 --out kat_bina.json
  python fold_stats.py --havuz --once results_v2/seed{t}/m1_ce.npz --sonra kat/A/results_v2/seed{t}/m1_ce.npz --out kat_xbd_A.json
Bina tabloları (evaluate_buildings.py) ile piksel sonuçları (evaluate_full.py) ayrı ayrı verilebilir; tür dosyadan anlaşılır.
--havuz: afet ortalaması yerine bütün pikseller birlikte (xBD testi, ana tablodaki ölçü), aralıklar tohum ve bölge bootstrap'ı.
"""
import argparse
import json
import os
import zlib

import numpy as np

from odak.field import apply, fit
from odak.inference import prior_weights


def yukle(f):
    """Sonuç dosyası; yarım kalmış bir sınamanın ara kaydı kabul edilmez."""
    z = np.load(f)
    n, b = len(z["stems"]), int(z["done"].sum()) if "done" in z.files else int(z["n"])
    if b != n:
        raise SystemExit(f"Yarım sonuç: {f} ({b}/{n} görüntü). Sınama bitince yeniden çalıştırın.")
    return z


def piksel(z, ham=False):
    """{afet: karmaşıklık matrisi [4,4]} (üç sınıf, sınıf oranı düzeltilmiş) ve kalibrasyon kutuları"""
    d = z["disaster"]
    c, b = ("cm", "bins_k") if ham else ("cm_adj", "bins_k_adj")
    return {str(u): (z[c][d == u].sum(0).astype(float), z[b][d == u].sum(0).astype(float)) for u in np.unique(d)}


def bina(z, w):
    """{afet: (düzeltilmiş üç sınıf olasılığı [n,3], gerçek derece [n])}"""
    p, g = z["gercek_p"].astype(float) * w, z["gercek_goruntu"]
    p = np.stack([p[:, 0], p[:, 1:-1].sum(1), p[:, -1]], 1) / p.sum(1, keepdims=True)
    y, d = np.array([0, 0, 1, 1, 2] if len(w) == 4 else [0, 0, 1, 2])[z["gercek_derece"]], z["disaster"][g]
    return {str(u): (p[d == u], y[d == u]) for u in np.unique(d)}


def olc_piksel(v):
    cm, b = v
    tp, sup, prd = np.diag(cm)[1:], cm[1:].sum(1), cm[:, 1:].sum(0)
    f = 200 * tp / np.maximum(sup + prd, 1)
    return {"f1w": (f * sup).sum() / sup.sum(), "f1m": f[sup > 0].mean(), "f1_loc": 200 * cm[1:, 1:].sum() / (sup.sum() + prd.sum()),
            "f1_dmg": f[1], "f1_des": f[2], "rec_des": 100 * tp[2] / max(sup[2], 1),
            "cwece": 100 * np.abs(b[..., 2] - b[..., 1]).sum(-1).mean() / max(b[0, :, 0].sum(), 1)}


def skor(q, y):
    k = q.argmax(1)
    C = np.zeros((3, 3))
    np.add.at(C, (y, k), 1)
    t, p, ok, conf = C.sum(1), C.sum(0), (k == y).mean(), q.max(1).mean()
    return {"dogruluk": 100 * ok, "makro": 100 * (2 * np.diag(C) / np.maximum(t + p, 1))[t > 0].mean(), "sapma": 100 * abs(conf - ok), "guven": 100 * conf}


TOHUM = {11: 0, 22: 1, 33: 2}  # field_reports.py tohumları sırayla adlandırır; aynı ad, aynı rastgele bildirimler demektir


def olc_bina(v, ad, lam=3.0, n=25, cekilis=20):
    """Haritanın kendisi ve n saha bildiriminden sonrası (field_reports.py ile aynı kural)."""
    p, y = v
    r = skor(p, y)
    if len(y) >= 4 * n:
        L, g, t = np.log(p.clip(1e-6)), np.random.default_rng(zlib.crc32(f"{ad}|{n}".encode())), []
        for _ in range(cekilis):
            i = g.permutation(len(y))
            i, k = i[:n], i[n:]
            t.append(list(skor(apply(p[k], fit(L[i], y[i], lam), 1), y[k]).values()))
        r.update({f"{k}_{n}": q for k, q in zip(("dogruluk", "makro", "sapma", "guven"), np.mean(t, 0))})
    return r


def havuz(once, sonra, seeds, B, blok=500):
    """Bütün görüntüler birlikte: [ölçüt][önce, sonra][tohum] ve bootstrap değerleri; bölgeler ve tohumlar yeniden çekilir."""
    r, X = np.random.default_rng(0), []
    for f in (once, sonra):
        z = [yukle(f.replace("{t}", str(t))) for t in seeds]
        X.append((np.stack([q["cm_adj"] for q in z]).astype(np.float64), z[0]["stems"], z[0]["region"]))
    assert np.array_equal(X[0][1], X[1][1]), "görüntüler farklı"
    _, g = np.unique(X[0][2], return_inverse=True)
    C, S = g.max() + 1, len(seeds)
    G = np.zeros((2, S, C, 16))
    for i in (0, 1):
        for s in range(S):
            np.add.at(G[i, s], g, X[i][0][s].reshape(len(g), 16))
    def olc(c):
        c = c.reshape(*c.shape[:-1], 4, 4)
        tp, sup, prd = np.diagonal(c, axis1=-2, axis2=-1)[..., 1:], c[..., 1:, :].sum(-1), c[..., 1:].sum(-2)
        f = 200 * tp / np.maximum(sup + prd, 1)
        return np.stack([(f * sup).sum(-1) / sup.sum(-1), f.mean(-1), 200 * c[..., 1:, 1:].sum((-2, -1)) / (sup.sum(-1) + prd.sum(-1))])
    nokta, W = olc(G.sum(2)), r.multinomial(C, np.full(C, 1 / C), B).astype(np.float64)
    boot = np.concatenate([olc(np.einsum("bc,iscx->isbx", W[j:j + blok], G)) for j in range(0, B, blok)], -1)  # [ölçüt, 2, tohum, B]
    si = r.integers(0, S, (B, S))
    boot = boot[..., si.T, np.arange(B)].mean(2)  # [ölçüt, 2, B]
    ci, out = lambda v: np.percentile(v, [2.5, 97.5]).round(2).tolist(), {"n_goruntu": len(g), "n_bolge": int(C), "n_tohum": S, "sonuc": {}}
    for k, v, b in zip(("f1w", "f1m", "f1_loc"), nokta, boot):
        d = v[1] - v[0]
        q = out["sonuc"][k] = {"once": round(v[0].mean(), 2), "sonra": round(v[1].mean(), 2), "fark": round(d.mean(), 2), "fark_ci95": ci(b[1] - b[0]),
                               "sonra_ci95": ci(b[1]), "once_ci95": ci(b[0]), "tohum_fark": d.round(2).tolist()}
        print(f"{k:12s} {q['once']:6.2f} → {q['sonra']:6.2f}  fark {q['fark']:+.2f} {q['fark_ci95']}  tohum {q['tohum_fark']}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", nargs="+", required=True, help="{t} tohumla değiştirilir")
    ap.add_argument("--sonra", nargs="+", required=True)
    ap.add_argument("--prior", default=None, help="bina tabloları için sınıf oranı düzeltmesi")
    ap.add_argument("--prior-sonra", nargs="+", default=None, help="--sonra dosyalarıyla aynı sırada; verilmezse --prior; yok: düzeltmesiz")
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    ap.add_argument("--haric", nargs="*", default=[], help="hesaba katılmayan afetler")
    ap.add_argument("--havuz", action="store_true", help="bütün pikseller birlikte, bölge bootstrap'ı (tek önce ve tek sonra dosyası)")
    ap.add_argument("--ham", action="store_true", help="sınıf oranı düzeltmesi olmadan")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    def yaz(o):
        if a.out:
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
            json.dump(o, open(a.out, "w"), ensure_ascii=False, indent=1)

    if a.havuz:
        return yaz(havuz(a.once[0], a.sonra[0], a.seeds, a.B))

    def oku(paths, priors, t):
        D = {}
        for f, pr in zip(paths, priors):
            z = yukle(f.replace("{t}", str(t)))
            for u, v in (bina(z, np.ones(4) if a.ham or pr == "yok" else prior_weights(pr, 4)) if "gercek_p" in z.files else piksel(z, a.ham)).items():
                assert u not in D, f"{u} iki dosyada birden var"
                D[u] = olc_bina(v, f"{u}{TOHUM.get(t, t)}") if "gercek_p" in z.files else olc_piksel(v)
        return D

    X = [[oku(P, Q, t) for t in a.seeds] for P, Q in ((a.once, [a.prior] * len(a.once)), (a.sonra, a.prior_sonra or [a.prior] * len(a.sonra)))]
    olay = sorted(set.intersection(*(set(d) for x in X for d in x)) - set(a.haric))
    olcut = [k for k in X[0][0][olay[0]] if all(k in d[u] for x in X for d in x for u in olay)]
    V = np.array([[[[d[u][k] for u in olay] for d in x] for x in X] for k in olcut])  # [ölçüt, 2, tohum, olay]
    r = np.random.default_rng(0)
    S, E = V.shape[2:]
    si, ei = r.integers(0, S, (a.B, S)), r.integers(0, E, (a.B, E))
    out = {"n_olay": E, "n_tohum": S, "olaylar": olay, "sonuc": {}}
    for k, (o, s) in zip(olcut, V):
        f, ci = s - o, lambda v: np.percentile(v[si].mean(1)[np.arange(a.B)[:, None], ei].mean(1), [2.5, 97.5]).round(2).tolist()
        m = f.mean(0)
        out["sonuc"][k] = {"once": round(o.mean(), 2), "sonra": round(s.mean(), 2), "fark": round(f.mean(), 2), "fark_ci95": ci(f), "sonra_ci95": ci(s), "once_ci95": ci(o),
                           "fark_ortanca": round(float(np.median(m)), 2), "artan": int((m > 0).sum()), "tohum_fark": f.mean(1).round(2).tolist(),
                           "olay": {u: [round(float(x), 2), round(float(y), 2)] for u, x, y in zip(olay, o.mean(0), s.mean(0))}}
        q = out["sonuc"][k]
        print(f"{k:12s} {q['once']:6.2f} → {q['sonra']:6.2f}  fark {q['fark']:+.2f} {q['fark_ci95']}  ortanca {q['fark_ortanca']:+.2f}  artan {q['artan']}/{E}  tohum {q['tohum_fark']}")
    yaz(out)


if __name__ == "__main__":
    main()
