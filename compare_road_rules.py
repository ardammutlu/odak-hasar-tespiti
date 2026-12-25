"""Yol riski kuralının seçenekleri: öğrenen modeller ve kısa yol dilimleri, aynı koşulda (evaluate_roads.py verisi).

Soru 1: Kapanmalardan öğrenen bir model, tek tampon ve tek eşikten oluşan kuralı geçer mi?
Soru 2: Uzun bir yol parçasında tek yıkık binanın payı seyrelir. R, parçanın tamamı yerine 10-40 m'lik dilimlerinin en çok
        örtüleninden hesaplanırsa daha iyi olur mu?
Her kent sırayla dışarıda bırakılır; tampon, eşik, model ayarı ve karar eşiği yalnızca diğer dört kentte seçilir (öğrenen
modellerde iç içe kent dışarıda bırakma). Seçenekler, kuralla aynı uzunlukta yol işaretletilerek karşılaştırılır.

  python compare_road_rules.py            (veri: data/roads/*.json.gz, bkz. prepare_roads.py; yaklaşık 2 dakika)
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from shapely.ops import substring
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate_roads import CITIES, THR, auc, avg_precision, cover_ratio, fbeta, graph, load

SLICES, BUFS = (10, 20, 40), (5, 7.5, 10, 12.5, 15, 20)              # dilim uzunluğu ve tampon (m)
STHR = (5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 99)           # dilim kuralının eşiği (%)
FEW = ["R5", "R12", "R25", "yakin", "uzunluk", "genislik"]
FREE = ("genislik", "kavsak")                                        # artırma modelinde yönü serbest bırakılanlar
MODELS = {"logistic_6": (FEW, (0.003, 0.03, 0.3, 3)), "logistic_15": (None, (0.003, 0.03, 0.3, 3)), "boosting_15": (None, (30, 60, 120, 240))}
PTHR = np.r_[0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3]


def features(args):
    """Bir kentin her yol parçası için özellikler, R ve dilim kuralının değerleri."""
    aoi, data = args
    d = load(aoi, data)
    L, P, k = np.array(d["lines"], object), np.array(d["polys"], object), d["cls"]
    X = {f"R{int(b)}": cover_ratio(d["lines"], d["w"], P[k == 3], k[k == 3], 0, b) / 100 for b in (5, 12.5, 25)}
    X["R5_hasarli"] = cover_ratio(d["lines"], d["w"], P[k == 2], np.full((k == 2).sum(), 3), 0, 5) / 100
    for ad, c, rs in (("yakin", 3, (15, 30, 50)), ("yakin_hasarli", 2, (30,))):
        G = P[k == c]
        t, area = shapely.STRtree(G), shapely.area(G)
        X[ad] = -np.log1p([min(G[t.nearest(g)].distance(g), 300) for g in L])
        for r in rs:
            i, j = t.query(L, predicate="dwithin", distance=r)
            X[f"{ad}_n{r}"] = np.log1p(np.bincount(i, minlength=len(L)))
            if c == 3 and r < 50:
                X[f"{ad}_alan{r}"] = np.sqrt(np.bincount(i, area[j], len(L))) / 20
    xy, u, v = graph(d)
    deg = np.bincount(np.r_[u, v], minlength=len(xy))
    X.update(uzunluk=np.log(d["len"].clip(3)), genislik=d["w"] / 10, kavsak=np.minimum(deg[u], deg[v]).astype(float))
    S, near = {}, np.unique(shapely.STRtree(P[k == 3]).query(L, predicate="dwithin", distance=60)[0])
    for m in SLICES:
        G, I = [], []
        for i in near:
            e = np.linspace(0, L[i].length, max(1, int(np.ceil(L[i].length / m))) + 1)
            G += [substring(L[i], a, b) for a, b in zip(e[:-1], e[1:])]
            I += [i] * (len(e) - 1)
        for b in BUFS:
            S[m, b] = np.zeros(len(L))
            np.maximum.at(S[m, b], I, cover_ratio(G, d["w"][I], P[k == 3], k[k == 3], 0, b))
    return aoi, {"X": X, "S": S, "R": 100 * X["R12"], "y": d["y"], "L": d["len"],
                 "mid": np.array([g.interpolate(0.5, normalized=True).coords[0] for g in L])}


def fit(Z, towns, model, par):
    cols = MODELS[model][0] or list(Z[towns[0]]["X"])
    A = lambda c: np.stack([Z[c]["X"][q] for q in cols], 1)
    y = np.concatenate([Z[c]["y"] for c in towns])
    w = np.concatenate([np.full(len(Z[c]["y"]), 1 / len(Z[c]["y"])) for c in towns])  # her kentin ağırlığı eşit
    w *= len(w) / w.sum()
    if model.startswith("boosting"):
        m = HistGradientBoostingClassifier(max_iter=par, learning_rate=0.05, max_leaf_nodes=6, min_samples_leaf=60, l2_regularization=5,
                                           monotonic_cst=[int(q not in FREE) for q in cols], random_state=0)
        m.fit(np.concatenate([A(c) for c in towns]), y, sample_weight=w)
    else:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=par, max_iter=2000))
        m.fit(np.concatenate([A(c) for c in towns]), y, logisticregression__sample_weight=w)
    return lambda c: m.predict_proba(A(c))[:, 1]


def fold(args):
    """Dışarıda bırakılan kent c: her seçeneğin puanı ve kendi eşiğiyle işaretledikleri."""
    c, Z = args
    rest = [k for k in CITIES if k != c]
    f2 = lambda s: np.mean([fbeta(Z[k]["y"], s(k), 2) for k in rest])
    t = max(THR, key=lambda t: f2(lambda k: Z[k]["R"] > t))
    m, b, q = max(((m, b, q) for m in SLICES for b in BUFS for q in STHR), key=lambda v: f2(lambda k: Z[k]["S"][v[0], v[1]] > v[2]))
    out = {"rule": (Z[c]["R"], Z[c]["R"] > t, {"thr": t}),
           "slices": (Z[c]["S"][m, b] + 1e-6 * Z[c]["R"], Z[c]["S"][m, b] > q, {"slice": m, "buffer": b, "thr": q})}
    for ad, (_, grid) in MODELS.items():
        inner = {g: {k: fit(Z, [r for r in rest if r != k], ad, g)(k) for k in rest} for g in grid}
        g = max(grid, key=lambda g: np.mean([avg_precision(Z[k]["y"], inner[g][k]) for k in rest]))
        e = max(PTHR, key=lambda e: f2(lambda k: inner[g][k] > e))
        p = fit(Z, rest, ad, g)(c)
        out[ad] = (p, p > e, {"par": g, "thr": float(e)})
    return c, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/roads")
    ap.add_argument("--out", default="results/road_alternatives.json")
    a = ap.parse_args()
    n = min(4, os.cpu_count() or 1)
    with ProcessPoolExecutor(n) as ex:
        Z = dict(ex.map(features, [(c, a.data) for c in CITIES]))
        F = dict(ex.map(fold, [(c, Z) for c in CITIES]))
    W = np.concatenate([Z[c]["mid"][Z[c]["y"]] for c in CITIES])
    P = cKDTree(W).query_pairs(100, output_type="ndarray")  # yan yana kapanmalar tek küme (evaluate_roads.cluster_ci ile aynı)
    k, lab = connected_components(coo_matrix((np.ones(len(P)), (P[:, 0], P[:, 1])), (len(W), len(W))), directed=False)
    boot = np.random.default_rng(0).integers(0, k, (5000, k))
    size, res, hits = np.bincount(lab, minlength=k), {}, {}
    for m in ("rule", "slices", *MODELS):
        s, own, h, A = np.zeros(2), np.zeros(4), [], []
        for c in CITIES:
            y, L, (p, f, sec) = Z[c]["y"], Z[c]["L"], F[c][m]
            o = np.argsort(-p, kind="stable")
            same = np.zeros(len(y), bool)
            same[o[np.cumsum(L[o]) <= L[F[c]["rule"][1]].sum() * (1 + 1e-9)]] = True  # kuralla aynı uzunluk
            if m == "rule":
                same = f
            s += [(same & y).sum(), same.sum()]
            own += [(f & y).sum(), f.sum(), L[f].sum(), L.sum()]
            h.append(same[y])
            A.append((auc(y, p), avg_precision(y, p)))
        hits[m] = np.concatenate(h).astype(float)
        dif = hits[m] - hits["rule"]
        bs = np.bincount(lab, dif, k)[boot].sum(1) / size[boot].sum(1)
        res[m] = {"auc": round(float(np.mean([v[0] for v in A])), 3), "ap": round(float(np.mean([v[1] for v in A])), 3),
                  "same_length": {"hit": int(s[0]), "precision": round(100 * s[0] / s[1], 1), "diff": round(100 * float(dif.mean()), 1),
                                  "diff_ci": np.percentile(100 * bs, [2.5, 97.5]).round(1).tolist()},
                  "own_threshold": {"hit": int(own[0]), "precision": round(100 * own[0] / own[1], 1), "length_pct": round(100 * own[2] / own[3], 2)},
                  "chosen": {c: F[c][m][2] for c in CITIES}}
        r = res[m]
        print(f"{m:12s} AUC {r['auc']:.3f} AP {r['ap']:.3f} | aynı uzunlukta {r['same_length']['hit']}/{len(W)} (fark {r['same_length']['diff']:+.1f} puan "
              f"{r['same_length']['diff_ci']}, isabet %{r['same_length']['precision']}) | kendi eşiğiyle {r['own_threshold']}", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"n_closures": len(W), "n_clusters": int(k), "methods": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
