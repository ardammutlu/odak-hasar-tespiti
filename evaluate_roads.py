"""Yol riski kuralının gerçek olayla ölçümü (6 Şubat 2023 depremleri, beş kent, uzman işaretli kapalı yollar).

R = yol tamponu alanının, yıkık (ve istenirse hasarlı) binaların enkaz tamponuyla örtülen payı (odak/geo.py ile aynı).
1) Sıralama gücü: AUC ve AP; karşılaştırma: en yakın yıkık binaya uzaklık.
2) Bir kenti dışarıda bırakma: tampon ve eşik diğer dört kentte ortalama F2 ile seçilir, dışarıdaki kentte ölçülür.
   (F2: kapalı yolu kaçırmak, açık yolu riskli işaretlemekten daha maliyetli. --beta 1 ile F1 de çalıştırılır.)
3) Rota deneyi: rastgele noktalardan yıkık binalara giden rotaların yüzde kaçı gerçekte kapalı bir yoldan geçiyor?

Kullanım:  python evaluate_roads.py            (veri: data/roads/*.json.gz, bkz. prepare_roads.py)
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from shapely.strtree import STRtree

CITIES = ["AOI04", "AOI05", "AOI18", "AOI12", "AOI20"]
OLD = (3.0, 7.5)                                                   # ilk sürüm: hasarlı 3 m, yıkık 7,5 m
GRID = [(0.0, d) for d in (5, 7.5, 10, 12.5, 15, 20, 25)] + [OLD, (4.0, 10), (6.0, 15), (8.0, 20)]
THR = (5, 10, 15, 20, 25, 30, 40, 50)                              # R eşiği (%)
DTHR = (2, 4, 6, 8, 10, 12, 15, 20, 25, 30)                        # uzaklık eşiği (m)
PENALTY = 20.0                                                     # riskli parçanın rota maliyeti çarpanı


def load(aoi: str, data: str) -> dict:
    d = json.loads(gzip.open(os.path.join(data, f"{aoi}.json.gz"), "rb").read())
    d["lines"] = [shapely.LineString(s["xy"]) for s in d["segments"]]
    d["w"] = np.array([s["w"] for s in d["segments"]], float)
    d["y"] = np.array([s["blocked"] for s in d["segments"]], bool)
    d["polys"] = [shapely.Polygon(b["xy"]).buffer(0) for b in d["buildings"]]
    d["cls"] = np.array([b["cls"] for b in d["buildings"]])
    d["len"] = shapely.length(d["lines"])
    return d


def cover_ratio(lines, widths, polys, cls, buf_damaged: float, buf_destroyed: float) -> np.ndarray:
    """Her yol parçası için R (%): odak/geo.py road_risk ile aynı alan oranı."""
    Z = [p.buffer(buf_destroyed if k == 3 else buf_damaged) for p, k in zip(polys, cls)
         if k == 3 or (k == 2 and buf_damaged > 0)]
    R = np.zeros(len(lines))
    if not Z:
        return R
    tree = STRtree(Z)
    for i, (g, w) in enumerate(zip(lines, widths)):
        road = g.buffer(w / 2, cap_style="flat")
        hit = tree.query(road, predicate="intersects")
        if len(hit):
            R[i] = 100 * road.intersection(shapely.union_all([Z[j] for j in hit])).area / max(road.area, 1e-6)
    return R


def auc(y, s):
    u, inv, n = np.unique(s, return_inverse=True, return_counts=True)
    e = np.cumsum(n)
    r = ((e - n + 1 + e) / 2)[inv]
    a, b = y.sum(), (~y).sum()
    return float((r[y].sum() - a * (a + 1) / 2) / (a * b)) if a and b else float("nan")


def avg_precision(y, s):
    o = np.argsort(-s, kind="stable")
    ss, tp = s[o], np.cumsum(y[o])
    last = np.r_[ss[1:] != ss[:-1], True]
    return float(np.sum(np.diff(np.r_[0, (tp / y.sum())[last]]) * (tp / np.arange(1, len(y) + 1))[last]))


def fbeta(y, s, beta):
    return (1 + beta ** 2) * (y & s).sum() / max(beta ** 2 * y.sum() + s.sum(), 1)


def cluster_ci(xy, hit, link=100.0, n_boot=5000, seed=0):
    """Yakalama oranının %95 aralığı. Yan yana kapalı parçalar bağımsız değildir: `link` metreden yakın olanlar tek küme
    sayılır ve kümeler geri koymalı çekilir. Dönen: [alt, üst], küme sayısı."""
    P = cKDTree(xy).query_pairs(link, output_type="ndarray")
    k, lab = connected_components(coo_matrix((np.ones(len(P)), (P[:, 0], P[:, 1])), (len(xy), len(xy))), directed=False)
    h, n = np.bincount(lab, hit, k), np.bincount(lab, minlength=k)
    b = np.random.default_rng(seed).integers(0, k, (n_boot, k))
    return np.percentile(100 * h[b].sum(1) / n[b].sum(1), [2.5, 97.5]).round(1).tolist(), int(k)


# ------------------------------------------------------------------ rota
def graph(d):
    ids = {}
    key = lambda p: ids.setdefault(tuple(p), len(ids))
    u = np.array([key(s["xy"][0]) for s in d["segments"]])
    v = np.array([key(s["xy"][-1]) for s in d["segments"]])
    return np.array(list(ids)), u, v


def route_edges(u, v, cost, n, src, dst):
    """Dijkstra; her (kaynak i, hedef) için geçilen parça numaraları."""
    a, b = np.minimum(u, v), np.maximum(u, v)
    o = np.lexsort((cost, b, a))
    keep = np.r_[True, (np.diff(a[o]) != 0) | (np.diff(b[o]) != 0)] & (a[o] != b[o])
    e = o[keep]
    where = {(x, y): k for x, y, k in zip(a[e].tolist(), b[e].tolist(), e.tolist())}
    dist, pre = dijkstra(coo_matrix((cost[e] + 1e-6, (a[e], b[e])), (n, n)).tocsr(), directed=False, indices=src,
                         return_predecessors=True)
    for i in range(len(src)):
        for j in dst[i]:
            p, k = [], int(j)
            while k != src[i]:
                q = int(pre[i, k])
                p.append(where[min(q, k), max(q, k)])
                k = q
            yield p


def route_test(d, masks: dict, n_src=100, n_dst=60, seed=0, n_boot=2000) -> dict:
    """Çıkış noktaları: yıkım alanı çevresinden rastgele düğümler. Hedefler: yıkık binalara en yakın düğümler."""
    xy, u, v = graph(d)
    n, r = len(xy), np.random.default_rng(seed)
    _, lab = connected_components(coo_matrix((np.ones(len(u)), (u, v)), (n, n)), directed=False)
    big = np.flatnonzero(lab == np.bincount(lab).argmax())
    D = np.array([p.centroid.coords[0] for p, k in zip(d["polys"], d["cls"]) if k == 3])
    goal = np.unique(big[cKDTree(xy[big]).query(D)[1]])
    c = D.mean(0)
    rad = np.quantile(np.hypot(*(D - c).T), 0.95) + 1500
    src = r.choice(big[np.hypot(*(xy[big] - c).T) < rad], n_src, replace=False)
    dst = [r.choice(goal, min(n_dst, len(goal)), replace=False) for _ in src]
    boot, out, base = r.integers(0, n_src, (n_boot, n_src)), {}, None
    for name, m in masks.items():
        cost = d["len"] * np.where(m, PENALTY, 1.0) if m is not None else d["len"]
        P = list(route_edges(u, v, cost, n, src, dst))
        hit = np.array([d["y"][p].any() for p in P]).reshape(n_src, -1).mean(1)
        L = np.array([d["len"][p].sum() for p in P]).sum()
        base = L if m is None else base
        out[name] = {"blocked_pct": round(100 * hit.mean(), 1),
                     "ci": np.percentile(100 * hit[boot].mean(1), [2.5, 97.5]).round(1).tolist(),
                     "detour_pct": round(100 * (L / base - 1), 1), "n_flagged": 0 if m is None else int(m.sum())}
    return out


def scores(args):
    aoi, data = args
    d = load(aoi, data)
    t = STRtree([p for p, k in zip(d["polys"], d["cls"]) if k == 3])
    dist = np.array([t.geometries[t.nearest(g)].distance(g) for g in d["lines"]])
    return aoi, dist, {g: cover_ratio(d["lines"], d["w"], d["polys"], d["cls"], *g) for g in GRID}


def flags(y, ln, s):
    k, n = int((y & s).sum()), int(y.sum())
    return {"hit": k, "n": n, "recall": round(100 * k / n, 1), "precision": round(100 * k / max(int(s.sum()), 1), 1),
            "n_flagged": int(s.sum()), "length_pct": round(100 * float(ln[s].sum() / ln.sum()), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/roads")
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--out", default="results/road_validation.json")
    a = ap.parse_args()
    D = {c: load(c, a.data) for c in CITIES}
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as ex:
        S = {c: (dist, R) for c, dist, R in ex.map(scores, [(c, a.data) for c in CITIES])}
    res = {"beta": a.beta, "grid": GRID, "thresholds": THR, "cities": {}}
    pick = lambda cs: max(((np.mean([fbeta(D[k]["y"], S[k][1][g] > t, a.beta) for k in cs]), g, t) for g in GRID for t in THR))[1:]
    pickd = lambda cs: max((np.mean([fbeta(D[k]["y"], S[k][0] < t, a.beta) for k in cs]), t) for t in DTHR)[1]
    pool = {k: np.zeros(5) for k in ("old", "new", "distance")}
    where, hits = [], {k: [] for k in pool}  # kapalı parçaların yeri ve her kuralda yakalanıp yakalanmadığı
    rng = np.random.default_rng(1)
    for c in CITIES:
        d, (dist, R), rest = D[c], S[c], [k for k in CITIES if k != c]
        y, ln = d["y"], d["len"]
        g, t = pick(rest)
        dt = pickd(rest)
        new, old, near = R[g] > t, R[OLD] > 50, dist < dt
        n = int(new.sum())
        same = np.zeros(len(y), bool)
        same[np.lexsort((rng.random(len(y)), dist))[:n]] = True
        rnd = np.zeros(len(y), bool)
        rnd[rng.choice(np.flatnonzero(dist < 200), n, replace=False)] = True
        close = dist < 30
        r = {"name": d["name"], "n_segments": len(y), "km": round(float(ln.sum()) / 1000), "n_blocked": int(y.sum()),
             "n_destroyed": int((d["cls"] == 3).sum()), "chosen": {"buf_damaged": g[0], "buf_destroyed": g[1], "thr": t, "distance": dt},
             "old": flags(y, ln, old), "new": flags(y, ln, new), "distance": flags(y, ln, near),
             "auc": {"R": auc(y, R[g]), "distance": auc(y, -dist)}, "ap": {"R": avg_precision(y, R[g]), "distance": avg_precision(y, -dist)},
             "auc_near30": {"R": auc(y[close], R[g][close]), "distance": auc(y[close], -dist[close])},
             "routes": route_test(d, {"shortest": None, "old": old, "new": new, "distance_same_n": same, "random_same_n": rnd, "experts": y})}
        where.append([g_.interpolate(0.5, normalized=True).coords[0] for g_, b in zip(d["lines"], y) if b])
        for k, s in (("old", old), ("new", new), ("distance", near)):
            hits[k].append(s[y])
            pool[k] += [(y & s).sum(), y.sum(), s.sum(), ln[s].sum(), ln.sum()]
        res["cities"][c] = r
        q = r["routes"]
        print(f"{d['name']:14s} seçilen tampon {g} eşik %{t} | yakalanan eski {r['old']['hit']}/{r['old']['n']} yeni {r['new']['hit']}/{r['new']['n']} "
              f"(isabet %{r['new']['precision']}, yolun %{r['new']['length_pct']}'i) | rota: en kısa %{q['shortest']['blocked_pct']} -> eski %{q['old']['blocked_pct']} "
              f"-> yeni %{q['new']['blocked_pct']} (+%{q['new']['detour_pct']} yol) · uzaklık %{q['distance_same_n']['blocked_pct']} · rastgele %{q['random_same_n']['blocked_pct']}", flush=True)
    CI = {k: cluster_ci(np.concatenate(where), np.concatenate(hits[k]).astype(float)) for k in pool}
    res["n_clusters"] = CI["new"][1]
    res["pooled"] = {k: {"hit": int(v[0]), "n": int(v[1]), "recall": round(100 * v[0] / v[1], 1), "ci": CI[k][0],
                         "precision": round(100 * v[0] / v[2], 1), "length_pct": round(100 * v[3] / v[4], 2)} for k, v in pool.items()}
    g, t = pick(CITIES)
    res["final_rule"] = {"buf_damaged": g[0], "buf_destroyed": g[1], "thr": t}
    ys, rs = np.concatenate([D[c]["y"] for c in CITIES]), np.concatenate([S[c][1][g] for c in CITIES])
    res["rate_by_R"] = [{"R": lab, "n": int(m.sum()), "blocked": int(ys[m].sum()), "pct": round(100 * float(ys[m].mean()), 2)}
                        for lab, m in (("0", rs == 0), ("0-25", (rs > 0) & (rs <= 25)), ("25-50", (rs > 25) & (rs <= 50)),
                                       ("50-75", (rs > 50) & (rs <= 75)), (">75", rs > 75))]
    m = {k: np.mean([r["routes"][k]["blocked_pct"] for r in res["cities"].values()]) for k in ("shortest", "old", "new", "distance_same_n", "random_same_n")}
    res["routes_mean"] = {k: round(float(v), 1) for k, v in m.items()}
    print("Toplam:", res["pooled"], "\nSon kural:", res["final_rule"], "\nR'ye göre kapanma oranı:", res["rate_by_R"], "\nRota ortalaması:", res["routes_mean"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
