"""Yeni bir afetten gelen ilk birkaç bina bilgisi haritayı ne kadar düzeltir?

Ağ yeniden eğitilmez. Sahada derecesi öğrenilen N binayla yalnızca olasılıklar yeniden ayarlanır (vektör ölçekleme, Guo vd. 2017):
    q_k ∝ exp(a_k · log p_k + b_k),   (a, b) → (1, 0)'a doğru cezalı (sıfır bina = hiç değişiklik yok)
Cezanın büyüklüğü xBD doğrulama bölümünde seçilir; test bölümünde, görülmemiş afetlerde ve iki deprem kentinde yalnızca uygulanır.
Ölçüler kalan binalarda (her bina bir kez): doğru derece payı, makro F1, |ortalama güven − doğruluk| ve ortalama güven. N bina rastgele
çekilir, çekiliş 20 kez tekrarlanır; sonuç çekilişlerin, tohumların ve afetlerin ortalamasıdır, güven aralığı afetler üzerinden
bootstrap'tır. Karşılaştırma için "taban": haritaya hiç bakmadan her binaya bildirilenlerin en sık derecesi verilir.
Gerçek saha bilgisi rastgele ve hatasız değildir; bu yüzden N = 25 için iki durum daha ölçülür: bilgilerin 5 yerden (görüntü ya da
250 m'lik hücre başına 5 bina) gelmesi ve her bilginin %20 olasılıkla yanlış derece taşıması.

Girdi: evaluate_buildings.py tabloları (<klasör>/<bölüm>_<tohum>.npz) ve istenirse evaluate_event.py --footprints çıktısı.
--roads verilirse düzeltilen haritanın yol riski sonucu da ölçülür (N = 25, tohum başına 4 çekiliş).
  python field_reports.py --tables results/buildings --prior checkpoints/prior.json --out results/field_reports.json
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from odak.field import apply, fit

NS, LAMS, DRAWS = (10, 25, 50, 100), (0.3, 1.0, 3.0, 10.0), 20
METRICS = ("dogruluk", "makro", "sapma", "guven")
MODES = {"rastgele": (0, 0.0), "5 yerden": (5, 0.0), "%20 hatalı": (0, 0.2)}  # yer başına bina (0: rastgele), yanlış bilgi payı


def score(q, y):
    d = q.argmax(1)
    C = np.zeros((3, 3))
    np.add.at(C, (y, d), 1)
    t, p = C.sum(1), C.sum(0)
    ok, conf = (d == y).mean(), q.max(1).mean()
    return np.array([ok, (2 * np.diag(C) / np.maximum(t + p, 1))[t > 0].mean(), abs(conf - ok), conf]) * 100


def one(job):
    """Bir afet, bir tohum ve bir N: (önce, sonra, taban) ölçüleri [çekiliş, 3, 4]."""
    p, y, g, n, lam, draws, key, mode = job
    spot, wrong = MODES[mode]
    L, r, out = np.log(p.clip(1e-6)), np.random.default_rng(zlib.crc32(f"{key}|{n}".encode())), []
    for _ in range(draws):
        i = r.permutation(len(y))
        if spot:  # rastgele sıradaki yerlerin her birinden en çok `spot` bina, N dolana kadar
            _, first = np.unique(g[i], return_index=True)
            rank = {q: s for s, q in enumerate(g[i][np.sort(first)])}
            order = np.lexsort((np.arange(len(i)), [rank[q] for q in g[i]]))
            q = i[order]
            nth = np.arange(len(q)) - np.maximum.accumulate(np.where(np.r_[True, g[q][1:] != g[q][:-1]], np.arange(len(q)), 0))
            i = np.r_[q[nth < spot], q[nth >= spot]]
        i, k = i[:n], i[n:]
        told = np.where(r.random(n) < wrong, (y[i] + r.integers(1, 3, n)) % 3, y[i]) if wrong else y[i]
        most = np.eye(3)[np.full(len(k), np.bincount(told, minlength=3).argmax())]
        out.append([score(p[k], y[k]), score(apply(p[k], fit(L[i], told, lam), 1), y[k]), score(most, y[k])])
    return np.array(out)


def tables(folder, split, w):
    """{afet: [(p [n,3] düzeltilmiş, y [n], yer [n]) her tohum için]}; en az 4·max(N) binası ve iki derecesi olan afetler."""
    D = {}
    for f in sorted(glob.glob(os.path.join(folder, f"{split}_*.npz"))):
        z = np.load(f)
        if int(z["n"]) != len(z["stems"]):
            raise SystemExit(f"Yarım bina tablosu: {f} ({int(z['n'])}/{len(z['stems'])} görüntü)")
        p, g = z["gercek_p"].astype(float) * w, z["gercek_goruntu"]
        p = np.stack([p[:, 0], p[:, 1:-1].sum(1), p[:, -1]], 1) / p.sum(1, keepdims=True)
        y = np.array([0, 0, 1, 1, 2] if len(w) == 4 else [0, 0, 1, 2])[z["gercek_derece"]]
        for u in np.unique(z["disaster"]):
            m = z["disaster"][g] == u
            if m.sum() >= 4 * max(NS) and len(np.unique(y[m])) > 1:
                D.setdefault(str(u), []).append((p[m], y[m], g[m]))
    return D


def cities(folder, event, w3):
    D = {}
    for f in sorted(glob.glob(os.path.join(folder, "AOI*_*.npz"))):
        aoi = os.path.basename(f).split("_")[0]
        e = json.loads(gzip.open(os.path.join(event, f"{aoi}.json.gz"), "rb").read())
        g, p = np.array([b["grade"] for b in e["buildings"]]), np.load(f)["Z"].astype(float) * w3
        cell = np.array([np.floor(np.mean(b["xy"], 0) / 250) @ (1, 10_000) for b in e["buildings"]]).astype(int)
        D.setdefault(e["name"], []).append(((p / p.sum(1, keepdims=True))[g > 0], g[g > 0] - 1, cell[g > 0]))
    return D


def run(ex, D, lam, draws=DRAWS, ns=NS, mode="rastgele"):
    """-> {N: [afet, 3, 4]} (çekiliş ve tohum ortalaması)"""
    jobs = [(*q, n, lam, draws, f"{u}{s}", mode) for n in ns for u in D for s, q in enumerate(D[u])]
    res = iter(ex.map(one, jobs, chunksize=4))
    return {n: np.array([np.mean([next(res).mean(0) for _ in D[u]], 0) for u in D]) for n in ns}


def road(job):
    """Bir kent, bir ağ ve bir çekiliş için düzeltilmiş haritayla yol kuralının sonucu; draw None ise haritanın kendisi."""
    f, event, roads, w3, lam, draw = job
    from evaluate_event import load, measure
    aoi, seed = os.path.basename(f)[:-4].split("_")
    e = json.loads(gzip.open(os.path.join(event, f"{aoi}.json.gz"), "rb").read())
    Z = np.load(f)["Z"].astype(float) * w3
    Z /= Z.sum(1, keepdims=True)
    if draw is not None:
        g = np.array([b["grade"] for b in e["buildings"]])
        i = np.random.default_rng(zlib.crc32(f"{aoi}{seed}25{draw}".encode())).permutation(np.flatnonzero(g > 0))[:25]
        Z = apply(Z, fit(np.log(Z[i].clip(1e-6)), g[i] - 1, lam), 1)
    r = measure(e, load(aoi, roads), Z, np.ones(3))[0]
    m = r["roads"]["model"]
    return e["name"], draw is not None, {"bulunan": m["hit"], "kapali": r["roads"]["n_blocked"], "uzunluk": m["length_pct"], "isabet": m["precision"],
                                         "rota": r["roads"]["routes"]["model"]["blocked_pct"], "yikik_yakalama": r["buildings"]["recall"],
                                         "yikik_isabet": r["buildings"]["precision"]}


def table(X, names, B=10000):
    r = np.random.default_rng(0).integers(0, len(names), (B, len(names)))
    ci = lambda v: np.percentile(v[r].mean(1), [2.5, 97.5]).round(3).tolist()
    tek = lambda x, j: {"once": x[:, 0, j].mean(), "sonra": x[:, 1, j].mean(), "taban": x[:, 2, j].mean(), "fark": (x[:, 1, j] - x[:, 0, j]).mean(),
                        "fark_ortanca": np.median(x[:, 1, j] - x[:, 0, j]), "fark_en_kotu": (x[:, 1, j] - x[:, 0, j]).min()}
    return {str(n): {**{m: {**{k: round(float(v), 3) for k, v in tek(x, j).items()}, "fark_ci95": ci(x[:, 1, j] - x[:, 0, j]),
                            "once_ci95": ci(x[:, 0, j]), "sonra_ci95": ci(x[:, 1, j])} for j, m in enumerate(METRICS)},
                     "afetler": {u: {m: x[i, :, j].round(2).tolist() for j, m in enumerate(METRICS)} for i, u in enumerate(names)}} for n, x in X.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default=None, help="evaluate_buildings.py tabloları; verilmezse yalnızca --footprints ölçülür ve --lam gerekir")
    ap.add_argument("--lam", type=float, default=None, help="Ceza; verilmezse xBD doğrulama bölümünde seçilir")
    ap.add_argument("--road-draws", type=int, default=4, help="Yol sonucu için ağ başına çekiliş")
    ap.add_argument("--prior", required=True)
    ap.add_argument("--footprints", default=None, help="evaluate_event.py --footprints klasörü")
    ap.add_argument("--event", default="data/event")
    ap.add_argument("--roads", default=None, help="evaluate_roads.py'nin veri klasörü (data/roads)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from odak.inference import prior_weights
    w, w3 = prior_weights(a.prior, 4), prior_weights(a.prior)
    assert a.tables or (a.lam and a.footprints), "--tables ya da --lam ile --footprints gerekli"
    S = {k: tables(a.tables, d, w) for k, d in (("val", "val"), ("test", "test"), ("gorulmemis", "ebd"))} if a.tables else {}
    if a.footprints:
        S["deprem"] = cities(a.footprints, a.event, w3)
    res = {"N": NS, "cekilis": DRAWS}
    with ProcessPoolExecutor(a.workers) as ex:
        # ceza: doğrulamada, bütün N'lerde güven sapması + doğruluk kaybı en az olan
        V = {lam: run(ex, S["val"], lam, 6) for lam in LAMS} if a.lam is None else {}
        skor = {lam: float(np.mean([x[:, 1, 0].mean() + x[:, 1, 1].mean() - x[:, 1, 2].mean() for x in v.values()])) for lam, v in V.items()}
        lam = a.lam or max(skor, key=skor.get)
        res.update(lam=lam, val_skor=skor)
        for k, D in S.items():
            if k == "val" or not D:
                continue
            res[k] = {"n_afet": len(D), "n_tohum": min(map(len, D.values())), "n_bina": sum(len(v[0][1]) for v in D.values()),
                      "sonuc": table(run(ex, D, lam), list(D)),
                      "dayaniklilik": {m: table(run(ex, D, lam, ns=(25,), mode=m), list(D))["25"] for m in MODES if m != "rastgele"}}
            for m, v in res[k]["dayaniklilik"].items():
                print(f"{k:10s} N= 25, {m}: " + " · ".join(f"{q} {v[q]['once']:.1f} → {v[q]['sonra']:.1f}" for q in METRICS), flush=True)
            for n, v in res[k]["sonuc"].items():
                print(f"{k:10s} N={n:>3s} ({len(D)} afet) " + " · ".join(f"{m} {v[m]['once']:.1f} → {v[m]['sonra']:.1f} ({v[m]['fark']:+.1f} {v[m]['fark_ci95']})" for m in METRICS), flush=True)
        if a.footprints and a.roads:
            J = [(f, a.event, a.roads, w3, lam, d) for f in sorted(glob.glob(os.path.join(a.footprints, "AOI*_*.npz"))) for d in (None, *range(a.road_draws))]
            Y = {}
            for name, after, v in ex.map(road, J):
                Y.setdefault(name, {}).setdefault("sonra" if after else "once", []).append(v)
            res["yol"] = {n: {k: {q: round(float(np.mean([v[q] for v in V])), 2) for q in V[0]} for k, V in y.items()} for n, y in Y.items()}
            print("yol:", json.dumps(res["yol"], ensure_ascii=False))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
    print("ceza:", lam, {k: round(v, 2) for k, v in skor.items()}, "->", a.out)


if __name__ == "__main__":
    main()
