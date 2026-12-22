"""Dergi tabloları: tohumlar üzerinden ortalama ± standart sapma, %95 güven aralığı, eşleştirilmiş farklar.

Güven aralığı iki düzeyli kümeli bootstrap'tir: her yinelemede tohumlar ve test bölgeleri (≈2 km hücre)
geri koymalı çekilir; bölgeler küme alınır çünkü komşu karolar bağımsız değildir. Farklar aynı çekilişle
(aynı tohum, aynı bölgeler) hesaplanır.

  python journal_stats.py --dir results/journal
Beklenen: <dir>/seed*/{s1_baseline,s2_kd_ce,s3_kd_coral,s4_coral,teacher}.npz
"""
import argparse
import glob
import json
import os

import numpy as np

MODELS = {"teacher": "Öğretmen (T=100)", "s1_baseline": "Öğrenci (CE)", "s2_kd_ce": "Öğrenci + KD",
          "s4_coral": "Öğrenci + CORAL", "s3_kd_coral": "Öğrenci + KD + CORAL"}
METRICS = {"f1w": "Ağırlıklı F1", "f1m": "Makro F1", "f1_no": "Hasarsız F1", "f1_dmg": "Hasarlı F1",
           "f1_des": "Yıkık F1", "f1_loc": "Bina F1", "ece": "ECE", "nll": "NLL"}
PAIRS = [("s3_kd_coral", "teacher"), ("s1_baseline", "teacher"), ("s3_kd_coral", "s1_baseline"),
         ("s2_kd_ce", "s1_baseline"), ("s4_coral", "s1_baseline"), ("s3_kd_coral", "s2_kd_ce"),
         ("s3_kd_coral", "s4_coral")]


def metrics(cm, bins, nll):
    """cm [...,4,4], bins [...,15,3], nll [...] -> her ölçüt için [...] dizisi. F1'ler yüzde."""
    cm = cm.astype(float)
    tp = np.einsum("...ii->...i", cm)[..., 1:]
    sup, prd = cm[..., 1:, :].sum(-1), cm[..., :, 1:].sum(-2)
    f1 = 200 * tp / np.maximum(sup + prd, 1)
    loc = 200 * cm[..., 1:, 1:].sum((-1, -2)) / np.maximum(sup.sum(-1) + prd.sum(-1), 1)
    n = np.maximum(bins[..., 0].sum(-1), 1)
    return {"f1w": (f1 * sup).sum(-1) / np.maximum(sup.sum(-1), 1), "f1m": f1.mean(-1), "f1_no": f1[..., 0],
            "f1_dmg": f1[..., 1], "f1_des": f1[..., 2], "f1_loc": loc,
            "ece": np.abs(bins[..., 2] - bins[..., 1]).sum(-1) / n, "nll": nll / n}


def load(d):
    data, ref = {}, None
    for sd in sorted(glob.glob(os.path.join(d, "seed*"))):
        for m in MODELS:
            p = os.path.join(sd, m + ".npz")
            if not os.path.exists(p):
                continue
            z = np.load(p)
            if not z["done"].all():
                print(f"UYARI: {p} tamamlanmamış, atlandı")
                continue
            if ref is None:
                ref = {k: z[k] for k in ("stems", "disaster", "region")}
            assert np.array_equal(ref["stems"], z["stems"]), f"{p}: test görüntüleri farklı"
            data.setdefault(m, {})[os.path.basename(sd)] = {k: z[k] for k in ("cm", "bins", "nll")}
    return data, ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/journal")
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    data, ref = load(a.dir)
    if not data:
        raise SystemExit("Tamamlanmış sonuç yok: " + a.dir)
    seeds = sorted(set.intersection(*[set(v) for v in data.values()]))
    if not seeds:
        raise SystemExit("Bütün modellerin ortak tamamlandığı tohum yok")
    regs, ci = np.unique(ref["region"], return_inverse=True)
    C, S = len(regs), len(seeds)
    print(f"{len(ref['stems'])} test görüntüsü · {C} bölge · tohumlar: {seeds}")
    if S < 3:
        print("UYARI: 3'ten az tohum var; ± ve güven aralığı makaleye konmamalı.")

    rng = np.random.default_rng(a.seed)
    W = rng.multinomial(C, np.full(C, 1 / C), size=a.B).astype(float)  # [B, C]
    SI = rng.integers(0, S, (a.B, S))                                   # [B, S]
    point, per_seed, boot = {}, {}, {}
    for m, runs in data.items():
        P, Bt = [], []
        for s in seeds:
            r = runs[s]
            P.append(metrics(r["cm"].sum(0), r["bins"].sum(0), r["nll"].sum(0)))
            agg = {k: np.zeros((C, *v.shape[1:])) for k, v in r.items()}
            for k, v in r.items():
                np.add.at(agg[k], ci, v)
            Bt.append(metrics(*[np.tensordot(W, agg[k], 1) for k in ("cm", "bins", "nll")]))
        per_seed[m] = {k: [float(p[k]) for p in P] for k in METRICS}
        point[m] = {k: float(np.mean(v)) for k, v in per_seed[m].items()}
        boot[m] = {k: np.take_along_axis(np.stack([b[k] for b in Bt], 1), SI, 1).mean(1) for k in METRICS}

    ci95 = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]
    out = {"seeds": seeds, "n_images": len(ref["stems"]), "n_regions": C, "B": a.B, "models": {}, "pairs": {},
           "per_disaster": {}}
    fmt = lambda k, v: f"{v:.3f}" if k in ("ece", "nll") else f"{v:.1f}"
    md = [f"Test: {len(ref['stems'])} görüntü, {C} bölge, tohumlar: {', '.join(seeds)}", "",
          "| Model | " + " | ".join(METRICS.values()) + " |", "|---" * (len(METRICS) + 1) + "|"]
    for m in [m for m in MODELS if m in data]:
        out["models"][m] = {k: {"mean": point[m][k], "std": float(np.std(per_seed[m][k], ddof=1)) if S > 1 else None,
                                "ci95": ci95(boot[m][k]), "seeds": per_seed[m][k]} for k in METRICS}
        cell = lambda k: (fmt(k, point[m][k]) + (f" ± {fmt(k, out['models'][m][k]['std'])}" if S > 1 else "")
                          + " [" + "; ".join(fmt(k, v) for v in out["models"][m][k]["ci95"]) + "]")
        md.append(f"| {MODELS[m]} | " + " | ".join(cell(k) for k in METRICS) + " |")
    md += ["", "Eşleştirilmiş farklar (A − B). Aralık 0'ı içeriyorsa fark gösterilememiştir.", "",
           "| A − B | Ölçüt | Fark | %95 GA | Sonuç |", "|---|---|---|---|---|"]
    for x, y in PAIRS:
        if x not in data or y not in data:
            continue
        for k in ("f1w", "f1m", "ece", "nll"):
            d, g = point[x][k] - point[y][k], ci95(boot[x][k] - boot[y][k])
            better = (d > 0) == k.startswith("f1")
            res = "fark gösterilemedi" if g[0] <= 0 <= g[1] else ("A daha iyi" if better else "B daha iyi")
            out["pairs"][f"{x}-{y}|{k}"] = {"diff": d, "ci95": g, "result": res}
            f = (lambda v: f"{v:+.3f}") if k in ("ece", "nll") else (lambda v: f"{v:+.1f}")
            md.append(f"| {MODELS[x]} − {MODELS[y]} | {METRICS[k]} | {f(d)} | [{f(g[0])}; {f(g[1])}] | {res} |")
    ds = sorted(set(ref["disaster"]))
    md += ["", "Afet bazında ağırlıklı F1 (tohum ortalaması)", "",
           "| Afet | Görüntü | " + " | ".join(MODELS[m] for m in MODELS if m in data) + " |",
           "|---" * (2 + len(data)) + "|"]
    for d in ds:
        s = ref["disaster"] == d
        v = {m: float(np.mean([metrics(data[m][q]["cm"][s].sum(0), data[m][q]["bins"][s].sum(0),
                                       data[m][q]["nll"][s].sum(0))["f1w"] for q in seeds])) for m in MODELS if m in data}
        out["per_disaster"][d] = {"n": int(s.sum()), **v}
        md.append(f"| {d} | {int(s.sum())} | " + " | ".join(f"{x:.1f}" for x in v.values()) + " |")
    json.dump(out, open(os.path.join(a.dir, "summary.json"), "w"), ensure_ascii=False, indent=1)
    open(os.path.join(a.dir, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
