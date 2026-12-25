"""Resmî xView2 puanı (4 hasar derecesi): tohum ortalaması ± std ve %95 güven aralığı.

Sayımlar evaluate_full.py --targets ile resmî hedef maskelerinden alınır; tanım DIUx-xView/xView2_scoring ile aynıdır.
Güven aralığı journal_stats.py'deki iki düzeyli bootstrap'tir (tohumlar ve ≈2 km'lik test bölgeleri).

  python xview2_stats.py --dir sonuc/results_v2                 # <model>_4.npz dosyası olan bütün modeller
"""
import argparse
import glob
import json
import os

import numpy as np

from odak.metrics import xview2_scores

ROWS = [("score", "xView2 puanı"), ("loc", "Bina F1"), ("damage", "Hasar (harmonik ortalama)"), ("no", "Hasarsız F1"),
        ("minor", "Az hasarlı F1"), ("major", "Ağır hasarlı F1"), ("destroyed", "Yıkık F1")]


KEYS = [("x2_dec", "Karar ağırlıkları doğrulamada seçilmiş (ana sonuç)"), ("x2", "Ham karar"), ("x2_adj", "Sınıf oranı düzeltilmiş"),
        ("x2t_dec", "İkinci sayım: hasar, kaçırılan binalar dâhil bütün bina piksellerinde (MambaBDA'nın açık kodundaki gibi)"),
        ("x2n_dec", "Bina bazında karar, resmî sayım"), ("x2tn_dec", "Bina bazında karar, ikinci sayım")]


def flat(n):
    s = xview2_scores(n)
    return {"score": s["score"], "loc": s["loc"], "damage": s["damage"],
            **{k: s["f1"][..., i] for i, k in enumerate(("no", "minor", "major", "destroyed"))}}


def measure(Z, B_, seed):
    """Aynı modelin tohumları -> sonuç sözlüğü ve tablo satırları."""
    assert all(np.array_equal(Z[0]["stems"], z["stems"]) for z in Z), "test görüntüleri farklı"
    regs, ci = np.unique(Z[0]["region"], return_inverse=True)
    C, S = len(regs), len(Z)
    rng = np.random.default_rng(seed)
    W, SI = rng.multinomial(C, np.full(C, 1 / C), size=B_).astype(float), rng.integers(0, S, (B_, S))
    out = {"n_images": len(ci), "n_regions": C, "n_seeds": S, "B": B_}
    md = [f"Resmî test bölümü: {len(ci)} görüntü, {C} bölge, {S} tohum", ""]
    boot = {}
    for key, title in KEYS:
        if any(key not in z.files for z in Z):
            continue
        per = [flat(z[key].sum(0)) for z in Z]
        B = []
        for z in Z:
            g = np.zeros((C, 5, 3))
            np.add.at(g, ci, z[key])
            B.append(flat(np.tensordot(W, g, 1)))
        out[key], boot[key] = {}, {}
        md += [title, "", "| Ölçüt | Ortalama ± std | %95 GA |", "|---|---|---|"]
        for k, ad in ROWS:
            v = [float(p[k]) for p in per]
            boot[key][k] = np.take_along_axis(np.stack([b[k] for b in B], 1), SI, 1).mean(1)
            lo, hi = np.percentile(boot[key][k], [2.5, 97.5])
            sd = float(np.std(v, ddof=1)) if S > 1 else None
            out[key][k] = {"mean": float(np.mean(v)), "std": sd, "ci95": [float(lo), float(hi)], "seeds": v}
            md.append(f"| {ad} | {np.mean(v):.1f}" + (f" ± {sd:.1f}" if S > 1 else "") + f" | [{lo:.1f}; {hi:.1f}] |")
        md.append("")
    for key, eski, ad in (("x2_dec", "x2", "karar ağırlıklarının"), ("x2_adj", "x2", "sınıf oranı düzeltmesinin"), ("x2t_dec", "x2_dec", "ikinci sayımın"),
                          ("x2n_dec", "x2_dec", "bina bazında kararın"), ("x2tn_dec", "x2t_dec", "bina bazında kararın (ikinci sayım)")):
        if key in boot:
            lo, hi = np.percentile(boot[key]["score"] - boot[eski]["score"], [2.5, 97.5])
            out[key + "_fark"] = {"diff": out[key]["score"]["mean"] - out[eski]["score"]["mean"], "ci95": [float(lo), float(hi)]}
            md += [f"{'Ham' if eski == 'x2' else 'Ağırlıklı'} karara göre {ad} etkisi: {out[key + '_fark']['diff']:+.1f} [{lo:+.1f}; {hi:+.1f}]", ""]
    return out, md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/journal_v2")
    ap.add_argument("--models", nargs="*", default=None, help="Verilmezse dört dereceli sonucu olan bütün modeller")
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    files = {}
    for p in sorted(glob.glob(os.path.join(a.dir, "seed*", "*_4.npz")) + glob.glob(os.path.join(a.dir, "topluluk", "*_4.npz"))):
        z, m = np.load(p), os.path.basename(p)[:-len("_4.npz")]
        if z["done"].all() and "x2" in z.files and (not a.models or m in a.models):
            files.setdefault(m, []).append(z)
    if not files:
        raise SystemExit("Resmî sayım içeren tamamlanmış sonuç yok (evaluate_full.py --targets)")
    out, md = {}, []
    for m in sorted(files, key=lambda m: (m != "m1_ce", m != "m1_ens", m)):
        out[m], t = measure(files[m], a.B, a.seed)
        md += [f"### {m}", "", *t, ""]
    json.dump({"models": out}, open(os.path.join(a.dir, "xview2.json"), "w"), ensure_ascii=False, indent=1)
    open(os.path.join(a.dir, "xview2.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
