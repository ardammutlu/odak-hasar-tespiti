"""Dergi tabloları: tohumlar üzerinden ortalama ± standart sapma, %95 güven aralığı, eşleştirilmiş farklar.

Güven aralığı iki düzeyli kümeli bootstrap'tir: her yinelemede tohumlar ve test bölgeleri (≈2 km hücre)
geri koymalı çekilir; bölgeler küme alınır çünkü komşu karolar bağımsız değildir. Farklar aynı çekilişle
(aynı tohum, aynı bölgeler) hesaplanır. Ana sonuç, sınıf oranı düzeltilmiş olasılıklardır (evaluate_full.py --prior);
düzeltmenin etkisi aynı çekilişle ayrıca verilir.

  python journal_stats.py --dir results/journal
Beklenen: <dir>/seed*/<model>.npz (model adları: MODELS). Bir modelin bütün ortak tohumlarda bulunması gerekir; --az ile
verilen modellerde gerekmez, onların farkları iki modelin ortak tohumlarında hesaplanır.
<dir>/topluluk/m1_ens.npz tek modeldir (üç tohumun ağları birlikte): standart sapması yoktur, güven aralığı yalnızca
test bölgelerinden gelir.
"""
import argparse
import glob
import json
import os

import numpy as np

MODELS = {"teacher": "BayeSiamMTL (T=100)", "f2_teacher": "BayeSiamMTL, ortak ayar", "s1_baseline": "Fast-SCNN (CE)", "s2_kd_ce": "Fast-SCNN + KD",
          "s4_coral": "Fast-SCNN + CORAL", "s3_kd_coral": "Fast-SCNN + KD + CORAL",
          "f1_fast": "Fast-SCNN, ortak ayar", "b1_fcsiam": "FC-Siam-conc", "b2_tinycd": "TinyCD",
          "m0_scratch": "Önerilen, ön eğitimsiz", "m1_ce": "Önerilen (CE)", "m1_ens": "Önerilen, 3 ağ birlikte", "m2_kd": "Önerilen + KD",
          "m4_coral": "Önerilen + CORAL", "m3_kd_coral": "Önerilen + KD + CORAL", "t2_convnext": "ConvNeXt-Tiny (öğretmen)"}
METRICS = {"f1w": "Ağırlıklı F1", "f1m": "Makro F1", "f1_no": "Hasarsız F1", "f1_dmg": "Hasarlı F1",
           "f1_des": "Yıkık F1", "f1_loc": "Bina F1", "f1w_b": "Ağırlıklı F1 (bina pikseli)",
           "f1m_b": "Makro F1 (bina pikseli)", "ece": "ECE", "cwece": "Sınıf bazlı ECE", "nll": "NLL"}
KAL = ("ece", "cwece", "nll")  # küçük olan iyi
PAIRS = [("s3_kd_coral", "teacher"), ("s1_baseline", "teacher"), ("s3_kd_coral", "s1_baseline"),
         ("s2_kd_ce", "s1_baseline"), ("s4_coral", "s1_baseline"), ("s3_kd_coral", "s2_kd_ce"), ("s3_kd_coral", "s4_coral"),
         ("m0_scratch", "s1_baseline"), ("f1_fast", "s1_baseline"), ("m0_scratch", "f1_fast"), ("m1_ce", "f1_fast"), ("f2_teacher", "teacher"), ("m1_ce", "f2_teacher"),
         ("m1_ce", "m0_scratch"), ("m1_ce", "s1_baseline"), ("m1_ce", "teacher"), ("m1_ens", "m1_ce"), ("t2_convnext", "m1_ens"),
         ("m1_ce", "b1_fcsiam"), ("m1_ce", "b2_tinycd"),
         ("m2_kd", "m1_ce"), ("m4_coral", "m1_ce"), ("m3_kd_coral", "m1_ce"), ("t2_convnext", "m1_ce"), ("m2_kd", "t2_convnext")]


def metrics(cm, bins, nll, bins_k=None):
    """cm [...,4,4], bins [...,15,3], nll [...], bins_k [...,K,15,3] -> her ölçüt için [...] dizisi. F1'ler yüzde."""
    cm = cm.astype(float)
    tp = np.einsum("...ii->...i", cm)[..., 1:]
    sup, prd = cm[..., 1:, :].sum(-1), cm[..., :, 1:].sum(-2)
    f1 = 200 * tp / np.maximum(sup + prd, 1)
    loc = 200 * cm[..., 1:, 1:].sum((-1, -2)) / np.maximum(sup.sum(-1) + prd.sum(-1), 1)
    # Yalnızca gerçek bina pikselleri: hasar sınıflaması bina bulma hatasından ayrı görülür. Kaçırılan bina yine hatadır,
    # ama arka plana taşan tahmin sayılmaz. Ana ölçütle karıştırılmamalı; tabloda ayrı sütundur.
    f1b = 200 * tp / np.maximum(sup + cm[..., 1:, 1:].sum(-2), 1)
    n = np.maximum(bins[..., 0].sum(-1), 1)
    ek = {} if bins_k is None else {"cwece": np.abs(bins_k[..., 2] - bins_k[..., 1]).sum(-1).mean(-1) / n}
    return {**ek, "f1w": (f1 * sup).sum(-1) / np.maximum(sup.sum(-1), 1), "f1m": f1.mean(-1), "f1_no": f1[..., 0],
            "f1_dmg": f1[..., 1], "f1_des": f1[..., 2], "f1_loc": loc,
            "f1w_b": (f1b * sup).sum(-1) / np.maximum(sup.sum(-1), 1), "f1m_b": f1b.mean(-1),
            "ece": np.abs(bins[..., 2] - bins[..., 1]).sum(-1) / n, "nll": nll / n}


# Belirsizliğin hataları göstermesi (evaluate_full.py, "unc"): ad -> (UNC sırası, ölçüt)
UNCM = {"auc_H": (0, "auc"), "auc_MI": (1, "auc"), "auc_ham": (2, "auc"), "bina_auc_H": (3, "auc"), "bina_auc_MI": (4, "auc"),
        "bina_bul20_H": (3, "bul"), "bina_bul20_MI": (4, "bul"), "bina_hata": (3, "hata"), "bina_kalan20": (3, "kalan"), "auc_tam": (5, "auc")}
PAY = 0.2  # denetlenen bina payı


def unc_scores(U, pay=PAY):
    """U [...,2,NU]: doğru ve yanlış kararların belirsizlik histogramı (küçükten büyüğe). Yüzde olarak:
    auc: rastgele bir hatanın rastgele bir doğru karardan daha belirsiz olma olasılığı (50 = bilgisiz);
    bul: en belirsiz `pay` kadarı denetlenince bulunan hata payı; hata: hata oranı; kalan: denetlenenler düzeltilince hata oranı."""
    U = U.astype(float)
    ok, er = U[..., 0, :], U[..., 1, :]
    nk, ne = ok.sum(-1), er.sum(-1)
    auc = (er * (np.cumsum(ok, -1) - 0.5 * ok)).sum(-1) / np.maximum(nk * ne, 1)
    n, e = np.cumsum((ok + er)[..., ::-1], -1), np.cumsum(er[..., ::-1], -1)  # en belirsizden başlayarak
    hedef = pay * (nk + ne)[..., None]
    j = np.argmax(n >= hedef, -1)[..., None]
    al = lambda x, i: np.where(i >= 0, np.take_along_axis(x, np.maximum(i, 0), -1), 0)[..., 0]
    n0, n1, e0, e1 = al(n, j - 1), al(n, j), al(e, j - 1), al(e, j)
    bul = (e0 + (e1 - e0) * (hedef[..., 0] - n0) / np.maximum(n1 - n0, 1e-9)) / np.maximum(ne, 1)
    hata = ne / np.maximum(nk + ne, 1)
    return {"auc": 100 * auc, "bul": 100 * bul, "hata": 100 * hata, "kalan": 100 * hata * (1 - bul)}


def unc_curve(U, n=51):
    """Denetlenen pay (0..1) -> bulunan hata payı, histogramdan."""
    ok, er = U.astype(float)
    x = np.concatenate([[0], np.cumsum((ok + er)[::-1]) / max((ok + er).sum(), 1)])
    y = np.concatenate([[0], np.cumsum(er[::-1]) / max(er.sum(), 1)])
    g = np.linspace(0, 1, n)
    return np.interp(g, x, y)


# karar türü -> npz alanları
KARAR = {"duzeltilmis": ("cm_adj", "bins_adj", "nll_adj", "bins_k_adj"), "ham": ("cm", "bins", "nll", "bins_k"),
         "bina": ("cm_obj", "bins", "nll", "bins_k")}


def load(d, skip=()):
    data, ref = {}, None
    for sd in sorted(glob.glob(os.path.join(d, "seed*"))):
        for m in MODELS:
            p = os.path.join(d, "topluluk", m + ".npz") if m == "m1_ens" else os.path.join(sd, m + ".npz")
            if not os.path.exists(p):
                continue
            z = np.load(p)
            if not z["done"].all():
                print(f"UYARI: {p} tamamlanmamış, atlandı")
                continue
            keep = ~np.isin(z["stems"], list(skip))
            if ref is None:
                ref = {k: z[k][keep] for k in ("stems", "disaster", "region")}
            assert np.array_equal(ref["stems"], z["stems"][keep]), f"{p}: test görüntüleri farklı"
            data.setdefault(m, {})[os.path.basename(sd)] = {k: z[k][keep] for v in (*KARAR.values(), ("unc",)) for k in v if k in z.files}
    return data, ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/journal")
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--karar", choices=[*KARAR], default=None,
                    help="duzeltilmis (varsayılan): sınıf oranı düzeltilmiş · ham: düzeltmesiz (summary_ham.*) · "
                         "bina: ham olasılıklarla her bina parçasına tek hasar sınıfı (summary_bina.*)")
    ap.add_argument("--ortusmesiz", default=None, metavar="overlap.json",
                    help="Eğitim alanıyla %%10'dan fazla örtüşen test karolarını çıkararak hesapla (duyarlılık analizi)")
    ap.add_argument("--az", nargs="*", default=[], metavar="MODEL", help="Bütün tohumları bitmemiş olsa da alınacak modeller")
    a = ap.parse_args()
    skip = json.load(open(a.ortusmesiz))["stems_%10+"] if a.ortusmesiz else ()
    data, ref = load(a.dir, skip)
    if not data:
        raise SystemExit("Tamamlanmış sonuç yok: " + a.dir)
    n = max(map(len, data.values()))
    eksik = [m for m in data if len(data[m]) < n and m not in a.az]  # ara tabloda bazı modellerin tohumları henüz bitmemiş olabilir
    if eksik:
        print("Atlandı (bütün tohumları bitmemiş): " + ", ".join(eksik))
        data = {m: v for m, v in data.items() if m not in eksik}
    adj = all("cm_adj" in r for v in data.values() for r in v.values())
    if a.karar is None and not adj:
        print("UYARI: düzeltilmiş sonuç olmayan dosya var; ham karar kullanılıyor.")
    ek = (f"_{a.karar}" if a.karar in ("ham", "bina") else "") + ("_ortusmesiz" if skip else "")
    a.karar = a.karar or ("duzeltilmis" if adj else "ham")
    # Sınıf bazlı ECE yalnızca bütün dosyalarda varsa hesaplanır (1. turun ilk sonuçlarında yoktur; --retest ekler)
    tam = all("bins_k" in r for v in data.values() for r in v.values())
    MT = {k: v for k, v in METRICS.items() if k != "cwece" or tam}
    alan = {k: v[:3 + tam] for k, v in KARAR.items()}
    seeds = sorted(set.intersection(*[set(v) for m, v in data.items() if m not in a.az]))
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

    sahip = {m: [s for s in seeds if s in data[m]] for m in data}  # modelin tohumları; --az modellerinde daha az olabilir
    data = {m: v for m, v in data.items() if sahip[m]}
    cek = lambda k: SI if k == S else np.random.default_rng(a.seed + k).integers(0, k, (a.B, S))

    def score(m, karar, tohum=None):
        """Dönüş: ölçüt -> tohum değerleri, ortalama, bootstrap dağılımı."""
        P, Bt = [], []
        tohum = tohum or sahip[m]
        for s in tohum:
            r = [data[m][s][k] for k in alan[karar]]
            P.append(metrics(*[v.sum(0) for v in r]))
            agg = [np.zeros((C, *v.shape[1:])) for v in r]
            for g, v in zip(agg, r):
                np.add.at(g, ci, v)
            Bt.append(metrics(*[np.tensordot(W, g, 1) for g in agg]))
        ps = {k: [float(p[k]) for p in P] for k in MT}
        return ps, {k: float(np.mean(v)) for k, v in ps.items()}, {
            k: np.take_along_axis(np.stack([b[k] for b in Bt], 1), cek(len(tohum)), 1).mean(1) for k in MT}

    point, per_seed, boot = {}, {}, {}
    for m in data:
        per_seed[m], point[m], boot[m] = score(m, a.karar)

    ci95 = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]
    out = {"karar": a.karar, "seeds": seeds, "n_images": len(ref["stems"]), "n_regions": C, "B": a.B, "az": {m: v for m, v in sahip.items() if v and len(v) < S}, "models": {}, "pairs": {},
           "per_disaster": {}}
    fmt = lambda k, v: f"{v:.3f}" if k in KAL else f"{v:.1f}"
    md = [f"Test: {len(ref['stems'])} görüntü, {C} bölge, tohumlar: {', '.join(seeds)}", "",
          "| Model | " + " | ".join(MT.values()) + " |", "|---" * (len(MT) + 1) + "|"]
    for m in [m for m in MODELS if m in data]:
        out["models"][m] = {k: {"mean": point[m][k], "std": float(np.std(per_seed[m][k], ddof=1)) if len(sahip[m]) > 1 and m != "m1_ens" else None,
                                "ci95": ci95(boot[m][k]), "seeds": per_seed[m][k]} for k in MT}
        cell = lambda k: (fmt(k, point[m][k]) + (f" ± {fmt(k, out['models'][m][k]['std'])}" if out["models"][m][k]["std"] is not None else "")
                          + " [" + "; ".join(fmt(k, v) for v in out["models"][m][k]["ci95"]) + "]")
        md.append(f"| {MODELS[m]} | " + " | ".join(cell(k) for k in MT) + " |")
    md += ["", "Eşleştirilmiş farklar (A − B). Aralık 0'ı içeriyorsa fark gösterilememiştir.", "",
           "| A − B | Ölçüt | Fark | %95 GA | Sonuç |", "|---|---|---|---|---|"]
    for x, y in PAIRS:
        if x not in data or y not in data:
            continue
        ortak = [s for s in sahip[x] if s in sahip[y]]
        if not ortak:
            continue
        (px, bx), (py, by) = [(point[m], boot[m]) if ortak == seeds else score(m, a.karar, ortak)[1:] for m in (x, y)]
        for k in ("f1w", "f1m", *(k for k in KAL if k in MT)):
            d, g = px[k] - py[k], ci95(bx[k] - by[k])
            better = (d > 0) == k.startswith("f1")
            res = "fark gösterilemedi" if g[0] <= 0 <= g[1] else ("A daha iyi" if better else "B daha iyi")
            out["pairs"][f"{x}-{y}|{k}"] = {"diff": d, "ci95": g, "result": res}
            f = (lambda v: f"{v:+.3f}") if k in KAL else (lambda v: f"{v:+.1f}")
            md.append(f"| {MODELS[x]} − {MODELS[y]} | {METRICS[k]} | {f(d)} | [{f(g[0])}; {f(g[1])}] | {res} |")
    if a.karar == "duzeltilmis":
        out["duzeltme"] = {}
        md += ["", "Sınıf oranı düzeltmesinin etkisi (düzeltilmiş − ham)", "", "| Model | Ölçüt | Ham | Fark | %95 GA |", "|---|---|---|---|---|"]
        for m in out["models"]:
            _, p0, b0 = score(m, "ham")
            out["duzeltme"][m] = {k: {"ham": p0[k], "diff": point[m][k] - p0[k], "ci95": ci95(boot[m][k] - b0[k])} for k in MT}
            for k in ("f1w", "f1m", *(k for k in KAL if k in MT)):
                v = out["duzeltme"][m][k]
                f = (lambda x: f"{x:+.3f}") if k in KAL else (lambda x: f"{x:+.1f}")
                md.append(f"| {MODELS[m]} | {METRICS[k]} | {fmt(k, v['ham'])} | {f(v['diff'])} | [{f(v['ci95'][0])}; {f(v['ci95'][1])}] |")
    if a.karar == "duzeltilmis" and all("unc" in r for v in data.values() for r in v.values()):
        out["unc"], ub = {}, {}
        for m in out["models"]:
            P, Bt, eg = [], [], []
            for s in sahip[m]:
                U = data[m][s]["unc"].astype(float)
                g = np.zeros((C, *U.shape[1:]))
                np.add.at(g, ci, U)
                P.append(unc_scores(U.sum(0)))
                Bt.append(unc_scores(np.tensordot(W, g, 1)))
                eg.append({k: unc_curve(U.sum(0)[i]) for k, i in (("H", 3), ("MI", 4))})
            ub[m] = {k: np.take_along_axis(np.stack([b[t][:, i] for b in Bt], 1), cek(len(sahip[m])), 1).mean(1) for k, (i, t) in UNCM.items()}
            out["unc"][m] = {k: {"mean": float(np.mean([p[t][i] for p in P])), "std": float(np.std([p[t][i] for p in P], ddof=1)) if len(sahip[m]) > 1 and m != "m1_ens" else None,
                                 "ci95": ci95(ub[m][k])} for k, (i, t) in UNCM.items()}
            out["unc"][m]["egri"] = {k: np.mean([e[k] for e in eg], 0).round(4).tolist() for k in ("H", "MI")}
        out["unc_fark"] = {f"{x}-{y}": {k: {"diff": out["unc"][x][k]["mean"] - out["unc"][y][k]["mean"], "ci95": ci95(ub[x][k] - ub[y][k])}
                                        for k in UNCM} for x, y in PAIRS if x in ub and y in ub}
        md += ["", "Belirsizlik hataları gösteriyor mu? (AUROC %; 50 = bilgisiz. Bina: aynı dereceli bitişik bina alanı)", "",
               "| Model | AUROC, entropi | AUROC, karşılıklı bilgi | Bina: AUROC, entropi | Bina: hata % | En belirsiz %20'de bulunan hata % | kalan hata % | AUROC, kaçırılan bina dâhil |",
               "|---" * 8 + "|"]
        for m, v in out["unc"].items():
            c = lambda k: f"{v[k]['mean']:.1f} [{v[k]['ci95'][0]:.1f}; {v[k]['ci95'][1]:.1f}]"
            md.append(f"| {MODELS[m]} | " + " | ".join(c(k) for k in ("auc_H", "auc_MI", "bina_auc_H", "bina_hata", "bina_bul20_H", "bina_kalan20", "auc_tam")) + " |")
    ds = sorted(set(ref["disaster"]))
    md += ["", "Afet bazında ağırlıklı F1 (tohum ortalaması)", "",
           "| Afet | Görüntü | " + " | ".join(MODELS[m] for m in MODELS if m in data) + " |",
           "|---" * (2 + len(data)) + "|"]
    for d in ds:
        s = ref["disaster"] == d
        v, h = [{m: float(np.mean([metrics(*[data[m][q][k][s].sum(0) for k in alan[t]])["f1w"] for q in sahip[m]]))
                 for m in MODELS if m in data} for t in (a.karar, "ham")]
        out["per_disaster"][d] = {"n": int(s.sum()), **v, "ham": h}
        md.append(f"| {d} | {int(s.sum())} | " + " | ".join(f"{x:.1f}" for x in v.values()) + " |")
    json.dump(out, open(os.path.join(a.dir, f"summary{ek}.json"), "w"), ensure_ascii=False, indent=1)
    open(os.path.join(a.dir, f"summary{ek}.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
