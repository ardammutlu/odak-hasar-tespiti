"""Görülmemiş afetlerde sınama (EBD, 12 olay; prepare_ebd.py ve run_v2.py --unseen): afet bazında ve toplu sonuçlar.

Modeller xBD ile eğitilmiştir; sınıf oranı düzeltmesi ve karar ağırlıkları da xBD'de seçilmiştir, yeni veride hiçbir ayar yapılmaz.
  havuz     bütün görüntülerin pikselleri birlikte (büyük olaylar ağır basar)
  olay_ort  afetlerin eşit ağırlıklı ortalaması; güven aralığı olayları da yeniden çeker, yani "yeni bir afette ne beklenir?"
Aralıklar %95 bootstrap: tohumlar, olaylar (yalnızca olay_ort) ve her olayın görüntüleri geri koymalı çekilir. EBD konum bilgisi
vermediği için komşu görüntüler kümelenemez; tek olay için verilen aralıklar bu yüzden olduğundan dar olabilir.

  python unseen_stats.py --dir sonuc/results_v2_unseen
"""
import argparse
import glob
import json
import os

import numpy as np

from journal_stats import unc_scores
from odak.metrics import xview2_scores

AD = {"m1_ce": "Önerilen", "m1_ens": "Önerilen, 3 ağ", "s1_baseline": "Fast-SCNN (CE)", "b1_fcsiam": "FC-Siam-conc", "b2_tinycd": "TinyCD", "t2_convnext": "ConvNeXt-Tiny"}
PAIRS = [("m1_ce", "s1_baseline"), ("m1_ce", "b1_fcsiam"), ("m1_ce", "b2_tinycd"), ("t2_convnext", "m1_ce"), ("m1_ens", "m1_ce")]
RESMI = ("score", "loc", "damage", "no", "minor", "major", "destroyed")


def uc(cm):
    """cm [...,4,4] -> üç sınıflı ölçütler (journal_stats.metrics ile aynı tanım), yüzde."""
    cm = cm.astype(float)
    tp, sup, prd = np.einsum("...ii->...i", cm)[..., 1:], cm[..., 1:, :].sum(-1), cm[..., :, 1:].sum(-2)
    f1 = 200 * tp / np.maximum(sup + prd, 1)
    return {"f1w": (f1 * sup).sum(-1) / np.maximum(sup.sum(-1), 1), "f1m": f1.mean(-1), "f1_no": f1[..., 0], "f1_dmg": f1[..., 1], "f1_des": f1[..., 2],
            "f1_loc": 200 * cm[..., 1:, 1:].sum((-1, -2)) / np.maximum(sup.sum(-1) + prd.sum(-1), 1),
            "rec_des": 100 * tp[..., 2] / np.maximum(sup[..., 2], 1), "pre_des": 100 * tp[..., 2] / np.maximum(prd[..., 2], 1)}


def resmi(n):
    s = xview2_scores(n)
    return {"score": s["score"], "loc": s["loc"], "damage": s["damage"], **{k: s["f1"][..., i] for i, k in enumerate(RESMI[3:])}}


def kal(b):
    """bins_k [...,3,15,3] -> sınıf bazlı ECE; her sınıfın kutularındaki toplam aynıdır (geçerli bina pikselleri)."""
    n = np.maximum(b[..., 0, :, 0].sum(-1), 1)
    return {"cwece": np.abs(b[..., 2] - b[..., 1]).sum(-1).mean(-1) / n}


def bel(u):
    """unc [...,2,2,NU] (piksel ve bina entropisi; doğru, yanlış) -> belirsizlik, kendi başına yeni bir olayda hataları gösteriyor mu?"""
    p, b = unc_scores(u[..., 0, :, :]), unc_scores(u[..., 1, :, :])
    return {"auc": p["auc"], "bina_auc": b["auc"], "bina_hata": b["hata"], "bina_bul20": b["bul"]}


ALAN = {"cm_adj": uc, "cm": uc, "x2_dec": resmi, "x2": resmi, "x2_adj": resmi, "x2t_dec": resmi, "bins_k_adj": kal, "bins_k": kal, "unc": bel}


def oku(d):
    data, ref = {}, None
    for p in sorted(glob.glob(os.path.join(d, "seed*", "*.npz")) + glob.glob(os.path.join(d, "topluluk", "*.npz"))):
        m, sd = os.path.basename(p)[:-4], os.path.basename(os.path.dirname(p))
        dort, m = m.endswith("_4"), m[:-2] if m.endswith("_4") else m
        z = np.load(p)
        if m not in AD or not z["done"].all():
            print(f"Atlandı: {p}")
            continue
        ref = ref or {k: z[k] for k in ("stems", "disaster")}
        assert np.array_equal(ref["stems"], z["stems"]), f"{p}: görüntüler farklı"
        r = data.setdefault(m, {}).setdefault(sd, {})
        r.update({k: z[k] for k in (("x2_dec", "x2", "x2_adj", "x2t_dec") if dort else ("cm_adj", "cm", "bins_k_adj", "bins_k")) if k in z.files})
        if not dort:
            r["unc"] = z["unc"][:, [0, 3]].astype(np.int32)  # piksel ve bina entropisi
    for v in data.values():  # yalnızca bütün tohumlarda bulunan alanlar
        ortak = set.intersection(*map(set, v.values()))
        for q in v.values():
            for k in set(q) - ortak:
                del q[k]
    n = max((len(v) for m, v in data.items() if m != "m1_ens"), default=0)
    eksik = [m for m, v in data.items() if m != "m1_ens" and len(v) < n]
    if eksik:
        print("Atlandı (bütün tohumları bitmemiş): " + ", ".join(eksik))
    return {m: data[m] for m in AD if m in data and m not in eksik}, ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/unseen")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    data, ref = oku(a.dir)
    if not data:
        raise SystemExit("Tamamlanmış sonuç yok: " + a.dir)
    olay = sorted(set(ref["disaster"]))
    idx, E = [np.flatnonzero(ref["disaster"] == o) for o in olay], len(olay)
    rng = np.random.default_rng(a.seed)
    S = max(len(v) for v in data.values())
    SI, EI = rng.integers(0, S, (a.B, S)), rng.integers(0, E, (a.B, E))
    # Görüntü ağırlıkları olay olay; bütün modellerde aynı çekiliş -> farklar eşleştirilmiş. Bootstrap toplamları yerine
    # doğrudan ölçütler saklanır (belirsizlik histogramları belleğe sığmaz); havuz için toplam ayrıca biriktirilir.
    PT = {m: {} for m in data}  # model -> alan -> ölçüt -> [olay değerleri (S,E), bootstrap (S,B,E)]
    HV = {m: {} for m in data}  # model -> alan -> [toplam (S,...), bootstrap toplamı (S,B,...)]
    for j, i in enumerate(idx):
        W = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), size=a.B).astype(np.float32)
        for m, v in data.items():
            for s, r in enumerate(v.values()):
                for k, x in r.items():
                    y = x[i].reshape(len(i), -1).astype(np.float32)
                    g, b = y.sum(0, dtype=np.float64).reshape(x.shape[1:]), (W @ y).reshape(a.B, *x.shape[1:])
                    h = HV[m].setdefault(k, [np.zeros((len(v), *x.shape[1:])), np.zeros((len(v), a.B, *x.shape[1:]), np.float32)])
                    h[0][s] += g
                    h[1][s] += b
                    fg, fb = ALAN[k](g), ALAN[k](b)
                    for q in fg:
                        t = PT[m].setdefault(k, {}).setdefault(q, [np.zeros((len(v), E)), np.zeros((len(v), a.B, E), np.float32)])
                        t[0][s, j], t[1][s, :, j] = fg[q], fb[q]
        del W
    ci = lambda x: [float(q) for q in np.percentile(x, [2.5, 97.5])]
    ort = lambda q: q[SI % len(q), np.arange(a.B)[:, None]].mean(1)  # [S,B] -> tohum çekilişi üzerinden ortalama

    def ozet(m, k):
        """alan k için: ölçüt -> (tohum değerleri, bootstrap) hem havuz hem olay ortalaması hem tek tek olaylar."""
        Ph, Bh = (ALAN[k](x) for x in HV[m][k])  # [S], [S,B]
        out = {}
        for q, (P, Bo) in PT[m][k].items():
            cek = np.take_along_axis(Bo[SI % len(P), np.arange(a.B)[:, None]].mean(1), EI, 1)  # [B,E]: yeniden çekilmiş olaylar
            out[q] = {"havuz": (Ph[q], ort(Bh[q])), "olay_ort": (P.mean(1), cek.mean(1)),
                      **{o: (P[:, j], ort(Bo[:, :, j])) for j, o in enumerate(olay)}}
        return out

    yap = lambda v, m: {"mean": float(np.mean(v[0])), "std": float(np.std(v[0], ddof=1)) if len(v[0]) > 1 else None, "ci95": ci(v[1])}
    O = {m: {k: ozet(m, k) for k in ALAN if k in PT[m]} for m in data}
    out = {"n_images": len(ref["stems"]), "n_events": E, "B": a.B, "olaylar": {o: len(i) for o, i in zip(olay, idx)},
           "models": {m: {k: {q: {y: yap(v, m) for y, v in t.items()} for q, t in O[m][k].items()} for k in O[m]} for m in O}, "pairs": {}}
    out["binali"] = {o: int((data[next(iter(data))][next(iter(data[next(iter(data))]))]["cm"][i][:, 1:].sum((1, 2)) > 0).sum()) for o, i in zip(olay, idx)}
    h = lambda v: f"{v['mean']:.1f}" + (f" ± {v['std']:.1f}" if v["std"] is not None else "") + f" [{v['ci95'][0]:.1f}; {v['ci95'][1]:.1f}]"
    md = [f"Görülmemiş afetler (EBD): {out['n_images']} görüntü çifti, {E} olay", "", "Üç sınıf, sınıf oranı düzeltilmiş", "",
          "| Model | Bina F1 | Ağırlıklı F1 | Makro F1 | Yıkık F1 | Ağırlıklı F1, olay ortalaması | Bina F1, olay ortalaması |", "|---" * 7 + "|"]
    for m in O:
        t = out["models"][m]["cm_adj"]
        md.append(f"| {AD[m]} | " + " | ".join(h(t[q]["havuz"]) for q in ("f1_loc", "f1w", "f1m", "f1_des")) + f" | {h(t['f1w']['olay_ort'])} | {h(t['f1_loc']['olay_ort'])} |")
    md += ["", "Eşleştirilmiş farklar", "", "| A − B | Ölçüt | Havuz | Olay ortalaması |", "|---|---|---|---|"]
    for x, y in PAIRS:
        if x not in O or y not in O:
            continue
        for q in ("f1w", "f1m", "f1_loc", "f1_des"):
            r = {}
            for t in ("havuz", "olay_ort"):
                u, v = O[x]["cm_adj"][q][t], O[y]["cm_adj"][q][t]
                r[t] = {"diff": float(np.mean(u[0]) - np.mean(v[0])), "ci95": ci(u[1] - v[1])}
            out["pairs"][f"{x}-{y}|{q}"] = r
            md.append(f"| {AD[x]} − {AD[y]} | {q} | " + " | ".join(f"{r[t]['diff']:+.1f} [{r[t]['ci95'][0]:+.1f}; {r[t]['ci95'][1]:+.1f}]" for t in r) + " |")
    md += ["", "Sınıf oranı düzeltmesinin etkisi (düzeltilmiş − düzeltilmemiş)", "", "| Model | Ölçüt | Havuz | Olay ortalaması |", "|---|---|---|---|"]
    for x in O:
        for k, h0, q, z, n in (("cm_adj", "cm", "f1w", 1, 1), ("cm_adj", "cm", "f1m", 1, 1), ("cm_adj", "cm", "f1_des", 1, 1), ("bins_k_adj", "bins_k", "cwece", 100, 1)):
            r = {}
            for t in ("havuz", "olay_ort"):
                u, v = O[x][k][q][t], O[x][h0][q][t]
                r[t] = {"diff": z * float(np.mean(u[0]) - np.mean(v[0])), "ci95": ci(z * (u[1] - v[1])), "ham": z * float(np.mean(v[0]))}
            r["artan"] = sum(float(np.mean(O[x][k][q][o][0]) - np.mean(O[x][h0][q][o][0])) > 0 for o in olay)
            out["pairs"][f"{x}-ham|{q}"] = r
            md.append(f"| {AD[x]} | {q} | " + " | ".join(f"{r[t]['ham']:.1f} → {r[t]['ham'] + r[t]['diff']:.1f} ({r[t]['diff']:+.1f} [{r[t]['ci95'][0]:+.1f}; {r[t]['ci95'][1]:+.1f}])" for t in ("havuz", "olay_ort")) + f" · artan {r['artan']}/{E} |")
    md += ["", "Kalibrasyon ve belirsizlik: sınıf bazlı ECE (düzeltilmiş | ham), entropinin hataları göstermesi (AUROC %)", "",
           "| Model | Sınıf bazlı ECE | Ham | AUROC, piksel | AUROC, bina | Bina: hata % | En belirsiz %20'de bulunan hata % | AUROC bina, olay ortalaması |", "|---" * 8 + "|"]
    for m in O:
        t, e = out["models"][m], lambda v: f"{v['mean']:.3f} [{v['ci95'][0]:.3f}; {v['ci95'][1]:.3f}]"
        md.append(f"| {AD[m]} | {e(t['bins_k_adj']['cwece']['havuz'])} | {e(t['bins_k']['cwece']['havuz'])} | " + " | ".join(
            h(t["unc"][q]["havuz"]) for q in ("auc", "bina_auc", "bina_hata", "bina_bul20")) + f" | {h(t['unc']['bina_auc']['olay_ort'])} |")
    md += ["", "Afet bazında (düzeltilmiş): bina F1 · ağırlıklı F1 · yıkık F1", "", "| Afet | Çift (binalı) | " + " | ".join(AD[m] for m in O) + " |", "|---" * (2 + len(O)) + "|"]
    for o in olay:
        md.append(f"| {o} | {out['olaylar'][o]} ({out['binali'][o]}) | " + " | ".join(
            " · ".join(f"{out['models'][m]['cm_adj'][q][o]['mean']:.1f}" for q in ("f1_loc", "f1w", "f1_des")) for m in O) + " |")
    md += ["", "Resmî xView2 ölçütü, afet bazında (karar ağırlıkları xBD doğrulama bölümünden): puan · bina · hasar | hasarsız · az · ağır · yıkık", "",
           "| Afet | " + " | ".join(AD[m] for m in O if "x2" in O[m]) + " |", "|---" * (1 + sum("x2" in O[m] for m in O)) + "|"]
    for o in ["havuz", *olay]:
        satir = []
        for m in O:
            if "x2" in O[m]:
                t = out["models"][m]["x2_dec" if "x2_dec" in O[m] else "x2"]
                satir.append(" · ".join(f"{t[q][o]['mean']:.1f}" for q in RESMI[:3]) + " / " + " · ".join(f"{t[q][o]['mean']:.1f}" for q in RESMI[3:]))
                if "x2t_dec" in O[m]:  # ikinci sayım: kaçırılan binalar hasar F1'ini düşürmez (MambaBDA'nın açık kodundaki gibi)
                    t = out["models"][m]["x2t_dec"]
                    satir[-1] += " (ikinci sayım: " + " · ".join(f"{t[q][o]['mean']:.1f}" for q in RESMI) + ")"
        md.append(f"| {o} | " + " | ".join(satir) + " |")
    json.dump(out, open(os.path.join(a.dir, "unseen.json"), "w"), ensure_ascii=False, indent=1)
    open(os.path.join(a.dir, "unseen.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
