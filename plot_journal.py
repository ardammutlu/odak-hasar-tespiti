"""Dergi şekilleri (iki dil), journal_stats.py çıktısından:
  s1_veri          bina piksellerinin sınıf payları (bölümler ve test bölümündeki afetler)
  s3_sonuc         modellerin ağırlıklı F1, makro F1 ve ECE değerleri, %95 GA ve tohumlar
  s4_karmasiklik   satır yüzdeli karmaşıklık matrisi (--best modeli, tohum ortalaması)
  s9_mc_gecis      MC geçiş sayısının etkisi (passes.json varsa)
  s12_belirsizlik  en belirsiz binalar denetlenince bulunan hata payı; selfcheck.json varsa (event_selfcheck.py) afet bazında
                   güven–doğruluk ve tahmin edilen–gerçek hasar payı
  s13_saha         sahadan gelen 25 bina bilgisinin haritaya etkisi, afet bazında (field_reports.json varsa)
  s8_guvenilirlik  güvenilirlik diyagramları: sınıf oranı düzeltmesinden önce ve sonra, sınıf bazında (düzeltilmiş sonuç
                   yoksa model başına tek panel, tahmin edilen sınıfın güveni)

  python plot_journal.py --dir results_v2 --out ../odak_dergi/figures --lang tr
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

INK, INK2, GRID, BLUE, LIGHT, ORANGE = "#191919", "#666666", "#e7e7e7", "#257de0", "#9dc8f7", "#f47230"
ORDER = ["teacher", "f2_teacher", "s1_baseline", "s2_kd_ce", "s4_coral", "s3_kd_coral", "f1_fast", "b1_fcsiam", "b2_tinycd", "m0_scratch", "m1_ce", "m2_kd", "m4_coral", "m3_kd_coral", "t2_convnext"]
T = {"tr": dict(teacher="BayeSiamMTL (T = 100)", f2_teacher="BayeSiamMTL, ortak ayar", f1_fast="Fast-SCNN, ortak ayar",
                s1_baseline="Fast-SCNN (CE)", s2_kd_ce="Fast-SCNN + KD", s4_coral="Fast-SCNN + CORAL",
                s3_kd_coral="Fast-SCNN + KD + CORAL", b1_fcsiam="FC-Siam-conc", b2_tinycd="TinyCD", m0_scratch="Önerilen, ön eğitimsiz", m1_ce="Önerilen (CE)", m2_kd="Önerilen + KD",
                m4_coral="Önerilen + CORAL", m3_kd_coral="Önerilen + KD + CORAL", t2_convnext="ConvNeXt-Tiny",
                f1w="Ağırlıklı F1 (%)", f1m="Makro F1 (%)", ece="ECE (düşük iyi)", cwece="Sınıf bazlı ECE (düşük iyi)",
                cls=["Arka plan", "Hasarsız", "Hasarlı", "Yıkık"], pred="Tahmin", true="Gerçek", conf="Ortalama güven", acc="Doğruluk",
                prob="Tahmin edilen olasılık", freq="Gerçekleşme sıklığı", once="Düzeltmeden önce", sonra="Düzeltmeden sonra"),
     "en": dict(teacher="BayeSiamMTL (T = 100)", f2_teacher="BayeSiamMTL, common recipe", f1_fast="Fast-SCNN, common recipe",
                s1_baseline="Fast-SCNN (CE)", s2_kd_ce="Fast-SCNN + KD", s4_coral="Fast-SCNN + CORAL",
                s3_kd_coral="Fast-SCNN + KD + CORAL", b1_fcsiam="FC-Siam-conc", b2_tinycd="TinyCD", m0_scratch="Proposed, from scratch", m1_ce="Proposed (CE)", m2_kd="Proposed + KD",
                m4_coral="Proposed + CORAL", m3_kd_coral="Proposed + KD + CORAL", t2_convnext="ConvNeXt-Tiny",
                f1w="Weighted F1 (%)", f1m="Macro F1 (%)", ece="ECE (lower is better)", cwece="Class-wise ECE (lower is better)",
                cls=["Background", "Intact", "Damaged", "Destroyed"], pred="Predicted", true="True", conf="Mean confidence", acc="Accuracy",
                prob="Predicted probability", freq="Observed frequency", once="Before the correction", sonra="After the correction")}


# prepare_xbd.py --val-mode region --seed 11 çıktısındaki index.csv'den bina piksellerinin sınıf payları (%): hasarsız, hasarlı, yıkık
SHARE = {"train": (72.964, 21.771, 5.265), "val": (81.261, 11.382, 7.356)}
DIS = {"guatemala-volcano": ("Guatemala, yanardağ", "Guatemala volcano"), "hurricane-florence": ("Florence kasırgası", "Hurricane Florence"),
       "hurricane-harvey": ("Harvey kasırgası", "Hurricane Harvey"), "hurricane-matthew": ("Matthew kasırgası", "Hurricane Matthew"),
       "hurricane-michael": ("Michael kasırgası", "Hurricane Michael"), "mexico-earthquake": ("Meksika depremi", "Mexico earthquake"),
       "midwest-flooding": ("Midwest seli", "Midwest flooding"), "palu-tsunami": ("Palu depremi/tsunami", "Palu earthquake/tsunami"),
       "santa-rosa-wildfire": ("Santa Rosa yangını", "Santa Rosa wildfire"), "socal-fire": ("Güney Kaliforniya yangını", "Southern California wildfire")}


def data_figure(z, tr, comma, save):
    """Sınıf dengesizliği: (a) bölümler, (b) test bölümündeki afetler. Sıralı sınıflar tek rengin açıktan koyuya tonlarıdır."""
    c, dis = z["cm"], z["disaster"]
    pay = lambda q: 100 * q.sum((0, 2))[1:] / q.sum((0, 2))[1:].sum()
    n = {"train": 2525, "val": 274, "test": len(c)}
    ad = {"train": ("Eğitim", "Training"), "val": ("Doğrulama", "Validation"), "test": ("Test", "Test")}
    top = [(f"{ad[k][0 if tr else 1]} (n = {n[k]:,})".replace(",", "." if tr else ","), SHARE[k] if k in SHARE else pay(c)) for k in n]
    alt = sorted(((DIS[d][0 if tr else 1] + f" (n = {(dis == d).sum()})", pay(c[dis == d])) for d in np.unique(dis)), key=lambda r: r[1][0])
    fig, ax = plt.subplots(2, 1, figsize=(5.4, 3.5), sharex=True, gridspec_kw={"hspace": 0.2, "height_ratios": [3, 10]})
    col = ["#cfe1f7", "#6aa5ea", "#0d3b78"]
    for x, rows, t in zip(ax, (top, alt), "ab"):
        for i, (_, p) in enumerate(rows):
            left = 0
            for j, v in enumerate(p):
                x.barh(len(rows) - 1 - i, v, left=left, height=0.66, color=col[j], edgecolor="white", linewidth=1.2, zorder=3)
                if v >= 4.5:
                    x.text(left + v / 2, len(rows) - 1 - i, comma(f"{v:.1f}"), ha="center", va="center",
                           fontsize=6.5, color="white" if j == 2 else INK, zorder=4)
                left += v
        x.set_yticks(range(len(rows)), [r[0] for r in rows][::-1]); x.set_xlim(0, 100); x.tick_params(length=0)
        x.set_xticks([0, 25, 50, 75, 100]); x.set_ylim(-0.5, len(rows) - 0.5)
        x.spines["left"].set_visible(False); x.spines["bottom"].set_visible(False)
        x.text(-0.52, len(rows) - 1, f"({t})", transform=x.get_yaxis_transform(), fontsize=8, fontweight="bold", va="center")
    ax[1].set_xlabel("Bina piksellerinin payı (%)" if tr else "Share of building pixels (%)")
    h = [plt.Rectangle((0, 0), 1, 1, color=k) for k in col]
    ax[0].legend(h, ["Hasarsız", "Hasarlı", "Yıkık"] if tr else ["Intact", "Damaged", "Destroyed"], loc="lower left", bbox_to_anchor=(-0.01, 1.0),
                 ncols=3, frameon=False, fontsize=7.5, handlelength=1, handleheight=1, columnspacing=1.2, borderaxespad=0.2)
    save(fig, "s1_veri")


def reliability(Z, M, L, comma, save):
    """Satır: model, sütun: hasar sınıfı. Köşegen tam kalibrasyondur; altında kalan nokta o sınıfın abartıldığını gösterir.
    Nokta alanı, o olasılık aralığına düşen piksel sayısıyla orantılıdır."""
    M = list(dict.fromkeys(M))
    fig, ax = plt.subplots(len(M), 3, figsize=(5.4, 1.75 * len(M) + 0.35), sharex=True, sharey=True, squeeze=False,
                           gridspec_kw={"wspace": 0.2, "hspace": 0.2})
    for i, (r, m) in enumerate(zip(ax, M)):
        for k, x in enumerate(r):
            x.plot([0, 1], [0, 1], color="#b5b5b5", lw=0.8, ls=(0, (3, 2)), zorder=1)
            for ek, renk, ad in (("", ORANGE, L["once"]), ("_adj", BLUE, L["sonra"])):
                b = sum(z["bins_k" + ek].sum(0)[k] for z in Z[m])
                ok = b[:, 0] > 0.0005 * b[:, 0].sum()
                p, q = b[ok, 1] / b[ok, 0], b[ok, 2] / b[ok, 0]
                x.plot(p, q, color=renk, lw=1.3, zorder=3, label=ad)
                x.scatter(p, q, s=4 + 90 * b[ok, 0] / b[:, 0].sum(), color=renk, edgecolors="white", linewidths=0.5, zorder=4, clip_on=False)
            x.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), aspect="equal", xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
            x.tick_params(length=0); x.grid(color=GRID, lw=0.5); x.set_axisbelow(True)
            for f in (x.xaxis, x.yaxis):
                f.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: comma(f"{v:.1f}")))
            if i == 0:
                x.set_title(L["cls"][k + 1], fontsize=8, color=INK, pad=4)
        r[2].text(1.07, 0.5, L[m], transform=r[2].transAxes, rotation=270, va="center", ha="left", fontsize=8, color=INK)
    fig.supxlabel(L["prob"], fontsize=8, color=INK2, y=0.02); fig.supylabel(L["freq"], fontsize=8, color=INK2, x=0.03)
    ax[0][0].legend(*ax[0][0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(-0.02, 1.16), ncols=2, frameon=False,
                    fontsize=7.5, handlelength=1.4, columnspacing=1.4, borderaxespad=0)
    save(fig, "s8_guvenilirlik")


def selfcheck_panels(ax, C, tr):
    """Her nokta bir afet: (b) ortalama güven -> gerçek doğruluk, (c) tahmin edilen -> gerçek hasarlı ve yıkık alan payı. Tohum ortalaması."""
    S = [("test", "teacher", "ham", "x", ORANGE, ORANGE, "BayeSiamMTL, xBD test"),
         ("gorulmemis", "m1_ce", "duzeltmeli", "D", "none", BLUE, "Önerilen, görülmemiş 12 afet" if tr else "Proposed, 12 unseen disasters"),
         ("test", "m1_ce", "duzeltmeli", "o", BLUE, "white", "Önerilen, xBD test" if tr else "Proposed, xBD test")]
    pay = lambda v: sum(v[1:])
    F = [lambda e: (e["guven"], e["dogruluk"]), lambda e: (pay(e["tahmin_pay"]), pay(e["gercek_pay"]))]
    A = [("Ortalama güven (%)", "Mean confidence (%)", "Gerçek doğruluk (%)", "Measured accuracy (%)", (0, 100), 25),
         ("Tahmin edilen hasarlı ve yıkık pay (%)", "Estimated damaged and destroyed (%)", "Gerçek pay (%)", "True share (%)", (0, 100), 25)]
    for x, f, (x1, x2, y1, y2, lim, step) in zip(ax, F, A):
        x.plot(lim, lim, color=INK2, lw=1, ls=(0, (1, 2)), zorder=1)
        for ad, m, k, isaret, ic, kenar, etiket in S:
            if m in C.get(ad, {}):
                v = np.array([f(e) for e in C[ad][m][k]["afetler"].values()])
                assert v.min() >= lim[0] and v.max() <= lim[1], "eksenin dışında kalan afet var"
                x.scatter(v[:, 0], v[:, 1], s=26 if isaret != "D" else 22, marker=isaret, facecolors=ic, edgecolors=kenar, linewidths=1.1 if isaret != "o" else 0.7,
                          label=etiket, zorder=4 if isaret == "o" else 3, clip_on=False)
        x.set_xlim(*lim); x.set_ylim(*lim); x.set_xticks(range(lim[0], 101, step)); x.set_yticks(range(lim[0], 101, step))
        x.set_xlabel(x1 if tr else x2); x.set_ylabel(y1 if tr else y2, labelpad=2)
        x.grid(color=GRID, lw=0.6); x.set_axisbelow(True); x.tick_params(length=0)
    h, l = ax[0].get_legend_handles_labels()
    ax[0].legend(h[::-1], l[::-1], loc="lower left", bbox_to_anchor=(-0.12, 1.13), ncols=3, frameon=False, fontsize=7, handletextpad=0.2, columnspacing=1.0, borderaxespad=0)


def uncertainty_figure(U, L, comma, save, tr, C=None):
    """En belirsiz binalardan başlayarak denetim: denetlenen pay (x) -> bulunan hata payı (y). Tohum ortalaması."""
    if C:
        fig, ax = plt.subplots(1, 3, figsize=(6.85, 2.2), gridspec_kw={"wspace": 0.38})
        x = ax[0]
        selfcheck_panels(ax[1:], C, tr)
        for q, h in zip(ax, "abc"):
            q.text(-0.2, 1.04, f"({h})", transform=q.transAxes, fontsize=8.5, fontweight="bold")
    else:
        fig, x = plt.subplots(figsize=(3.3, 2.7))
    g = np.linspace(0, 100, len(next(iter(U.values()))["egri"]["H"]))
    x.plot([0, 100], [0, 100], color=INK2, lw=1, ls=(0, (1, 2)), label="Rastgele denetim" if tr else "Random check")
    for m, renk, ls in (("m1_ce", BLUE, "-"), ("s1_baseline", "#7a4fbf", (0, (5, 1.5))), ("teacher", ORANGE, (0, (3, 1, 1, 1)))):
        if m in U:
            x.plot(g, 100 * np.array(U[m]["egri"]["H"]), color=renk, lw=1.8, ls=ls, label=L[m], zorder=3)
    ana = "m1_ce" if "m1_ce" in U else "s1_baseline"
    v = U[ana]["bina_bul20_H"]["mean"]
    x.plot([20, 20, 0], [0, v, v], color=INK, lw=0.7, zorder=2)
    x.annotate(comma(f"%{v:.0f}" if tr else f"{v:.0f}%"), (0, v), xytext=(4, 3), textcoords="offset points", fontsize=7.5)
    x.set_xlim(0, 100); x.set_ylim(0, 100); x.set_xticks([0, 20, 40, 60, 80, 100]); x.set_yticks([0, 25, 50, 75, 100])
    x.set_xlabel(("Denetlenen bina (%), en belirsizden" if C else "Denetlenen bina payı (%), en belirsizden başlayarak") if tr else
                 "Buildings checked (%)" if C else "Buildings checked (%), most uncertain first")
    x.set_ylabel("Bulunan hatalı derece (%)" if tr else "Wrong grades found (%)", labelpad=2)
    x.grid(color=GRID, lw=0.6); x.set_axisbelow(True); x.tick_params(length=0)
    x.legend(loc="lower right", frameon=False, fontsize=6 if C else 7, handlelength=2.2, borderaxespad=0.2, labelspacing=0.3)
    save(fig, "s12_belirsizlik")


def passes_figure(G, L, comma, save, tr):
    """MC geçiş sayısının etkisi (evaluate_passes.py, doğrulama bölümü): tohum ortalaması."""
    Ts = G["Ts"]
    son = all("auc_MI" in v for r in G["runs"] for v in r.values())  # karşılıklı bilgi hataları gösteriyor mu (T=1'de tanımsız)
    fig, ax = plt.subplots(1, 2 + son, figsize=(7.4 if son else 5.6, 2.1), gridspec_kw={"wspace": 0.36})
    yz = ("f1w", "auc_MI")  # yüzde olan ölçütler
    L = {**L, "auc_MI": "Hata bulma AUROC'u (%)" if tr else "AUROC for errors (%)"}
    adlar = (("sabit", ORANGE, "Aynı görünüm" if tr else "Same view"), ("gorunum", BLUE, "Her geçişte başka görünüm" if tr else "Different view in every pass"))
    for x, k, t in zip(ax, ("f1w", "cwece", "auc_MI"), "abc"):
        for on, renk, ad in adlar:
            v = [np.nan if k == "auc_MI" and T == 1 else np.mean([r[f"{on}_{T}"][k] for r in G["runs"]]) for T in Ts]
            x.plot(range(len(Ts)), v, color=renk, lw=1.8, marker="o", ms=5, mec="white", mew=0.8, label=ad, zorder=3)
            for i in (0, len(Ts) - 1) if on == "gorunum" and k != "auc_MI" else (len(Ts) - 1,):  # T=1'de iki eğri aynı noktadan başlar
                x.annotate(comma(f"{v[i]:.1f}" if k in yz else f"{v[i]:.3f}"), (i, v[i]), xytext=(0, -11 if i == 0 or (on == "sabit" and k == "auc_MI") else 6),
                           textcoords="offset points", ha="center", fontsize=7)
        x.set_xticks(range(len(Ts)), Ts); x.set_xlabel("$T$"); x.set_ylabel(L[k]); x.margins(x=0.08, y=0.25)
        x.grid(axis="y", color=GRID, lw=0.6); x.set_axisbelow(True); x.tick_params(length=0)
        x.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 5, 10]))
        x.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _, k=k: comma(f"{v:.{dict(f1w=1, cwece=3, auc_MI=0)[k]}f}")))
        if k == "auc_MI":
            x.axhline(50, color=INK2, lw=0.9, ls=(0, (1, 2)), zorder=1)  # bilgisiz
            x.set_ylim(min(45, x.get_ylim()[0]), x.get_ylim()[1])
        x.text(0, 1.04, f"({t})", transform=x.transAxes, fontsize=8, fontweight="bold")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.96), ncols=2, frameon=False, fontsize=7.5,
               handlelength=1.6)
    save(fig, "s9_mc_gecis")


def field_figure(D, comma, save, tr):
    """Soldaki panel: her afette yalnız harita (boş), 25 bina bilgisinden sonra (dolu) ve ağın kendi doğruluk tahmini (çizgi).
    Sağdaki: bilgi sayısı arttıkça güven ile doğruluk arasındaki fark. Tohum ve çekiliş ortalaması (field_reports.py)."""
    from make_paper import EBD
    al = lambda k: D[k]["sonuc"]["25"]["afetler"]
    R = [(EBD[u][0 if tr else 1], v) for u, v in al("gorulmemis").items()]
    K = [(u + (", deprem" if tr else ", earthquake"), v) for u, v in al("deprem").items()]
    sira = lambda q: sorted(q, key=lambda z: z[1]["dogruluk"][0])
    rows = sira(K) + [None] + sira(R)
    fig, (x, z) = plt.subplots(1, 2, figsize=(6.85, 3.35), gridspec_kw={"wspace": 0.24, "width_ratios": [1.75, 1]})
    ad = ("Yalnız harita", "25 bina bilgisinden sonra", "Ağın kendi tahmini") if tr else ("Map alone", "After 25 reports", "Network's own estimate")
    for i, r in enumerate(rows):
        if r is None:
            x.axhline(i, color="#c2c2c2", lw=0.6)
            continue
        a, b, g = *r[1]["dogruluk"][:2], r[1]["guven"][0]
        h = [None] * 3 if i else ad
        x.plot([a, b], [i, i], color=LIGHT, lw=3, solid_capstyle="round", zorder=2)
        x.scatter(g, i, marker="|", s=70, color=INK, lw=1.4, zorder=3, label=h[2])
        x.scatter(a, i, s=30, facecolors="white", edgecolors=BLUE, lw=1.3, zorder=4, label=h[0])
        x.scatter(b, i, s=30, color=BLUE, edgecolors="white", lw=0.7, zorder=5, label=h[1])
    x.set_yticks([i for i, r in enumerate(rows) if r], [r[0] for r in rows if r])
    x.set_xlim(0, 101); x.set_ylim(-0.7, len(rows) - 0.3)
    x.set_xlabel("Doğru derecelendirilen bina (%)" if tr else "Buildings graded correctly (%)")
    x.grid(axis="x", color=GRID, lw=0.6)
    lab, hnd = x.get_legend_handles_labels()[::-1]
    order = [lab.index(q) for q in ad]
    x.legend([hnd[j] for j in order], ad, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncols=3, frameon=False, fontsize=7, handletextpad=0.2, columnspacing=1.0)
    N = [0, *D["N"]]
    S = [("gorulmemis", BLUE, "D", "12 yeni afet" if tr else "12 unseen disasters"), ("deprem", ORANGE, "s", "İki kent, 2023" if tr else "Two towns, 2023"),
         ("test", INK2, "o", "xBD test" if tr else "xBD test")]
    for k, renk, m, isim in S:
        q = D[k]["sonuc"]
        v = [q["25"]["sapma"]["once"], *[q[str(n)]["sapma"]["sonra"] for n in D["N"]]]
        z.plot(range(len(N)), v, color=renk, lw=1.8, marker=m, ms=5, mec="white", mew=0.8, label=isim)
        for i in (0, 2) if k != "test" else (0,):
            sag = i == 0 and k == "deprem"
            z.annotate(comma(f"{v[i]:.1f}"), (i, v[i]), xytext=(7, 0) if sag else (0, -11 if k == "gorulmemis" and i else 6), textcoords="offset points",
                       ha="left" if sag else "center", va="center" if sag else "baseline", fontsize=7)
    z.set_xticks(range(len(N)), N); z.set_ylim(0, None); z.margins(x=0.08)
    z.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    z.set_xlabel("Bildirilen bina sayısı" if tr else "Number of reported buildings")
    z.set_ylabel("|Güven − doğruluk| (puan)" if tr else "|Confidence − accuracy| (points)")
    z.grid(axis="y", color=GRID, lw=0.6); z.legend(frameon=False, fontsize=7, loc="upper right", handlelength=1.5)
    for q, t in ((x, "a"), (z, "b")):
        q.set_axisbelow(True); q.tick_params(length=0)
        q.text(0 if q is z else -0.46, 1.03, f"({t})", transform=q.transAxes, fontsize=8, fontweight="bold")
    save(fig, "s13_saha")


def style():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8,
                         "axes.edgecolor": "#c2c2c2", "axes.linewidth": 0.6, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results_v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lang", choices=["tr", "en"], default="tr")
    ap.add_argument("--best", default=None, help="Karmaşıklık matrisi verilen model (varsayılan: m1_ce, yoksa s1_baseline)")
    a = ap.parse_args()
    L, S = T[a.lang], json.load(open(os.path.join(a.dir, "summary.json")))
    M = [m for m in ORDER if m in S["models"]]
    a.best = a.best or ("m1_ce" if "m1_ce" in M else "s1_baseline")
    adj = S.get("karar") == "duzeltilmis"
    kal = "cwece" if all("cwece" in v for v in S["models"].values()) else "ece"
    os.makedirs(a.out, exist_ok=True)
    style()
    comma = (lambda s: s.replace(".", ",")) if a.lang == "tr" else (lambda s: s)
    save = lambda fig, n: (fig.savefig(os.path.join(a.out, n + ".pdf"), bbox_inches="tight", pad_inches=0.03),
                           fig.savefig(os.path.join(a.out, n + ".png"), dpi=200, bbox_inches="tight", pad_inches=0.03), plt.close(fig))

    p = os.path.join(a.dir, "passes.json")
    if os.path.exists(p):
        passes_figure(json.load(open(p)), L, comma, save, a.lang == "tr")
    p = os.path.join(a.dir, "field_reports.json")
    if os.path.exists(p):
        field_figure(json.load(open(p)), comma, save, a.lang == "tr")
    if S.get("unc"):
        p = os.path.join(a.dir, "selfcheck.json")
        uncertainty_figure(S["unc"], L, comma, save, a.lang == "tr", json.load(open(p)) if os.path.exists(p) else None)
    data_figure(np.load(sorted(glob.glob(os.path.join(a.dir, "seed*", a.best + ".npz")))[0]), a.lang == "tr", comma, save)
    fig, ax = plt.subplots(1, 3, figsize=(6.85, 0.42 * len(M) + 0.75), sharey=True, gridspec_kw={"wspace": 0.12})
    for j, (x, k) in enumerate(zip(ax, ("f1w", "f1m", kal))):
        for i, m in enumerate(M):
            v, h = S["models"][m][k], len(M) - 1 - i
            x.plot(v["ci95"], [h, h], color=LIGHT, lw=3.2, solid_capstyle="round", zorder=2)
            if len(v["seeds"]) > 1:
                x.scatter(v["seeds"], [h] * len(v["seeds"]), s=9, color="white", edgecolors=INK2, linewidths=0.6, zorder=4)
            x.scatter([v["mean"]], [h], s=30, color=BLUE, edgecolors="white", linewidths=0.8, zorder=5)
            x.text(v["mean"], h + 0.23, comma(f"{v['mean']:.3f}" if k == kal else f"{v['mean']:.1f}"), ha="center", va="bottom", fontsize=7)
        x.set_xlabel(L[k]); x.grid(axis="x", color=GRID, lw=0.6); x.set_axisbelow(True); x.tick_params(length=0)
        x.set_ylim(-0.5, len(M) - 0.25); x.spines["left"].set_visible(False)
        x.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _, k=k: comma(f"{v:.2f}" if k == kal else f"{v:.0f}")))
        x.text(0, 1.02, "(%s)" % "abc"[j], transform=x.transAxes, fontsize=8, fontweight="bold")
    ax[0].set_yticks(range(len(M)), [L[m] for m in M][::-1])
    ax[2].set_xlim(left=0)
    ax[2].xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05 if ax[2].get_xlim()[1] < 0.25 else 0.1))
    save(fig, "s3_sonuc")

    Z = {m: [np.load(p) for p in sorted(glob.glob(os.path.join(a.dir, "seed*", m + ".npz")))] for m in M}
    c = np.mean([(lambda q: 100 * q / q.sum(1, keepdims=True))(z["cm_adj" if adj else "cm"].sum(0)) for z in Z[a.best]], 0)
    fig, x = plt.subplots(figsize=(3.3, 2.9))
    x.imshow(c, cmap=LinearSegmentedColormap.from_list("b", ["#ffffff", "#9dc8f7", "#257de0", "#0d3b78"]), vmin=0, vmax=100)
    for i in range(4):
        for j in range(4):
            x.text(j, i, comma(f"{c[i, j]:.1f}"), ha="center", va="center", fontsize=8, color="white" if c[i, j] > 45 else INK)
    x.set_xticks(range(4), L["cls"]); x.set_yticks(range(4), L["cls"]); x.tick_params(length=0)
    x.set_xlabel(L["pred"]); x.set_ylabel(L["true"])
    for s in x.spines.values():
        s.set_visible(False)
    x.set_xticks(np.arange(-.5, 4), minor=True); x.set_yticks(np.arange(-.5, 4), minor=True)
    x.grid(which="minor", color="white", lw=2); x.tick_params(which="minor", length=0)
    save(fig, "s4_karmasiklik")

    if adj and kal == "cwece":
        reliability(Z, [m for m in ("s1_baseline", a.best) if m in Z], L, comma, save)
        print("yazıldı:", a.out)
        return
    M = M[:6]
    fig, ax = plt.subplots(1, len(M), figsize=(6.85, 1.75), sharey=True, gridspec_kw={"wspace": 0.1})
    for x, m in zip(np.atleast_1d(ax), M):
        b = sum(z["bins"].sum(0) for z in Z[m])
        ok = b[:, 0] > 0.0005 * b[:, 0].sum()
        x.plot([1 / 3, 1], [1 / 3, 1], color="#b5b5b5", lw=0.8, ls=(0, (3, 2)), zorder=1)
        x.plot(b[ok, 1] / b[ok, 0], b[ok, 2] / b[ok, 0], color=BLUE, lw=1.6, marker="o", ms=3.2, mec="white", mew=0.5, zorder=3)
        x.set(xlim=(0.32, 1.02), ylim=(0.32, 1.02), aspect="equal", xticks=[0.4, 0.7, 1.0], yticks=[0.4, 0.7, 1.0])
        x.set_title(L[m], fontsize=7, color=INK, pad=4); x.tick_params(length=0); x.grid(color=GRID, lw=0.5); x.set_axisbelow(True)
        for f in (x.xaxis, x.yaxis):
            f.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: comma(f"{v:.1f}")))
        x.text(0.97, 0.05, comma(f"ECE {S['models'][m]['ece']['mean']:.3f}"), transform=x.transAxes, ha="right", fontsize=6.5, color=INK2)
    np.atleast_1d(ax)[0].set_ylabel(L["acc"]); fig.supxlabel(L["conf"], fontsize=8, color=INK2, y=-0.07)
    save(fig, "s8_guvenilirlik")
    print("yazıldı:", a.out)


if __name__ == "__main__":
    main()
