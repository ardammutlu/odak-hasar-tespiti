"""Yol riski ölçümünün şekli: (a) Kahramanmaraş'ta riskli yollar ve uzman işaretleri, (b) rota deneyi.
Kullanım: python plot_roads.py --lang tr --out figures/s10_yol.pdf   (önce evaluate_roads.py)"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

import evaluate_roads as er

INK, INK2, GRID, BLUE, LIGHT, ORANGE = "#191919", "#666666", "#e7e7e7", "#257de0", "#9dc8f7", "#f47230"
TR = dict(flag="Riskli işaretlenen yol", hit="Kapalı yol (yakalandı)", miss="Kapalı yol (kaçırıldı)", x="Kapalı yoldan geçen rota (%)",
          s="En kısa rota", o="Güvenli rota, ilk ayar", n="Güvenli rota, yeni ayar")
EN = dict(flag="Road flagged as risky", hit="Closed road (detected)", miss="Closed road (missed)", x="Routes crossing a closed road (%)",
          s="Shortest route", o="Safe route, initial setting", n="Safe route, calibrated")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["tr", "en"], default="tr")
    ap.add_argument("--data", default="data/roads")
    ap.add_argument("--results", default="results/road_validation.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    L = TR if a.lang == "tr" else EN
    res = json.load(open(a.results))
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8,
                         "axes.edgecolor": "#c2c2c2", "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK, "pdf.fonttype": 42})
    fig, (m, r) = plt.subplots(1, 2, figsize=(6.85, 3.1), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.42})
    c = res["cities"]["AOI04"]["chosen"]
    d = er.load("AOI04", a.data)
    R = er.cover_ratio(d["lines"], d["w"], d["polys"], d["cls"], c["buf_damaged"], c["buf_destroyed"])
    flag, y = R > c["thr"], d["y"]
    P = np.array([d["lines"][i].interpolate(0.5, normalized=True).coords[0] for i in np.flatnonzero(y)]) / 1000
    x0, x1, y0, y1 = 315.45, 318.75, 4159.55, 4162.45  # kent merkezi (UTM 37N, km); sayılar kentin tamamı içindir
    seg = [np.asarray(g.coords) / 1000 for g in d["lines"]]
    m.add_collection(LineCollection([s for s, f in zip(seg, flag) if not f], colors="#cfcfcf", linewidths=0.45, zorder=1))
    m.add_collection(LineCollection([s for s, f in zip(seg, flag) if f], colors=BLUE, linewidths=2.2, zorder=2, capstyle="round"))
    hit = flag[y]
    m.scatter(*P[hit].T, s=20, c=INK, edgecolors="white", linewidths=0.5, zorder=4)
    m.scatter(*P[~hit].T, s=24, marker="D", c=ORANGE, edgecolors="white", linewidths=0.5, zorder=5)
    m.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal", xticks=[], yticks=[])
    for s in m.spines.values():
        s.set_linewidth(0.6)
    bx, by = x0 + 0.12, y0 + 0.12
    m.plot([bx, bx + 0.5], [by, by], color=INK, lw=1.4, solid_capstyle="butt", zorder=6)
    m.text(bx + 0.25, by + 0.05, "500 m", ha="center", va="bottom", fontsize=7, bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.8), zorder=6)
    m.legend(handles=[Line2D([], [], color=BLUE, lw=2, label=L["flag"]),
                      Line2D([], [], marker="o", ls="", color=INK, ms=4, label=L["hit"]),
                      Line2D([], [], marker="D", ls="", color=ORANGE, ms=4, label=L["miss"])],
             loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=7, handletextpad=0.5, columnspacing=1.4)
    names = [v["name"] for v in res["cities"].values()]
    for i, v in enumerate(res["cities"].values()):
        q, h = v["routes"], len(names) - 1 - i
        s, o, n = (q[k]["blocked_pct"] for k in ("shortest", "old", "new"))
        r.plot([n, s], [h, h], color="#d9d9d9", lw=2, zorder=1, solid_capstyle="round")
        r.plot(o, h, "o", color=LIGHT, ms=5, mec="white", mew=0.7, zorder=2)
        r.plot(s, h, "o", color="#8a8a8a", ms=7, mec="white", mew=0.9, zorder=3)
        r.plot(n, h, "o", color=BLUE, ms=7, mec="white", mew=0.9, zorder=4)
        f = lambda t: f"{t:.0f}"
        r.text(s + 2.2, h, f(s), va="center", ha="left", fontsize=7.5, color=INK2)
        r.text(n - 2.2, h, f(n), va="center", ha="right", fontsize=7.5, color=INK, fontweight="bold")
    r.set(yticks=range(len(names)), yticklabels=names[::-1], xlim=(-6, 64), ylim=(-0.6, len(names) - 0.4), xticks=range(0, 61, 20))
    r.set_xlabel(L["x"], fontsize=7.5)
    r.tick_params(length=0)
    r.grid(axis="x", color=GRID, lw=0.6)
    r.set_axisbelow(True)
    for k in ("top", "right", "left"):
        r.spines[k].set_visible(False)
    r.legend(handles=[Line2D([], [], marker="o", ls="", color=c_, ms=k, label=t) for c_, k, t in (("#8a8a8a", 5.5, L["s"]), (LIGHT, 4.5, L["o"]), (BLUE, 5.5, L["n"]))],
             loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=1, frameon=False, fontsize=7, handletextpad=0.3, labelspacing=0.3)
    for ax, t in ((m, "a"), (r, "b")):
        ax.text(-0.02 if ax is m else -0.42, 1.02, t, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom", ha="right" if ax is m else "left")
    print("kent geneli yakalanan", int(hit.sum()), "kaçan", int((~hit).sum()))
    fig.savefig(a.out, bbox_inches="tight", dpi=300)


if __name__ == "__main__":
    main()
