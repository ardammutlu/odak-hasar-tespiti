"""Makale grafikleri (elsarticle için PDF). Kural: en az 7 numaralı, alt yazılı, metinde atıflı grafik.

  python plots.py --runs runs/teacher_det runs/teacher_bayes runs/student_full \
                  --evals results/eval_teacher.json results/eval_student_full.json \
                  --prep data/xbd_prep --out results/figures

Üretilenler (veri varsa):
  fig1_dataset_distribution  veri seti sınıf dağılımı (piksel, bölüm bazında)
  fig2_loss_curves           eğitim/doğrulama kaybı
  fig3_f1_epochs             doğrulama ağırlıklı F1 – epoch
  fig4_confusion_<tag>       satır-normalize karmaşıklık matrisi
  fig5_reliability           güvenilirlik diyagramı (ECE)
  fig6_class_f1              sınıf bazlı F1 (modeller)
  fig7_ablation              ablasyon (F1w + ECE)
  fig8_speed_accuracy        hız–doğruluk dengesi
  fig9_mc_convergence        MC örnek sayısı – F1/ECE (--t-sweep çıktısı)
"""
import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "savefig.bbox": "tight", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3})
COLORS = {"Hasarsız": "#2e9e44", "Hasarlı": "#f39c12", "Yıkık": "#d62728"}
LANG = "tr"
EN = {"Hasarsız": "No damage", "Hasarlı": "Damaged", "Yıkık": "Destroyed", "Arka plan": "Background",
      "Bina pikseli (milyon)": "Building pixels (million)", "eğitim": "train", "doğrulama": "val", "Kayıp": "Loss",
      "Doğrulama F1 (%)": "Validation F1 (%)", "Tahmin": "Predicted", "Gerçek": "True",
      "Mükemmel kalibrasyon": "Perfect calibration", "Ortalama güven": "Mean confidence", "Doğruluk": "Accuracy",
      "F1 ağırlıklı": "Weighted F1", "F1 ağırlıklı (%)": "Weighted F1 (%)", " 15 FPS hedefi": " 15 FPS target",
      "FPS (256×256 karo, MC dâhil, log)": "FPS (256×256 tile, incl. MC, log)", "MC örnek sayısı T": "Number of MC samples T",
      "Öğretmen": "Teacher", "Öğretmen (det.)": "Teacher (det.)", "Öğretmen (Bayes)": "Teacher (Bayes)",
      "Öğretmen (bölütleme)": "Teacher (segmentation)", "Baseline (KD'siz öğrenci, CE)": "Baseline (no KD, CE)", "KD + CrossEntropy": "KD + cross-entropy",
      "KD + CORAL (SAM 2 yok)": "KD + CORAL (no SAM 2)", "Tam sistem (KD + CORAL + SAM 2)": "Full system (KD + CORAL + SAM 2)"}
NAMES = {"teacher": "Öğretmen", "teacher_seg": "Öğretmen (bölütleme)", "teacher_det": "Öğretmen (det.)",
         "teacher_bayes": "Öğretmen (Bayes)", "s1_baseline": "Baseline (CE)", "s2_kd_ce": "KD + CE",
         "s3_kd_coral": "KD + CORAL", "s4_full": "KD + CORAL + SAM 2"}


def L(x):
    """Etiket çevirisi (--lang en)."""
    return EN.get(x, x) if LANG == "en" else x


def N(tag):
    return L(NAMES.get(tag, tag))


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print("  ✓", name)


def read_log(run):
    p = os.path.join(run, "log.csv")
    if not os.path.exists(p):
        return None
    rows = list(csv.DictReader(open(p)))
    return {k: np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rows]) for k in rows[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--evals", nargs="*", default=[])
    ap.add_argument("--prep", default="data/xbd_prep")
    ap.add_argument("--results", default="results/results.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--lang", choices=["tr", "en"], default="tr")
    a = ap.parse_args()
    global LANG
    LANG = a.lang
    a.out = a.out or ("results/figures_en" if a.lang == "en" else "results/figures")
    os.makedirs(a.out, exist_ok=True)
    evals = [json.load(open(p)) for p in a.evals if os.path.exists(p)]

    # 1 — veri seti dağılımı
    idx = os.path.join(a.prep, "index.csv")
    if os.path.exists(idx):
        rows = list(csv.DictReader(open(idx)))
        splits = [s for s in ("train", "val", "test") if any(r["split"] == s for r in rows)]
        fig, ax = plt.subplots(figsize=(5, 3))
        w = 0.25
        for i, (k, lab) in enumerate([("px_no", "Hasarsız"), ("px_dmg", "Hasarlı"), ("px_des", "Yıkık")]):
            v = [sum(int(r[k]) for r in rows if r["split"] == s) / 1e6 for s in splits]
            ax.bar(np.arange(len(splits)) + (i - 1) * w, v, w, label=L(lab), color=COLORS[lab])
        ax.set_xticks(range(len(splits)), [f"{s}\n(n={sum(r['split'] == s for r in rows)})" for s in splits])
        ax.set_ylabel(L("Bina pikseli (milyon)"))
        ax.set_yscale("log")
        ax.legend()
        save(fig, a.out, "fig1_dataset_distribution")

    # 2–3 — eğitim eğrileri
    logs = {os.path.basename(r.rstrip("/")): read_log(r) for r in a.runs}
    logs = {k: v for k, v in logs.items() if v}
    if logs:
        fig, ax = plt.subplots(figsize=(5, 3))
        for i, (name, lg) in enumerate(logs.items()):
            c = f"C{i}"
            ax.plot(lg["epoch"], lg["train_loss"], c=c, ls="-", label=f"{N(name)} ({L('eğitim')})")
            ax.plot(lg["epoch"], lg["val_loss"], c=c, ls="--", label=f"{N(name)} ({L('doğrulama')})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(L("Kayıp"))
        ax.legend(fontsize=7)
        save(fig, a.out, "fig2_loss_curves")
        fig, ax = plt.subplots(figsize=(5, 3))
        for i, (name, lg) in enumerate(logs.items()):
            key = "val_f1_weighted" if "val_f1_weighted" in lg else "val_f1_building"
            ax.plot(lg["epoch"], lg[key], c=f"C{i}", marker="o", ms=3, label=f"{N(name)} ({key.replace('val_', '')})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(L("Doğrulama F1 (%)"))
        ax.legend(fontsize=7)
        save(fig, a.out, "fig3_f1_epochs")

    # 4 — karmaşıklık matrisleri
    for e in evals:
        cm = np.array(e["confusion"], dtype=np.float64)
        cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
        fig, ax = plt.subplots(figsize=(3.6, 3.2))
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        lab = [L(x) for x in e.get("labels", ["Arka plan", "Hasarsız", "Hasarlı", "Yıkık"])]
        ax.set_xticks(range(4), lab, rotation=30, ha="right")
        ax.set_yticks(range(4), lab)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.5 else "black")
        ax.set_xlabel(L("Tahmin"))
        ax.set_ylabel(L("Gerçek"))
        fig.colorbar(im, fraction=0.046)
        save(fig, a.out, f"fig4_confusion_{e['tag']}")

    # 5 — güvenilirlik diyagramı
    if any(e.get("reliability") for e in evals):
        fig, ax = plt.subplots(figsize=(3.6, 3.4))
        ax.plot([0, 1], [0, 1], "k:", lw=1, label=L("Mükemmel kalibrasyon"))
        for i, e in enumerate(evals):
            rb = [b for b in e.get("reliability", []) if b["acc"] is not None]
            if rb:
                ax.plot([b["conf"] for b in rb], [b["acc"] for b in rb], marker="o", ms=3, c=f"C{i}",
                        label=f"{N(e['tag'])} (ECE={e['ece']:.3f})")
        ax.set_xlabel(L("Ortalama güven"))
        ax.set_ylabel(L("Doğruluk"))
        ax.legend(fontsize=7)
        save(fig, a.out, "fig5_reliability")

    # 6 — sınıf bazlı F1
    if evals:
        fig, ax = plt.subplots(figsize=(5, 3))
        cls = ["Hasarsız", "Hasarlı", "Yıkık"]
        w = 0.8 / len(evals)
        for i, e in enumerate(evals):
            ax.bar(np.arange(3) + (i - (len(evals) - 1) / 2) * w, [e["f1_per_class"][c] for c in cls], w,
                   label=N(e["tag"]), color=f"C{i}")
        ax.set_xticks(range(3), [L(c) for c in cls])
        ax.set_ylabel("F1 (%)")
        ax.legend(fontsize=7)
        save(fig, a.out, "fig6_class_f1")

    # 7 — ablasyon
    if os.path.exists(a.results):
        ab = json.load(open(a.results)).get("ablation", [])
        ab = [r for r in ab if r.get("f1_weighted") is not None]
        if ab:
            fig, ax = plt.subplots(figsize=(5.5, 3))
            x = np.arange(len(ab))
            ax.bar(x, [r["f1_weighted"] for r in ab], 0.6, color="C0", label=L("F1 ağırlıklı"))
            ax.set_xticks(x, [L(r["name"].split(". ", 1)[-1]) for r in ab], rotation=15, ha="right", fontsize=7)
            ax.set_ylabel(L("F1 ağırlıklı (%)"))
            lo = min(r["f1_weighted"] for r in ab)
            ax.set_ylim(max(0, lo - 10), None)
            if all(r.get("ece") is not None for r in ab):
                ax2 = ax.twinx()
                ax2.plot(x, [r["ece"] for r in ab], "o-", c="C3", label="ECE")
                ax2.set_ylabel("ECE", color="C3")
                ax2.grid(False)
            save(fig, a.out, "fig7_ablation")

    # 8 — hız–doğruluk
    if evals:
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        for i, e in enumerate(evals):
            ax.scatter(e["fps_per_tile"], e["f1_weighted"], s=40 + 60 * e["params_M"], c=f"C{i}",
                       label=f"{N(e['tag'])} ({e['params_M']:.2f} M, T={e['T']})", alpha=0.8)
        ax.axvline(15, ls=":", c="gray", lw=1)
        ax.text(15, ax.get_ylim()[0], L(" 15 FPS hedefi"), fontsize=7, color="gray", va="bottom")
        ax.set_xscale("log")
        ax.set_xlabel(L("FPS (256×256 karo, MC dâhil, log)"))
        ax.set_ylabel(L("F1 ağırlıklı (%)"))
        ax.legend(fontsize=7)
        save(fig, a.out, "fig8_speed_accuracy")

    # 9 — MC yakınsaması
    sweeps = [e for e in evals if e.get("t_sweep")]
    if sweeps:
        fig, ax = plt.subplots(figsize=(4.5, 3))
        ax2 = ax.twinx()
        ax2.grid(False)
        for i, e in enumerate(sweeps):
            Ts = [s["T"] for s in e["t_sweep"]]
            ax.plot(Ts, [s["f1_weighted"] for s in e["t_sweep"]], "o-", c=f"C{i}", label=f"{N(e['tag'])} F1w")
            ax2.plot(Ts, [s["ece"] for s in e["t_sweep"]], "s--", c=f"C{i}", alpha=0.6, label=f"{N(e['tag'])} ECE")
        ax.set_xscale("log")
        ax.set_xlabel(L("MC örnek sayısı T"))
        ax.set_ylabel(L("F1 ağırlıklı (%)"))
        ax2.set_ylabel("ECE")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7)
        save(fig, a.out, "fig9_mc_convergence")
    print("Çıktı klasörü:", a.out)


if __name__ == "__main__":
    main()
