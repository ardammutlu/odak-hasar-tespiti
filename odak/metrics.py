"""Makaledeki tablolar için metrikler: ağırlıklı/makro F1, sınıf bazlı F1, ECE (M=15), NLL."""
from __future__ import annotations

import numpy as np


def f1_scores(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 3) -> dict:
    """y_true / y_pred: 0..K-1 (yalnızca bina pikselleri / binalar)."""
    per, support = [], []
    for c in range(num_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        per.append(2 * tp / max(2 * tp + fp + fn, 1))
        support.append(np.sum(y_true == c))
    per, support = np.array(per), np.array(support)
    return {
        "f1_per_class": per.tolist(),
        "f1_macro": float(per.mean()),
        "f1_weighted": float((per * support).sum() / max(support.sum(), 1)),
    }


def ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """ECE = Σ |B_m|/N · |acc(B_m) − conf(B_m)|. probs: (N,K)."""
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == y_true).astype(np.float64)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def reliability_bins(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15):
    """Güvenilirlik diyagramı (makale grafiği) için aralık bazlı doğruluk/güven."""
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        rows.append({"bin": (lo + hi) / 2, "acc": float((pred[m] == y_true[m]).mean()) if m.any() else None,
                     "conf": float(conf[m].mean()) if m.any() else None, "count": int(m.sum())})
    return rows


def nll(probs: np.ndarray, y_true: np.ndarray) -> float:
    return float(-np.log(probs[np.arange(len(y_true)), y_true] + 1e-12).mean())


# ------------------------------------------------------------------ piksel düzeyi (Hertel vd. 3.6)
LABELS4 = ["Arka plan", "Hasarsız", "Hasarlı", "Yıkık"]
LABELS5 = ["Arka plan", "Hasarsız", "Az hasarlı", "Ağır hasarlı", "Yıkık"]  # xView2'nin resmî dört derecesi


def confusion4(gt: np.ndarray, pred: np.ndarray, n: int = 4) -> np.ndarray:
    """n x n karmaşıklık matrisi (satır: gerçek, sütun: tahmin; n = arka plan + hasar sınıfı sayısı). gt=255 yok sayılır."""
    m = gt != 255
    return np.bincount(gt[m].astype(np.int64) * n + pred[m].astype(np.int64), minlength=n * n).reshape(n, n)


def scores_from_confusion(cm: np.ndarray) -> dict:
    """Toplanmış karmaşıklık matrisinden hasar sınıfı (1..K) F1'leri.
    Arka plan da matriste olduğu için, arka plan olarak kaçırılan bina pikselleri FN, binaya
    taşan tahminler FP sayılır. Ağırlıklı F1: destek (gerçek piksel sayısı) ağırlıklı ortalama."""
    f1 = []
    for c in range(1, len(cm)):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        f1.append(2 * tp / max(2 * tp + fp + fn, 1))
    f1 = np.array(f1, dtype=np.float64)
    sup = cm[1:, :].sum(1).astype(np.float64)
    # Lokalizasyon F1 (bina vs arka plan)
    tp = cm[1:, 1:].sum()
    fp = cm[0, 1:].sum()
    fn = cm[1:, 0].sum()
    f_loc = 2 * tp / max(2 * tp + fp + fn, 1)
    hm = len(f1) / np.sum(1 / np.clip(f1, 1e-6, None))
    return {
        "f1_per_class": dict(zip(LABELS4[1:] if len(cm) == 4 else LABELS5[1:], (100 * f1).round(2).tolist())),
        "f1_weighted": float(100 * (f1 * sup).sum() / max(sup.sum(), 1)),
        "f1_macro": float(100 * f1.mean()),
        "f1_loc": float(100 * f_loc),
        "f1_dmg_harmonic": float(100 * hm),
        "f1_xview2_style": float(100 * (0.3 * f_loc + 0.7 * hm)),
    }


def xview2_counts(pred: np.ndarray, target_loc: np.ndarray, target_dmg: np.ndarray, grade: np.ndarray | None = None) -> np.ndarray:
    """Resmî xView2 puanlayıcısının saydığı pikseller (DIUx-xView/xView2_scoring, get_row_pair): [bina, 4 hasar sınıfı] x [TP, FP, FN].
    pred: 0 arka plan, 1..4; target_loc: resmî *_pre_disaster_target.png; target_dmg: resmî *_post_disaster_target.png.
    Hasar yalnızca hedefinde hasar derecesi olan piksellerde sayılır; bina olarak kaçırılan piksel o sınıf için FN'dir.
    grade (her pikselde 1..4) verilirse hasar, hedefteki bütün bina piksellerinde bu haritadan sayılır; kaçırılan binalar hasar F1'ini
    düşürmez. MambaBDA'nın açık kodu (ChangeMamba, tasks/bda.py) böyle sayar; onun sonuçlarıyla yalnızca bu sayım karşılaştırılabilir."""
    f = lambda p, t: [int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())]
    v = (target_dmg if grade is None else target_loc) > 0
    p, t = (pred if grade is None else grade)[v], target_dmg[v]
    return np.array([f(pred > 0, target_loc > 0)] + [f(p == c, t == c) for c in range(1, 5)], np.int64)


def xview2_scores(n: np.ndarray) -> dict:
    """xview2_counts toplamlarından resmî puan: 0,3 · bina F1 + 0,7 · dört hasar F1'inin harmonik ortalaması. n [..., 5, 3]."""
    n = np.asarray(n, np.float64)
    f1 = 2 * n[..., 0] / np.maximum(2 * n[..., 0] + n[..., 1] + n[..., 2], 1)
    dmg = 4 / (1 / (f1[..., 1:] + 1e-6)).sum(-1)
    return {"score": 100 * (0.3 * f1[..., 0] + 0.7 * dmg), "loc": 100 * f1[..., 0], "damage": 100 * dmg, "f1": 100 * f1[..., 1:]}
