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


def confusion4(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """4x4 karmaşıklık matrisi (satır: gerçek, sütun: tahmin). gt=255 pikselleri yok sayılır."""
    m = gt != 255
    return np.bincount(gt[m].astype(np.int64) * 4 + pred[m].astype(np.int64), minlength=16).reshape(4, 4)


def scores_from_confusion(cm: np.ndarray) -> dict:
    """Toplanmış karmaşıklık matrisinden hasar sınıfı (1..3) F1'leri.
    Arka plan da matriste olduğu için, arka plan olarak kaçırılan bina pikselleri FN, binaya
    taşan tahminler FP sayılır. Ağırlıklı F1: destek (gerçek piksel sayısı) ağırlıklı ortalama."""
    f1 = []
    for c in (1, 2, 3):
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
        "f1_per_class": dict(zip(LABELS4[1:], (100 * f1).round(2).tolist())),
        "f1_weighted": float(100 * (f1 * sup).sum() / max(sup.sum(), 1)),
        "f1_macro": float(100 * f1.mean()),
        "f1_loc": float(100 * f_loc),
        "f1_dmg_harmonic": float(100 * hm),
        "f1_xview2_style": float(100 * (0.3 * f_loc + 0.7 * hm)),
    }
