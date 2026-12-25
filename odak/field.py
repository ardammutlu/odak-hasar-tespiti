"""Haritayı sahadan gelen birkaç bina bilgisiyle yeniden ayarlama. Ölçümü: field_reports.py.

Ağ yeniden eğitilmez; yalnızca olasılıklar ayarlanır (vektör ölçekleme, Guo vd. 2017):
    q_k ∝ exp(a_k · log p_k + b_k),   (a, b) → (1, 0)'a doğru cezalı
Bilgi yoksa hiçbir şey değişmez; bilgi arttıkça veri cezaya baskın gelir. Bildirilen binalar rastgele seçilmelidir: yalnızca
belirsiz ya da yalnızca yıkık binalar bildirilirse ayar, haritanın geri kalanı için yanlış olur.
"""
from __future__ import annotations

import numpy as np

LAM = 3.0  # cezanın büyüklüğü, xBD doğrulama bölümünde üç tohumla seçildi (field_reports.py)


def fit(L: np.ndarray, y: np.ndarray, lam: float = LAM) -> np.ndarray:
    """L [N,K] binaların log-olasılıkları, y [N] sahadaki derece (0..K-1) -> (a, b) [2K]; dışbükey en iyileme."""
    from scipy.optimize import minimize
    K = L.shape[1]
    Y = np.eye(K)[y]

    def f(t):
        s = L * t[:K] + t[K:]
        s = s - s.max(1, keepdims=True)
        z = np.exp(s).sum(1, keepdims=True)
        g = np.exp(s) / z - Y
        loss = -(s - np.log(z))[np.arange(len(y)), y].sum() + lam / 2 * (4 * ((t[:K] - 1) ** 2).sum() + (t[K:] ** 2).sum())
        return loss, np.r_[(g * L).sum(0) + 4 * lam * (t[:K] - 1), g.sum(0) + lam * t[K:]]

    return minimize(f, np.r_[np.ones(K), np.zeros(K)], jac=True, method="L-BFGS-B").x


def apply(p: np.ndarray, t: np.ndarray, axis: int = 0) -> np.ndarray:
    """p: sınıf olasılıkları, sınıflar `axis` ekseninde -> yeniden ayarlanmış olasılıklar."""
    K = len(t) // 2
    q = np.moveaxis(np.log(np.clip(p, 1e-6, None)), axis, -1) * t[:K] + t[K:]
    q = np.exp(q - q.max(-1, keepdims=True))
    return np.moveaxis(q / q.sum(-1, keepdims=True), -1, axis)
