"""Görselleştirme yardımcıları."""
from __future__ import annotations

import numpy as np
from matplotlib import colormaps

# 0 arka plan, 1 hasarsız, 2 hasarlı, 3 yıkık
PALETTE = np.array([[0, 0, 0], [46, 204, 64], [255, 165, 0], [230, 30, 30]], dtype=np.uint8)
HEX = {1: "#2ecc40", 2: "#ffa500", 3: "#e61e1e"}


def overlay(img: np.ndarray, label: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    out = img.astype(np.float32).copy()
    m = label > 0
    out[m] = (1 - alpha) * out[m] + alpha * PALETTE[label[m]]
    return out.clip(0, 255).astype(np.uint8)


def colorize(label: np.ndarray) -> np.ndarray:
    return PALETTE[label]


def heatmap(x: np.ndarray, cmap: str = "magma", vmax: float | None = None) -> np.ndarray:
    v = x / (vmax if vmax else max(float(x.max()), 1e-6))
    return (colormaps[cmap](v.clip(0, 1))[..., :3] * 255).astype(np.uint8)


def class_stats(label: np.ndarray) -> dict:
    total = max(int((label > 0).sum()), 1)
    return {c: int((label == c).sum()) / total * 100 for c in (1, 2, 3)}
