"""Görselleştirme yardımcıları."""
from __future__ import annotations

import cv2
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


def building_heatmap(x: np.ndarray, label: np.ndarray, img: np.ndarray, vmax: float | None = None) -> np.ndarray:
    """Belirsizliği yalnızca bina piksellerinde gösterir: hasar başı bina dışında eğitilmediği için oradaki değer anlamsızdır."""
    m = label > 0
    out = np.repeat((img.mean(-1, keepdims=True) * 0.35).astype(np.uint8), 3, -1)
    if m.any():
        out[m] = heatmap(x, vmax=vmax or float(x[m].max()))[m]
    return out


def _parts(label: np.ndarray, probs: np.ndarray, min_px: int):
    """Haritadaki binalar: bitişik ve aynı dereceli pikseller bir bina sayılır. (sınıf olasılıklarının bina ortalaması, bileşen haritası,
    bileşen numarası, kutu ve alan)."""
    for c in (1, 2, 3):
        n, comp, stat, _ = cv2.connectedComponentsWithStats((label == c).astype(np.uint8), connectivity=8)
        p = np.stack([np.bincount(comp.ravel(), q.ravel(), n) for q in probs], 1) / stat[:, cv2.CC_STAT_AREA, None]
        yield from ((p[i], comp, i, stat[i]) for i in range(1, n) if stat[i, cv2.CC_STAT_AREA] >= min_px)


def buildings(label: np.ndarray, probs: np.ndarray, truth: np.ndarray | None = None, min_px: int = 100):
    """Binaların sınıf olasılıkları [n,3], içlerindeki bir nokta [n,2] (x, y) ve `truth` (etiketin sınıf haritası) verilirse gerçek
    dereceleri [n] (binanın en az yarısı etiketli değilse 0)."""
    P, at, y = [], [], []
    for p, comp, i, (x, yy, w, h, area) in _parts(label, probs, min_px):
        m = np.pad((comp[yy:yy + h, x:x + w] == i).astype(np.uint8), 1)
        r, c = np.unravel_index(cv2.distanceTransform(m, cv2.DIST_L2, 3).argmax(), m.shape)
        P.append(p)
        at.append((x + c - 1, yy + r - 1))
        if truth is not None:
            n = np.bincount(truth[yy:yy + h, x:x + w][m[1:-1, 1:-1] > 0], minlength=256)[1:4]
            y.append(int(n.argmax()) + 1 if n.sum() >= area / 2 else 0)
    return np.array(P).reshape(-1, 3), np.array(at, int).reshape(-1, 2), np.array(y, int) if truth is not None else None


def numbered(img: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Noktalara 1'den başlayan numaralı daireler çizer."""
    out, r = img.copy(), max(12, img.shape[1] // 45)
    size = r / 26
    for i, (x, y) in enumerate(points.tolist(), 1):
        cv2.circle(out, (x, y), r + 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, (x, y), r, (20, 60, 130), -1, cv2.LINE_AA)
        (w, h), _ = cv2.getTextSize(str(i), cv2.FONT_HERSHEY_SIMPLEX, size, 2)
        cv2.putText(out, str(i), (x - w // 2, y + h // 2), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def check_first(label: np.ndarray, probs: np.ndarray, share: float = 0.2, min_px: int = 100) -> tuple[list, int]:
    """Uzmanın önce denetlemesi gereken binalar: derecesi en belirsiz `share` dilim (belirsizlik, sınıf olasılıklarının bina
    ortalamasının entropisidir). Dönüş: (bu binaların konturları, toplam bina sayısı)."""
    found = sorted(_parts(label, probs, min_px), key=lambda f: (f[0] * np.log(f[0] + 1e-8)).sum())
    out = []
    for _, comp, i, (x, y, w, h, _) in found[:int(np.ceil(share * len(found)))]:
        m = cv2.dilate(np.pad((comp[y:y + h, x:x + w] == i).astype(np.uint8), 5), np.ones((9, 9), np.uint8))  # çerçeve binayı örtmesin
        out += cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(int(x) - 5, int(y) - 5))[0]
    return out, len(found)


def outline(img: np.ndarray, contours: list, color=(255, 255, 255), width: int = 4) -> np.ndarray:
    return cv2.drawContours(img.copy(), contours, -1, color, width)


def self_check(label: np.ndarray, probs: np.ndarray, min_px: int = 2000) -> tuple | None:
    """Etiketsiz öz denetim (event_selfcheck.py'deki ölçünün tek haritadaki karşılığı): bina piksellerinde kendi kararının ortalama
    olasılığı = haritanın tahmini doğruluğu (%), sınıfların ortalama olasılığı = hasarlı ve yıkık bina alanı payı (%).
    Bina alanı `min_px` pikselden küçükse tahmin güvenilir olmaz: None."""
    p = probs[:, label > 0]
    return (100 * float(p.max(0).mean()), 100 * float(p[1].mean()), 100 * float(p[2].mean())) if p.shape[1] >= min_px else None
