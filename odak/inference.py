"""MC çıkarımı (öğrenci: MC Dropout, öğretmen: Bayesyen Flipout), belirsizlik ve büyük görüntüler için çakışmalı karo (256/128) çıkarımı."""
from __future__ import annotations

import json
import os
import time

import cv2
import numpy as np
import torch

from .model import set_mc

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Etiket haritası: 0 arka plan, 1 hasarsız, 2 hasarlı, 3 yıkık
CLASS_NAMES = {0: "Arka plan", 1: "Hasarsız", 2: "Hasarlı", 3: "Yıkık"}


def pick_device() -> str:
    if os.environ.get("ODAK_DEVICE"):  # ör. ODAK_DEVICE=cpu
        return os.environ["ODAK_DEVICE"]
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def preprocess(img: np.ndarray) -> torch.Tensor:
    """HxWx3 uint8 RGB -> 1x3xHxW, ImageNet normalizasyonu."""
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)


def coral_to_class_probs(p_exceed: torch.Tensor) -> torch.Tensor:
    """(..., K-1, H, W) eşik aşma olasılıkları -> (..., K, H, W) sınıf olasılıkları."""
    p = list(p_exceed.unbind(-3))
    for i in range(1, len(p)):
        p[i] = torch.minimum(p[i - 1], p[i])  # sıra tutarlılığı güvencesi
    probs = torch.stack([1 - p[0], *(a - b for a, b in zip(p, p[1:])), p[-1]], dim=-3).clamp_min(0)
    return probs / probs.sum(dim=-3, keepdim=True).clamp_min(1e-8)


def to_class_probs(d: torch.Tensor, classes: int = 3) -> torch.Tensor:
    """Ham hasar çıktısı -> bina koşullu K sınıf olasılığı (K=3: hasarsız, hasarlı, yıkık).
    K-1 kanal: CORAL eşik logitleri · K kanal: hasar softmax · K+1 kanal: [arka plan + K hasar] softmax
    (öğretmen; arka plan atılıp yeniden normalize edilir, bina olasılığı UNet kolundan gelir)."""
    c = d.shape[-3]
    if c == classes - 1:
        return coral_to_class_probs(torch.sigmoid(d))
    p = torch.softmax(d, dim=-3)
    if c == classes + 1:
        p = p[..., 1:, :, :]
        p = p / p.sum(dim=-3, keepdim=True).clamp_min(1e-8)
    return p


@torch.no_grad()
def mc_forward(model, pre: torch.Tensor, post: torch.Tensor, T: int = 10, batched: bool = False, views: bool = False):
    """Tek bir 256x256 karo için T MC geçişi. Dönüş: (bina_olasılığı[T,H,W], sınıf_olasılığı[T,3,H,W], ms).
    views: her geçiş karoyu başka bir yönde görür (90° dönüşler ve ayna); çıktılar eski yönüne çevrilir, hesap yükü aynı kalır."""
    device = next(model.parameters()).device.type
    model.eval()
    set_mc(model, T > 1)
    pre, post = pre.to(device), post.to(device)
    _sync(device)
    t0 = time.perf_counter()
    V = [VIEWS[i % len(VIEWS) if views and T > 1 else 0] for i in range(T)]
    if batched and hasattr(model, "forward_mc"):  # öğretmen: UNet bir kez, Bayesyen kod çözücü T kez
        b, d = model.forward_mc(pre, post, T)
        views = False
    elif batched:
        b, d = model(torch.cat([orient(pre, *v) for v in V]), torch.cat([orient(post, *v) for v in V]))
    else:
        outs = [model(orient(pre, *v), orient(post, *v)) for v in V]
        b = torch.cat([o[0] for o in outs])
        d = torch.cat([o[1] for o in outs])
    if views and T > 1:
        b, d = [torch.cat([unorient(x[i:i + 1], *v) for i, v in enumerate(V)]) for x in (b, d)]
    _sync(device)
    ms = (time.perf_counter() - t0) * 1000
    set_mc(model, False)
    return torch.sigmoid(b[:, 0]).float().cpu(), to_class_probs(d.float(), getattr(model, "num_classes", 3)).cpu(), ms


# MC geçişlerinin görünümleri: 8 yön (90° dönüşler ve ayna) ve karo ızgarasının kaydırılması (piksel, 256'lık karo için)
VIEWS = [(k, f) for k in range(4) for f in (False, True)]
SHIFTS = [(0, 0), (128, 128), (64, 192), (192, 64), (128, 0), (0, 128), (192, 192), (64, 64), (32, 96), (96, 32)]


def orient(x, k, flip):
    x = torch.rot90(x, k, (-2, -1))
    return x.flip(-1) if flip else x


def unorient(x, k, flip):
    return torch.rot90(x.flip(-1) if flip else x, -k, (-2, -1))


def shift_grid(x, dy, dx, grid):
    """[B,C,t,t] karolar (bir görüntünün grid=(satır, sütun) ızgarası) -> dairesel kaydırılmış ızgaranın karoları."""
    if not (dy or dx):
        return x
    (r, c), t = grid, x.shape[-1]
    im = x.reshape(r, c, -1, t, t).permute(2, 0, 3, 1, 4).reshape(-1, r * t, c * t).roll((dy, dx), (1, 2))
    return im.reshape(-1, r, t, c, t).permute(1, 3, 0, 2, 4).reshape(r * c, -1, t, t)


def student_pass(model, pre, post, i, grid, K):
    """Öğrencinin i. geçişi; grid verilirse i. görünümle (yön + kaydırma). Birden çok ağ varsa (checkpoint.Ensemble) i. geçiş
    sıradaki ağda çalışır. Dönüş: bina [B,H,W], sınıf [B,K,H,W]."""
    if hasattr(model, "members"):
        model = model.members[i % len(model.members)]
    t = pre.shape[-1]
    k, f = VIEWS[i % len(VIEWS)] if grid else (0, False)
    dy, dx = [v * t // 256 for v in SHIFTS[i % len(SHIFTS)]] if grid else (0, 0)
    b, d = model(orient(shift_grid(pre, dy, dx, grid), k, f), orient(shift_grid(post, dy, dx, grid), k, f))
    return (shift_grid(unorient(torch.sigmoid(b.float()), k, f), -dy, -dx, grid)[:, 0],
            shift_grid(unorient(to_class_probs(d.float(), K), k, f), -dy, -dx, grid))


@torch.no_grad()
def mc_mean(model, pre: torch.Tensor, post: torch.Tensor, T: int, amp: bool = False, must: torch.Tensor | None = None,
            grid: tuple[int, int] | None = None, entropy: bool = False):
    """B karo için T bağımsız MC geçişinin ortalaması, tamamı cihazda (tam test seti ve yumuşak etiketler için).
    Öğretmende belirlenimci UNet görünüm başına bir kez çalışır. must [B] verilirse öğretmenin kod çözücüsü yalnızca must
    olan ya da bina tahmini içeren karolarda örneklenir; diğer karolarda sınıf olasılığı hiçbir sonuca girmez (1/K döner).

    grid=(satır, sütun): karolar bir görüntünün çakışmasız ızgarasıysa verilir. O zaman her geçiş görüntüyü başka bir yönde
    ve (öğrencide) başka bir karo ızgarasıyla görür. Geçiş sayısı değişmediği için hesap yükü artmaz; hata ortalanır,
    karo kenarlarının etkisi azalır. Kaydırma daireseldir: görüntü kenarında karşı kenarla birleşen karolar her geçişte değişir.
    Dönüş: bina [B,H,W], sınıf [B,K,H,W] (cihaz üzerinde); entropy=True ise ayrıca geçişlerin entropi ortalaması [B,H,W].
    Karşılıklı bilgi = ortalama olasılığın entropisi − geçişlerin entropi ortalaması.
    Dört dereceli modelde entropi [B,2,H,W]: dört derece ve üç sınıfa birleştirilmiş olasılık."""
    K = getattr(model, "num_classes", 3)
    H1 = lambda p: -(p * torch.log(p.clamp_min(1e-12))).sum(1)
    ent = (lambda p: 0.0) if not entropy else (lambda p: torch.stack([H1(p), H1(merge_damaged(p))], 1)) if K == 4 else H1
    device = next(model.parameters()).device.type
    model.eval()
    set_mc(model, T > 1)
    pre, post = pre.to(device), post.to(device)
    with torch.autocast(device, dtype=torch.float16, enabled=amp and device == "cuda"):
        cls = bld = eh = 0.0
        if hasattr(model, "unet"):
            views = VIEWS[:min(T, len(VIEWS))] if grid else VIEWS[:1]
            share = [T // len(views) + (i < T % len(views)) for i in range(len(views))]
            for (k, f), n in zip(views, share):
                fpre, fpost = model.unet.enc(orient(pre, k, f)), model.unet.enc(orient(post, k, f))
                b = unorient(torch.sigmoid(model.unet.seg(fpre)[:, 0].float()), k, f)
                bld = bld + b * n / T
                need = None
                if must is not None:
                    need = torch.nonzero(must.to(device) | (b > 0.5).flatten(1).any(1))[:, 0]
                    fpre, fpost = [x[need] for x in fpre], [x[need] for x in fpost]
                c = e = 0.0
                if need is None or len(need):
                    for _ in range(n):
                        q = unorient(to_class_probs(model.decoder(fpre, fpost).float(), K), k, f)
                        c, e = c + q, e + ent(q)
                if need is not None:
                    full = torch.full((len(b), K, *b.shape[1:]), n / K, device=b.device)
                    fe = torch.zeros((len(b), 2, *b.shape[1:]) if K == 4 else b.shape, device=b.device)
                    if len(need):
                        full[need] = c
                        if entropy:
                            fe[need] = e
                    c, e = full, fe
                cls, eh = cls + c, eh + e
        else:
            for i in range(T):
                b, c = student_pass(model, pre, post, i, grid, K)
                bld, cls, eh = bld + b / T, cls + c, eh + ent(c)
    set_mc(model, False)
    return (bld, cls / T, eh / T) if entropy else (bld, cls / T)


def object_decision(bld: np.ndarray, cls: np.ndarray, thr: float = 0.5, max_area: int = 20000) -> np.ndarray:
    """Bina bazında karar. Bir binanın tek hasar derecesi vardır; bu yüzden tahmin edilen her bina parçasında
    (4-komşu bağlı bileşen) sınıf olasılıklarının ortalaması alınır ve bütün parçaya tek sınıf verilir.
    max_area'dan büyük parçalar birleşmiş bina blokları olabilir; onlarda piksel kararı kalır.
    bld [H,W], cls [K,H,W] olasılık -> [H,W] uint8: 0 arka plan, 1..K hasar sınıfı (K=3: hasarsız, hasarlı, yıkık)."""
    m = (bld > thr).astype(np.uint8)
    pred = np.where(m, cls.argmax(0) + 1, 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    if n > 1:
        idx = lab.ravel()
        best = np.stack([np.bincount(idx, c.ravel(), n) for c in cls]).argmax(0).astype(np.uint8) + 1
        ok = st[:, cv2.CC_STAT_AREA] <= max_area
        ok[0] = False
        pred = np.where(ok[lab], best[lab], pred)
    return pred


def merge_damaged(p):
    """Dört derecenin olasılıkları [...,4,H,W] -> üç sınıf [...,3,H,W]: az ve ağır hasar toplanır."""
    return (torch.cat if torch.is_tensor(p) else np.concatenate)(
        [p[..., :1, :, :], p[..., 1:2, :, :] + p[..., 2:3, :, :], p[..., 3:, :, :]], -3)


def prior_weights(path: str, classes: int = 3) -> np.ndarray:
    """class_prior.py çıktısından düzeltme çarpanları. Dört dereceyle ölçülmüş dosya üç sınıf için de kullanılır:
    az ve ağır hasarın doğal ve örneklenen payları toplanır."""
    q = json.load(open(path))
    if len(q["w"]) == classes:
        return np.array(q["w"])
    n, s = (np.array([v[0], v[1] + v[2], v[3]]) for v in (q["natural"], q["sampled"]))
    assert classes == 3
    w = n / s
    return w / w[0]


def adjust_prior(cls, w):
    """Aşırı örneklemenin sınıf oranlarında yaptığı kaymayı geri alır: p'(y|x) ∝ p(y|x) · w_y (w: class_prior.py çıktısı).
    cls [K,...] numpy dizisi ya da tensör; dönüş aynı türde ve toplamı 1."""
    q = cls * (torch.as_tensor(w, dtype=cls.dtype, device=cls.device) if torch.is_tensor(cls) else
               np.asarray(w, dtype=cls.dtype)).reshape(len(w), *[1] * (cls.ndim - 1))
    return q / q.sum(0)


def to_tiles(img: np.ndarray, tile: int = 256) -> torch.Tensor:
    """HxWx3 uint8 -> çakışmasız karolar [N,3,tile,tile], normalize (H ve W, tile'ın katı olmalı)."""
    H, W = img.shape[:2]
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    x = x.reshape(H // tile, tile, W // tile, tile, 3).transpose(0, 2, 4, 1, 3).reshape(-1, 3, tile, tile)
    return torch.from_numpy(np.ascontiguousarray(x))


def from_tiles(t: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """[N,C,tile,tile] -> [C,H,W] (to_tiles'ın tersi)."""
    n, c, h, w = t.shape
    return t.reshape(H // h, W // w, c, h, w).permute(2, 0, 3, 1, 4).reshape(c, H, W)


def summarize(bld_T: torch.Tensor, cls_T: torch.Tensor, thr: float = 0.5) -> dict:
    """MC örneklerinden nihai tahmin + belirsizlik.
    - entropy: tahmin entropisi (toplam belirsizlik), [0,1] normalize
    - mutual_info: karşılıklı bilgi (epistemik / model belirsizliği), [0,1] normalize
    """
    eps = 1e-8
    bld = bld_T.mean(0)
    cls = cls_T.mean(0)
    log3 = np.log(3)
    ent = -(cls * (cls + eps).log()).sum(0) / log3
    exp_ent = (-(cls_T * (cls_T + eps).log()).sum(1)).mean(0) / log3
    mi = (ent - exp_ent).clamp_min(0)
    label = torch.where(bld > thr, cls.argmax(0) + 1, torch.zeros_like(bld, dtype=torch.long))
    return {
        "building_prob": bld.numpy(),
        "class_probs": cls.numpy(),
        "label": label.numpy().astype(np.uint8),
        "entropy": ent.numpy(),
        "mutual_info": mi.numpy(),
    }


def _positions(n: int, tile: int, stride: int) -> list[int]:
    if n <= tile:
        return [0]
    pos = list(range(0, n - tile + 1, stride))
    if pos[-1] != n - tile:
        pos.append(n - tile)
    return pos


@torch.no_grad()
def predict_image(model, pre_img: np.ndarray, post_img: np.ndarray, T: int = 10, tile: int = 256,
                  stride: int = 128, batched: bool = False, progress=None, views: bool = False, prior=None) -> dict:
    """Herhangi boyuttaki görüntü çifti için çakışmalı karo çıkarımı.
    Örtüşen bölgelerde olasılıklar ortalanır (karo kenarı artefaktlarını azaltır).
    views: bkz. mc_forward. prior: sınıf oranı düzeltmesinin ağırlıkları (class_prior.py), ortalamadan sonra bir kez uygulanır."""
    H, W = pre_img.shape[:2]
    if H < tile or W < tile:  # küçük görüntüyü sıfırla doldur
        ph, pw = max(0, tile - H), max(0, tile - W)
        pad = lambda im: np.pad(im, ((0, ph), (0, pw), (0, 0)))
        out = predict_image(model, pad(pre_img), pad(post_img), T, tile, stride, batched, progress, views, prior)
        for k in ("building_prob", "label", "entropy", "mutual_info"):
            out[k] = out[k][:H, :W]
        out["class_probs"] = out["class_probs"][:, :H, :W]
        return out

    acc_b = np.zeros((H, W), np.float32)
    acc_c = np.zeros((3, H, W), np.float32)
    cnt = np.zeros((H, W), np.float32)
    ys, xs = _positions(H, tile, stride), _positions(W, tile, stride)
    total, done, tile_ms = len(ys) * len(xs), 0, []
    acc_ent = np.zeros((H, W), np.float32)
    acc_mi = np.zeros((H, W), np.float32)
    for y in ys:
        for x in xs:
            a = preprocess(pre_img[y:y + tile, x:x + tile])
            b = preprocess(post_img[y:y + tile, x:x + tile])
            bT, cT, ms = mc_forward(model, a, b, T, batched, views)
            tile_ms.append(ms)
            s = summarize(bT, cT)
            sl = (slice(y, y + tile), slice(x, x + tile))
            acc_b[sl] += s["building_prob"]
            acc_c[(slice(None),) + sl] += s["class_probs"]
            acc_ent[sl] += s["entropy"]
            acc_mi[sl] += s["mutual_info"]
            cnt[sl] += 1
            done += 1
            if progress:
                progress(done / total)
    bld = acc_b / cnt
    cls = acc_c / cnt
    if prior is not None:
        cls = adjust_prior(cls, prior)
    label = np.where(bld > 0.5, cls.argmax(0) + 1, 0).astype(np.uint8)
    ms_arr = np.array(tile_ms)
    # İlk karo ısınma (warm-up) içerdiği için hız istatistiğinde medyan kullanılır
    med = float(np.median(ms_arr))
    return {
        "building_prob": bld, "class_probs": cls, "label": label,
        "entropy": acc_ent / cnt, "mutual_info": acc_mi / cnt,
        "n_tiles": total, "total_ms": float(ms_arr.sum()),
        "ms_per_tile": med, "fps_per_tile": 1000.0 / med if med > 0 else float("nan"),
    }


@torch.no_grad()
def benchmark(model, T: int = 10, runs: int = 30, batched: bool = False, size: int = 256) -> dict:
    """batch=1, tek karo, T MC geçişi dâhil gecikme (önerideki 15 FPS ölçütü)."""
    x = torch.zeros(1, 3, size, size)
    for _ in range(5):
        mc_forward(model, x, x, T, batched)
    times = [mc_forward(model, x, x, T, batched)[2] for _ in range(runs)]
    med = float(np.median(times))
    return {"T": T, "batched": batched, "ms_median": med, "ms_p90": float(np.percentile(times, 90)),
            "fps": 1000.0 / med}
