"""MC çıkarımı (öğrenci: MC Dropout, öğretmen: Bayesyen Flipout), belirsizlik ve büyük görüntüler için çakışmalı karo (256/128) çıkarımı."""
from __future__ import annotations

import time

import numpy as np
import torch

from .model import set_mc

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Etiket haritası: 0 arka plan, 1 hasarsız, 2 hasarlı, 3 yıkık
CLASS_NAMES = {0: "Arka plan", 1: "Hasarsız", 2: "Hasarlı", 3: "Yıkık"}


def pick_device() -> str:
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
    """(..., 2, H, W) eşik aşma olasılıkları -> (..., 3, H, W) sınıf olasılıkları."""
    p1, p2 = p_exceed[..., 0, :, :], p_exceed[..., 1, :, :]
    p2 = torch.minimum(p1, p2)  # sıra tutarlılığı güvencesi
    probs = torch.stack([1 - p1, p1 - p2, p2], dim=-3).clamp_min(0)
    return probs / probs.sum(dim=-3, keepdim=True).clamp_min(1e-8)


def to_class_probs(d: torch.Tensor) -> torch.Tensor:
    """Ham hasar çıktısı -> bina koşullu 3 sınıf olasılığı (hasarsız, hasarlı, yıkık).
    2 kanal: CORAL eşik logitleri · 3 kanal: hasar softmax · 4 kanal: [arka plan + 3 hasar] softmax
    (öğretmen; arka plan atılıp yeniden normalize edilir, bina olasılığı UNet kolundan gelir)."""
    c = d.shape[-3]
    if c == 2:
        return coral_to_class_probs(torch.sigmoid(d))
    p = torch.softmax(d, dim=-3)
    if c == 4:
        p = p[..., 1:, :, :]
        p = p / p.sum(dim=-3, keepdim=True).clamp_min(1e-8)
    return p


@torch.no_grad()
def mc_forward(model, pre: torch.Tensor, post: torch.Tensor, T: int = 10, batched: bool = False):
    """Tek bir 256x256 karo için T MC geçişi. Dönüş: (bina_olasılığı[T,H,W], sınıf_olasılığı[T,3,H,W], ms)."""
    device = next(model.parameters()).device.type
    model.eval()
    set_mc(model, T > 1)
    pre, post = pre.to(device), post.to(device)
    _sync(device)
    t0 = time.perf_counter()
    if batched and hasattr(model, "forward_mc"):  # öğretmen: UNet bir kez, Bayesyen kod çözücü T kez
        b, d = model.forward_mc(pre, post, T)
    elif batched:
        b, d = model(pre.expand(T, -1, -1, -1), post.expand(T, -1, -1, -1))
    else:
        outs = [model(pre, post) for _ in range(T)]
        b = torch.cat([o[0] for o in outs])
        d = torch.cat([o[1] for o in outs])
    _sync(device)
    ms = (time.perf_counter() - t0) * 1000
    set_mc(model, False)
    return torch.sigmoid(b[:, 0]).float().cpu(), to_class_probs(d.float()).cpu(), ms


@torch.no_grad()
def mc_mean(model, pre: torch.Tensor, post: torch.Tensor, T: int, amp: bool = False, must: torch.Tensor | None = None):
    """B karo için T bağımsız MC geçişinin ortalaması, tamamı cihazda (tam test seti ve yumuşak etiketler için).
    Öğretmende belirlenimci UNet bir kez çalışır. must [B] verilirse öğretmenin kod çözücüsü yalnızca must olan ya
    da bina tahmini içeren karolarda örneklenir; diğer karolarda sınıf olasılığı hiçbir sonuca girmez (1/3 döner). Dönüş: bina [B,H,W], sınıf [B,3,H,W] (cihaz üzerinde)."""
    device = next(model.parameters()).device.type
    model.eval()
    set_mc(model, T > 1)
    pre, post = pre.to(device), post.to(device)
    with torch.autocast(device, dtype=torch.float16, enabled=amp and device == "cuda"):
        cls = 0.0
        if hasattr(model, "unet"):
            fpre, fpost = model.unet.enc(pre), model.unet.enc(post)
            bld = torch.sigmoid(model.unet.seg(fpre)[:, 0].float())
            need = None
            if must is not None:
                need = torch.nonzero(must.to(device) | (bld > 0.5).flatten(1).any(1))[:, 0]
                fpre, fpost = [f[need] for f in fpre], [f[need] for f in fpost]
            if need is None or len(need):
                for _ in range(T):
                    cls = cls + to_class_probs(model.decoder(fpre, fpost).float())
            if need is not None:
                full = torch.full((len(bld), 3, *bld.shape[1:]), T / 3, device=bld.device)
                if len(need):
                    full[need] = cls
                cls = full
        else:
            bld = 0.0
            for _ in range(T):
                b, d = model(pre, post)
                bld = bld + torch.sigmoid(b[:, 0].float())
                cls = cls + to_class_probs(d.float())
            bld = bld / T
    set_mc(model, False)
    return bld, cls / T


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
                  stride: int = 128, batched: bool = False, progress=None) -> dict:
    """Herhangi boyuttaki görüntü çifti için çakışmalı karo çıkarımı.
    Örtüşen bölgelerde olasılıklar ortalanır (karo kenarı artefaktlarını azaltır)."""
    H, W = pre_img.shape[:2]
    if H < tile or W < tile:  # küçük görüntüyü sıfırla doldur
        ph, pw = max(0, tile - H), max(0, tile - W)
        pad = lambda im: np.pad(im, ((0, ph), (0, pw), (0, 0)))
        out = predict_image(model, pad(pre_img), pad(post_img), T, tile, stride, batched, progress)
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
            bT, cT, ms = mc_forward(model, a, b, T, batched)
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
