"""Veri yükleyiciler: xBD karoları (öğrenci + öğretmen hasar aşaması) ve OpenEarthMap binaları (öğretmen bölütleme aşaması)."""
from __future__ import annotations

import csv
import glob
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .inference import MEAN, STD


def _norm(img: np.ndarray) -> torch.Tensor:
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def _read_rgb(path: str) -> np.ndarray:
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def _photometric(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Parlaklık/kontrast (p=0.5) ve Gauss bulanıklığı (p=0.2) — önerideki 2.1.4."""
    out = img.astype(np.float32)
    if rng.random() < 0.5:
        c = rng.uniform(0.8, 1.2)
        b = rng.uniform(-0.2, 0.2) * 255
        out = (out - out.mean()) * c + out.mean() + b
    if rng.random() < 0.2:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)
    return out.clip(0, 255).astype(np.uint8)


def _geometric(arrs: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    """Tüm dizilere aynı çevirme/döndürme (90/180/270)."""
    k = int(rng.integers(0, 4))
    fh, fv = rng.random() < 0.5, rng.random() < 0.5
    out = []
    for a in arrs:
        a = np.rot90(a, k, axes=(0, 1)) if a.ndim >= 2 else a
        if fh:
            a = a[:, ::-1]
        if fv:
            a = a[::-1]
        out.append(np.ascontiguousarray(a))
    return out


# ------------------------------------------------------------------ hızlı okuma (blok deposu)
B = 64  # blok kenarı: 256'lık kırpma en çok 5x5 blok okur


def _save_npy(path: str, a: np.ndarray) -> None:
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "wb") as f:
        np.save(f, a)
    os.replace(tmp, path)


def _to_blocks(a: np.ndarray) -> np.ndarray:
    H, W, C = a.shape
    return np.ascontiguousarray(a.reshape(H // B, B, W // B, B, C).transpose(0, 2, 1, 3, 4))


def _read_blocks(m: np.ndarray, y0: int, x0: int, c: int) -> np.ndarray:
    by, bx = y0 // B, x0 // B
    s = np.asarray(m[by:(y0 + c - 1) // B + 1, bx:(x0 + c - 1) // B + 1])
    n, k = s.shape[:2]
    s = s.transpose(0, 2, 1, 3, 4).reshape(n * B, k * B, -1)
    return s[y0 - by * B:y0 - by * B + c, x0 - bx * B:x0 - bx * B + c]


def cache_image(r: dict, prep: str, cache: str) -> None:
    """Bir görüntüyü depoya yazar: <stem>.blk.npy (öncesi, sonrası, bina, hasar) ve <stem>.dmg.npy (hasarlı/yıkık
    piksellerin sıra numaraları; hasar odaklı kırpma için)."""
    p = os.path.join(cache, r["stem"])
    if os.path.exists(p + ".blk.npy"):
        return
    rd = lambda s: _read_rgb(os.path.join(r["img_dir"], f"{r['stem']}_{s}_disaster.png"))
    m = [cv2.imread(os.path.join(prep, "masks", f"{r['stem']}_{k}.png"), cv2.IMREAD_GRAYSCALE) for k in ("bld", "dmg")]
    _save_npy(p + ".dmg.npy", np.flatnonzero((m[1] >= 2) & (m[1] < 255)).astype(np.int32))
    _save_npy(p + ".blk.npy", _to_blocks(np.dstack([rd("pre"), rd("post"), *m])))


def build_cache(prep: str, cache: str, splits=("train", "val"), workers: int | None = None) -> None:
    os.makedirs(cache, exist_ok=True)
    for f in glob.glob(os.path.join(cache, "*.npy")):  # eski biçim
        if not f.endswith((".blk.npy", ".dmg.npy")):
            os.remove(f)
    rows = [r for r in csv.DictReader(open(os.path.join(prep, "index.csv"))) if r["split"] in splits]
    todo = [r for r in rows if not os.path.exists(os.path.join(cache, r["stem"] + ".blk.npy"))]
    if todo:
        t = time.time()
        with ThreadPoolExecutor(workers or os.cpu_count() or 2) as ex:
            for k, _ in enumerate(ex.map(lambda r: cache_image(r, prep, cache), todo), 1):
                if k % 500 == 0:
                    print(f"görüntü deposu {k}/{len(todo)}", flush=True)
        print(f"Görüntü deposu hazır: {len(todo)} görüntü, {(time.time() - t) / 60:.1f} dk", flush=True)


_K = {k: torch.from_numpy(np.outer(*[cv2.getGaussianKernel(k, 0, cv2.CV_32F)[:, 0]] * 2)) for k in (3, 5)}


def to_device(b: dict, device: str) -> dict:
    """Batch'i cihaza taşır. Depodan gelen uint8 batch'te fotometrik artırma ve normalizasyon burada,
    GPU'da yapılır (_photometric ve _norm ile aynı işlem)."""
    b = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in b.items()}
    if "raw" not in b:
        return b
    raw, aug = b.pop("raw"), b.pop("aug").cpu()
    out = {}
    for j, name in enumerate(("pre", "post")):
        x = raw[..., 3 * j:3 * j + 3].permute(0, 3, 1, 2).float()
        for i in range(len(x)):
            on, c, br, k = aug[i, j].tolist()
            if on:
                m = x[i].mean()
                x[i] = (x[i] - m) * c + m + br
            if k:
                k = int(k)
                w = _K[k].to(x).expand(3, 1, k, k)
                x[i] = F.conv2d(F.pad(x[i][None], [k // 2] * 4, mode="reflect"), w, groups=3)[0]
            if on or k:
                x[i] = x[i].clamp(0, 255).floor()
        t = lambda a: torch.from_numpy(a).to(x).view(1, 3, 1, 1)
        out[name] = (x / 255.0 - t(MEAN)) / t(STD)
    dmg = raw[..., 7].long()
    valid = (dmg >= 1) & (dmg < 255)
    out.update(bld=raw[..., 6].long(), dmg4=dmg, y=torch.where(valid, dmg - 1, 0), dmask=valid.float())
    if "soft" in b:
        out["teacher"] = b.pop("soft").permute(0, 3, 1, 2).float() / 255.0
    return {**b, **out}


def strong_aug(b: dict) -> dict:
    """to_device çıktısına ek artırma, cihaz üzerinde: öncesi ve sonrası için bağımsız kanal kazancı (ışık ve algılayıcı farkı),
    ortak ölçek (0,75–1,33; farklı yer örnekleme aralığı) ve en çok 3 piksellik kayma (görüntü eşleme hatası)."""
    x, y = b["pre"], b["post"]
    n, dev = len(x), x.device
    for k in ("pre", "post"):
        gain, off = 1 + 0.3 * (torch.rand(n, 3, 1, 1, device=dev) - 0.5), 0.4 * (torch.rand(n, 3, 1, 1, device=dev) - 0.5)
        on = (torch.rand(n, 1, 1, 1, device=dev) < 0.6).float()
        b[k] = b[k] * (1 + (gain - 1) * on) + off * on
    if torch.rand(1).item() < 0.5:
        s = 0.75 + 0.58 * torch.rand(1).item()
        th = torch.zeros(n, 2, 3, device=dev)
        th[:, 0, 0] = th[:, 1, 1] = s
        if s < 1:
            th[:, :, 2] = (torch.rand(n, 2, device=dev) * 2 - 1) * (1 - s)
        g = F.affine_grid(th, x.shape, align_corners=False)
        for k in ("pre", "post"):
            b[k] = F.grid_sample(b[k], g, padding_mode="reflection", align_corners=False)
        for k in ("bld", "dmg4", "y", "dmask", "teacher"):  # görüntüyle aynı yansıtma: etiket ve görüntü hep eşleşir
            if k in b:
                v = b[k].float() if b[k].ndim == 4 else b[k][:, None].float()
                v = F.grid_sample(v, g, mode="nearest", padding_mode="reflection", align_corners=False)
                b[k] = v if b[k].ndim == 4 else v[:, 0].to(b[k].dtype)
    if torch.rand(1).item() < 0.3:
        dy, dx = torch.randint(-3, 4, (2,)).tolist()
        b["post"] = torch.roll(b["post"], (dy, dx), (2, 3))
    return b


class XBDTiles(Dataset):
    """prepare_xbd.py çıktısından 256x256 karolar.

    train=True : rastgele kırpma; yıkık/hasarlı içeren görüntüler ve bölgeler aşırı örneklenir.
    train=False: çakışmasız ızgara karolar (doğrulama).
    masks='poly' (xBD poligonları) | 'sam2' (sam2_masks.py çıktısı; yoksa poligona düşer).
    soft_dir: make_soft_labels.py çıktısı (öğretmen eşik olasılıkları) — KD için. .npz (tam görüntü) ya da
              .npy (--sparse: yalnızca geçerli bina pikselleri).
    cache: verilirse görüntü ve maskeler blok deposundan okunur (build_cache); __getitem__ uint8 döndürür,
           kalan işlemler to_device ile GPU'da yapılır. Çıktı, cache'siz yolla aynıdır.
    """

    def __init__(self, prep: str, split: str, masks: str = "poly", crop: int = 256, train: bool = True,
                 soft_dir: str | None = None, samples_per_epoch: int | None = None, oversample: bool = True,
                 disasters: list[str] | None = None, cache: str | None = None):
        rows = [r for r in csv.DictReader(open(os.path.join(prep, "index.csv"))) if r["split"] == split]
        assert not (cache and masks == "sam2"), "cache yalnızca xBD poligon maskeleriyle kullanılır"
        self.cache, self._rng = cache, None
        if cache:
            os.makedirs(cache, exist_ok=True)
        if disasters:
            rows = [r for r in rows if r["disaster"] in disasters]
        if not rows:
            raise ValueError(f"'{split}' bölümünde görüntü yok ({prep}/index.csv)")
        self.rows, self.prep, self.masks, self.crop, self.train = rows, prep, masks, crop, train
        self.soft_dir = soft_dir
        self.n = samples_per_epoch or len(rows) * 4
        w = np.array([1.0 + 3.0 * (int(r["px_dmg"]) > 0) + 4.0 * (int(r["px_des"]) > 0) for r in rows])
        w = w * [float(r.get("area") or 1) for r in rows]  # küçük görüntüler (EBD, 512x512) alanları oranında örneklenir
        self.p = w / w.sum() if oversample else np.full(len(rows), 1 / len(rows))
        self.grid = [(i, y, x) for i in range(len(rows)) for y in range(0, 1024, crop) for x in range(0, 1024, crop)]
        self.sam2_missing = 0
        if masks == "sam2":
            miss = sum(not os.path.exists(os.path.join(prep, "masks", f"{r['stem']}_bld_sam2.png")) for r in rows)
            if miss:
                print(f"UYARI [{split}]: {miss}/{len(rows)} görüntüde SAM 2 maskesi yok; bunlarda xBD poligonu kullanılacak.")

    def __len__(self):
        return self.n if self.train else len(self.grid)

    def _raw(self, i, rng, y0=0, x0=0):
        """Depodan kırpma. rng çağrılarının sırası cache'siz yolla aynıdır."""
        r, c = self.rows[i], self.crop
        p = os.path.join(self.cache, r["stem"])
        if not os.path.exists(p + ".blk.npy"):
            cache_image(r, self.prep, self.cache)
        blk = np.load(p + ".blk.npy", mmap_mode="r")
        H, W = blk.shape[0] * B, blk.shape[1] * B
        if rng is not None:
            hot = np.load(p + ".dmg.npy", mmap_mode="r")
            if len(hot) and rng.random() < 0.5:
                y, x = divmod(int(hot[int(rng.integers(len(hot)))]), W)
                y0 = int(np.clip(y - rng.integers(0, c), 0, H - c))
                x0 = int(np.clip(x - rng.integers(0, c), 0, W - c))
            else:
                y0, x0 = int(rng.integers(0, H - c + 1)), int(rng.integers(0, W - c + 1))
        arrs = [_read_blocks(blk, y0, x0, c)]
        if self.soft_dir:
            q = os.path.join(self.soft_dir, r["stem"])
            if not os.path.exists(q + ".blk.npy"):
                _save_npy(q + ".blk.npy", _to_blocks(self._soft(r, _read_blocks(blk, 0, 0, H)[..., 7])))
            arrs.append(_read_blocks(np.load(q + ".blk.npy", mmap_mode="r"), y0, x0, c))
        aug = np.zeros((2, 4), np.float32)  # [öncesi/sonrası] x [parlaklık-kontrast var mı, c, b, bulanıklık çekirdeği]
        if rng is not None:
            arrs = _geometric(arrs, rng)
            for t in aug:
                if rng.random() < 0.5:
                    t[:3] = 1, rng.uniform(0.8, 1.2), rng.uniform(-0.2, 0.2) * 255
                if rng.random() < 0.2:
                    t[3] = int(rng.choice([3, 5]))
        out = {"raw": torch.from_numpy(np.ascontiguousarray(arrs[0])), "aug": torch.from_numpy(aug)}
        if self.soft_dir:
            out["soft"] = torch.from_numpy(np.ascontiguousarray(arrs[1]))
        return out

    def _soft(self, r, dmg):
        """Öğretmen eşik olasılıkları, H x W x (K-1) uint8; bina olasılığı da üretilmişse son kanal odur."""
        sp = os.path.join(self.soft_dir, f"{r['stem']}.npy")
        if os.path.exists(sp):
            bp = os.path.join(self.soft_dir, f"{r['stem']}_bld.png")  # make_soft_labels.py --bld: öğretmenin bina olasılığı
            v = np.load(sp)
            soft = np.zeros((*dmg.shape, len(v) + os.path.exists(bp)), np.uint8)
            soft[(dmg >= 1) & (dmg < 255), :len(v)] = v.T
            if soft.shape[2] > len(v):
                soft[..., -1] = cv2.imread(bp, cv2.IMREAD_GRAYSCALE)
            return soft
        return np.load(os.path.join(self.soft_dir, f"{r['stem']}.npz"))["thr"].transpose(1, 2, 0)

    def _generator(self):
        """İşçi başına tek üreteç; tohumu DataLoader'dan (dolayısıyla --seed'den) gelir."""
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            self._rng = np.random.default_rng(info.seed if info else torch.initial_seed())
        return self._rng

    def _load(self, i):
        r = self.rows[i]
        pre = _read_rgb(os.path.join(r["img_dir"], f"{r['stem']}_pre_disaster.png"))
        post = _read_rgb(os.path.join(r["img_dir"], f"{r['stem']}_post_disaster.png"))
        suf = "_sam2" if self.masks == "sam2" else ""
        mdir = os.path.join(self.prep, "masks")
        bp, dp = os.path.join(mdir, f"{r['stem']}_bld{suf}.png"), os.path.join(mdir, f"{r['stem']}_dmg{suf}.png")
        if suf and not os.path.exists(bp):
            self.sam2_missing += 1
            bp, dp = os.path.join(mdir, f"{r['stem']}_bld.png"), os.path.join(mdir, f"{r['stem']}_dmg.png")
        bld = cv2.imread(bp, cv2.IMREAD_GRAYSCALE)
        dmg = cv2.imread(dp, cv2.IMREAD_GRAYSCALE)
        soft = None
        if self.soft_dir:
            soft = self._soft(r, dmg)
        return pre, post, bld, dmg, soft

    def __getitem__(self, idx):
        rng = self._generator() if self.train else None
        if self.train:
            i = int(rng.choice(len(self.rows), p=self.p))
        else:
            i, y0, x0 = self.grid[idx]
        if self.cache:
            return self._raw(i, rng) if self.train else self._raw(i, None, y0, x0)
        pre, post, bld, dmg, soft = self._load(i)
        H, W = bld.shape
        c = self.crop
        if self.train:
            ys, xs = np.nonzero((dmg >= 2) & (dmg < 255))
            if len(ys) and rng.random() < 0.5:  # hasarlı bir pikseli içeren kırpma
                j = int(rng.integers(len(ys)))
                y0 = int(np.clip(ys[j] - rng.integers(0, c), 0, H - c))
                x0 = int(np.clip(xs[j] - rng.integers(0, c), 0, W - c))
            else:
                y0, x0 = int(rng.integers(0, H - c + 1)), int(rng.integers(0, W - c + 1))
        sl = (slice(y0, y0 + c), slice(x0, x0 + c))
        arrs = [pre[sl], post[sl], bld[sl], dmg[sl]] + ([soft[sl]] if soft is not None else [])
        if self.train:
            arrs = _geometric(arrs, rng)
            arrs[0], arrs[1] = _photometric(arrs[0], rng), _photometric(arrs[1], rng)
        pre_c, post_c, bld_c, dmg_c = arrs[:4]
        dmg4 = dmg_c.astype(np.int64)  # 0..3, 255
        valid = (dmg_c >= 1) & (dmg_c < 255)
        y = np.where(valid, dmg_c.astype(np.int64) - 1, 0)
        out = {
            "pre": _norm(pre_c), "post": _norm(post_c),
            "bld": torch.from_numpy(bld_c.astype(np.int64)),
            "dmg4": torch.from_numpy(dmg4), "y": torch.from_numpy(y),
            "dmask": torch.from_numpy(valid.astype(np.float32)),
        }
        if soft is not None:
            out["teacher"] = torch.from_numpy(arrs[4].transpose(2, 0, 1).astype(np.float32) / 255.0)
        return out


class OEMBuildings(Dataset):
    """OpenEarthMap 'building' sınıfı (öğretmen UNet'inin 1. aşaması, Hertel vd. Bölüm 3.1).
    Beklenen yapı: <oem>/<bölge>/images/*.tif, <oem>/<bölge>/labels/*.tif, <oem>/train.txt, val.txt.
    building_id: OEM etiketlerinde 'building' sınıfının değeri (OEM belgelerinde 8; kendi kopyanızda doğrulayın)."""

    def __init__(self, root: str, split: str = "train", crop: int = 256, building_id: int = 8,
                 samples_per_epoch: int | None = None):
        import tifffile  # noqa: F401

        lst = os.path.join(root, f"{split}.txt")
        names = set(open(lst).read().split()) if os.path.exists(lst) else None
        self.items = []
        for lp in sorted(glob.glob(os.path.join(root, "*", "labels", "*.tif"))):
            name = os.path.basename(lp)
            if names is not None and name not in names:
                continue
            ip = lp.replace(f"{os.sep}labels{os.sep}", f"{os.sep}images{os.sep}")
            if os.path.exists(ip):
                self.items.append((ip, lp))
        if not self.items:
            raise ValueError(f"OEM'de görüntü bulunamadı: {root} ({split})")
        self.crop, self.bid, self.train = crop, building_id, split == "train"
        self.n = samples_per_epoch or len(self.items) * 2

    def __len__(self):
        return self.n if self.train else len(self.items)

    def __getitem__(self, idx):
        import tifffile

        rng = np.random.default_rng()
        ip, lp = self.items[int(rng.integers(len(self.items))) if self.train else idx]
        img = tifffile.imread(ip)
        if img.ndim == 3 and img.shape[0] in (3, 4) and img.shape[-1] not in (3, 4):
            img = img.transpose(1, 2, 0)
        img = img[..., :3].astype(np.uint8)
        lab = (tifffile.imread(lp) == self.bid).astype(np.uint8)
        c = self.crop
        H, W = lab.shape
        if H < c or W < c:
            img = np.pad(img, ((0, max(0, c - H)), (0, max(0, c - W)), (0, 0)))
            lab = np.pad(lab, ((0, max(0, c - H)), (0, max(0, c - W))))
            H, W = lab.shape
        if self.train:
            y0, x0 = int(rng.integers(0, H - c + 1)), int(rng.integers(0, W - c + 1))
        else:
            y0, x0 = (H - c) // 2, (W - c) // 2
        img, lab = img[y0:y0 + c, x0:x0 + c], lab[y0:y0 + c, x0:x0 + c]
        if self.train:
            img, lab = _geometric([img, lab], rng)
            img = _photometric(img, rng)
        return {"img": _norm(img), "bld": torch.from_numpy(lab.astype(np.int64))}
