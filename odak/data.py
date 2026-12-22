"""Veri yükleyiciler: xBD karoları (öğrenci + öğretmen hasar aşaması) ve OpenEarthMap binaları (öğretmen bölütleme aşaması)."""
from __future__ import annotations

import csv
import glob
import os

import cv2
import numpy as np
import torch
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


class XBDTiles(Dataset):
    """prepare_xbd.py çıktısından 256x256 karolar.

    train=True : rastgele kırpma; yıkık/hasarlı içeren görüntüler ve bölgeler aşırı örneklenir.
    train=False: çakışmasız ızgara karolar (doğrulama).
    masks='poly' (xBD poligonları) | 'sam2' (sam2_masks.py çıktısı; yoksa poligona düşer).
    soft_dir: make_soft_labels.py çıktısı (öğretmen eşik olasılıkları) — KD için. .npz (tam görüntü) ya da
              .npy (--sparse: yalnızca geçerli bina pikselleri).
    cache: verilirse görüntüler bir kez açılıp .npy olarak saklanır; kırpmalar diskten doğrudan okunur.
    """

    def __init__(self, prep: str, split: str, masks: str = "poly", crop: int = 256, train: bool = True,
                 soft_dir: str | None = None, samples_per_epoch: int | None = None, oversample: bool = True,
                 disasters: list[str] | None = None, cache: str | None = None):
        rows = [r for r in csv.DictReader(open(os.path.join(prep, "index.csv"))) if r["split"] == split]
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
        self.p = w / w.sum() if oversample else np.full(len(rows), 1 / len(rows))
        self.grid = [(i, y, x) for i in range(len(rows)) for y in range(0, 1024, crop) for x in range(0, 1024, crop)]
        self.sam2_missing = 0
        if masks == "sam2":
            miss = sum(not os.path.exists(os.path.join(prep, "masks", f"{r['stem']}_bld_sam2.png")) for r in rows)
            if miss:
                print(f"UYARI [{split}]: {miss}/{len(rows)} görüntüde SAM 2 maskesi yok; bunlarda xBD poligonu kullanılacak.")

    def __len__(self):
        return self.n if self.train else len(self.grid)

    def _images(self, r):
        rd = lambda s: _read_rgb(os.path.join(r["img_dir"], f"{r['stem']}_{s}_disaster.png"))
        if not self.cache:
            return rd("pre"), rd("post")
        p = os.path.join(self.cache, f"{r['stem']}.npy")
        if not os.path.exists(p):
            tmp = f"{p}.{os.getpid()}.tmp"
            with open(tmp, "wb") as f:
                np.save(f, np.concatenate([rd("pre"), rd("post")], 2))
            os.replace(tmp, p)
        a = np.load(p, mmap_mode="r")
        return a[..., :3], a[..., 3:]

    def _generator(self):
        """İşçi başına tek üreteç; tohumu DataLoader'dan (dolayısıyla --seed'den) gelir."""
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            self._rng = np.random.default_rng(info.seed if info else torch.initial_seed())
        return self._rng

    def _load(self, i):
        r = self.rows[i]
        pre, post = self._images(r)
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
            sp = os.path.join(self.soft_dir, f"{r['stem']}.npy")
            if os.path.exists(sp):
                soft = np.zeros((*dmg.shape, 2), np.uint8)
                soft[(dmg >= 1) & (dmg <= 3)] = np.load(sp).T
            else:
                z = np.load(os.path.join(self.soft_dir, f"{r['stem']}.npz"))
                soft = z["thr"].transpose(1, 2, 0)  # H,W,2 uint8
        return pre, post, bld, dmg, soft

    def __getitem__(self, idx):
        rng = self._generator() if self.train else None
        if self.train:
            i = int(rng.choice(len(self.rows), p=self.p))
        else:
            i, y0, x0 = self.grid[idx]
        pre, post, bld, dmg, soft = self._load(i)
        H, W = bld.shape
        c = self.crop
        if self.train:
            ys, xs = np.nonzero((dmg == 2) | (dmg == 3))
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
        valid = (dmg_c >= 1) & (dmg_c <= 3)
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
