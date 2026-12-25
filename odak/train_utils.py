"""Ortak eğitim döngüsü — Hertel vd. Tablo 3 hiperparametreleri varsayılan:
Adam(1e-3, β=(0.9,0.999)), ReduceLROnPlateau(×0.5, sabır 5), en fazla 50 epoch, erken durdurma 10, batch 16, seed 11.
--sched cos --opt adamw --ema 0.999: ısınmalı kosinüs öğrenme oranı, AdamW ve ağırlıkların üstel ortalaması.
Bu kipte doğrulama ve kayıt ortalama ağırlıklarla yapılır, erken durdurma yoktur ve son ağırlıklar kullanılır."""
from __future__ import annotations

import csv
import json
import math
import os
import random
import shutil
import time

import numpy as np
import torch

from .data import to_device
from .inference import pick_device


def seed_all(seed: int = 11) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def forward(args, model, *x):
    """İleri geçiş; --amp ile CUDA'da yarı duyarlık. Kayıplar her zaman float32 hesaplanır."""
    if not getattr(args, "amp", False):
        return model(*x)
    with torch.autocast("cuda", dtype=torch.float16):
        out = model(*x)
    return tuple(o.float() for o in out)


# ------------------------------------------------------------------ kesintiden devam (Colab)
def _state_slots(d):
    return [os.path.join(d, f"state_{i}.pt") for i in (0, 1)]


def recipe(args) -> dict:
    """Sonucu değiştiren ayarlar. Farklı ayarla yazılmış bir kayıttan devam edilmez."""
    r = {"lr": args.lr, "batch": args.batch, "steps": args.steps_per_epoch, "select": "hasar"
         if getattr(args, "stage", "") in ("det", "bayes") else "toplam"}
    if args.sched == "cos":  # toplam epoch sayısı öğrenme oranı eğrisini belirler
        r |= {"sched": "cos", "epochs": args.epochs}
    off = {"opt": "adam", "model": "fast", "enc_lr": 1.0, "aug": "temel", "kd_form": "karisim", "kd_weight": 1.0, "classes": 3}
    for k in ("opt", "ema", "clip", "enc_lr", "model", "scratch", "aug", "dmg_dice", "kd_form", "kd_weight", "kd_bld", "classes"):
        v = getattr(args, k, None)
        if v and v != off.get(k):  # yalnızca varsayılandan farklıysa
            r[k] = v
    return r


def load_state(dirs, want: dict):
    """Klasörlerdeki en yeni sağlam durum dosyası. İki yuva dönüşümlü yazıldığı için yarım kalan bir
    kopya öncekini bozmaz. Ayarları 'want' ile aynı olmayan kayıtlar atlanır."""
    best = None
    for d in filter(None, dirs):
        for p in _state_slots(d):
            if os.path.exists(p) and os.path.getsize(p) > 0:
                try:
                    s = torch.load(p, map_location="cpu", weights_only=False)
                except Exception:  # yarım kalmış dosya
                    continue
                if s.get("recipe") != want:
                    print(f"Eski ayarla yapılmış kayıt atlandı: {p} (epoch {s['epoch']})", flush=True)
                    continue
                if best is None or s["epoch"] > best[0]["epoch"]:
                    best = (s, d)
    return best


def mirror(src, dst, names):
    if dst:
        os.makedirs(dst, exist_ok=True)
        for n in names:
            if os.path.exists(os.path.join(src, n)):
                shutil.copyfile(os.path.join(src, n), os.path.join(dst, n))


def add_common_args(ap):
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10, help="Erken durdurma (epoch)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--opt", choices=["adam", "adamw"], default="adam", help="adamw: ağırlık sönümü 0.01")
    ap.add_argument("--sched", choices=["plateau", "cos"], default="plateau")
    ap.add_argument("--warmup", type=int, default=300, help="cos: ısınma adımı")
    ap.add_argument("--ema", type=float, default=0.0, help="Ağırlıkların üstel ortalaması (ör. 0.999); 0 = kapalı")
    ap.add_argument("--enc-lr", type=float, default=1.0, help="Önceden eğitilmiş kodlayıcının öğrenme oranı çarpanı (ör. 0.25)")
    ap.add_argument("--clip", type=float, default=0.0, help="Gradyan normu sınırı; 0 = kapalı")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--steps-per-epoch", type=int, default=500, help="Epoch başına eğitim adımı")
    ap.add_argument("--max-val-batches", type=int, default=200)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--device", default=None)
    ap.add_argument("--amp", action="store_true", help="CUDA'da karma duyarlık")
    ap.add_argument("--cache", default=None, help="Açılmış görüntüler için yerel klasör (hız)")
    ap.add_argument("--mirror", default=None, help="Çıktının kopyalanacağı kalıcı klasör (ör. Google Drive)")
    ap.add_argument("--mirror-min", type=float, default=10, help="Kopyalama aralığı (dakika)")
    ap.add_argument("--resume", action="store_true", help="Varsa kayıtlı durumdan devam et")
    ap.add_argument("--out", required=True, help="Çıktı klasörü, ör. runs/student_full")
    return ap


class Ema:
    """Ağırlıkların üstel ortalaması. swap() ortalama ağırlıkları modele koyar, ikinci çağrı geri alır."""

    def __init__(self, model, decay):
        self.d, self.n = decay, 0
        self.m = {k: v for k, v in model.state_dict().items() if v.is_floating_point()}  # modelin kendi tensörleri
        self.e = {k: v.detach().clone() for k, v in self.m.items()}

    @torch.no_grad()
    def update(self):
        self.n += 1
        k = min(self.d, (1 + self.n) / (10 + self.n))
        torch._foreach_lerp_(list(self.e.values()), list(self.m.values()), 1 - k)

    @torch.no_grad()
    def swap(self):
        for k, v in self.m.items():
            t = v.clone()
            v.copy_(self.e[k])
            self.e[k].copy_(t)


def make_opt(args, model, params):
    params = [p for p in params if p.requires_grad]
    if args.opt == "adam":
        return torch.optim.Adam(params, lr=args.lr, betas=(0.9, 0.999))
    enc = {id(p) for p in model.encoder.parameters()} if args.enc_lr != 1 and hasattr(model, "encoder") else set()
    groups = [{"params": g, "lr": args.lr * (args.enc_lr if e else 1.0), "weight_decay": 1e-2 if w else 0.0}
              for e in (False, True) for w in (True, False)
              if (g := [p for p in params if (id(p) in enc) == e and (p.ndim > 1) == w])]
    return torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.999))


def fit(model, params, train_loader, val_loader, train_step, val_step, args, save_fn):
    """train_step(model, batch) -> (loss, dict); val_step(model, batch) -> dict(loss=..., + birikimler).
    val sonuçlarını 'finalize' fonksiyonu özetler (val_step.finalize(acc) -> dict, 'score' anahtarı)."""
    device = args.device or pick_device()
    model.to(device)
    params = [p for p in params if p.requires_grad]
    opt = make_opt(args, model, params)
    cos = args.sched == "cos"
    if cos:
        total = args.epochs * args.steps_per_epoch
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup)
                                                  * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))
    else:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "config.json"), "w"), indent=2, ensure_ascii=False)
    log_path = os.path.join(args.out, "log.csv")
    best, bad, header, start = float("inf"), 0, None, 1
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    log = "log.csv"
    ema = Ema(model, args.ema) if args.ema else None
    if args.resume:
        found = load_state([args.out, args.mirror], recipe(args))
        if found:
            st, src = found
            if src != args.out:
                mirror(src, args.out, ["best.pt"])
            with open(log_path, "w") as f:
                f.write(st["log"])
            # best.pt bu durumla aynı ana ait olmalı: en iyi ağırlıklar durum dosyasının içindedir
            with open(os.path.join(args.out, "best.pt"), "wb") as f:
                f.write(st["best_pt"])
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            scaler.load_state_dict(st["scaler"])
            if ema:
                ema.n = st["ema_n"]
                for k, v in st["ema"].items():
                    ema.e[k].copy_(v)
            best, bad, header, start = st["best"], st["bad"], st["header"], st["epoch"] + 1
            seed_all(args.seed * 1000 + start)  # devamda da tekrarlanabilir, ama ilk epoch'ları yinelemeyen akış
            print(f"Devam: epoch {start} (kaynak: {src})", flush=True)
    last_mirror = time.time()
    for ep in range(start, args.epochs + 1):
        if bad >= args.patience and not cos:
            break
        t0 = time.time()
        model.train()
        tr, n = {}, 0
        for i, batch in enumerate(train_loader):
            if i >= args.steps_per_epoch:
                break
            batch = to_device(batch, device)
            loss, parts = train_step(model, batch)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if args.clip:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, args.clip)
            scaler.step(opt)
            scaler.update()
            if cos:
                sched.step()
            if ema:
                ema.update()
            for k, v in {"loss": loss.item(), **parts}.items():
                tr[k] = tr.get(k, 0.0) + v
            n += 1
        tr = {f"train_{k}": v / max(n, 1) for k, v in tr.items()}
        model.eval()
        if ema:
            ema.swap()  # doğrulama ve kayıt ortalama ağırlıklarla
        acc = {}
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                if i >= args.max_val_batches:
                    break
                val_step(model, to_device(batch, device), acc)
        va = val_step.finalize(acc)
        if not cos:
            sched.step(va["val_loss"])
        row = {"epoch": ep, **tr, **va, "lr": opt.param_groups[0]["lr"], "sec": round(time.time() - t0, 1)}
        if header is None:
            header = list(row)
            with open(log_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=header).writeheader()
        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=header, extrasaction="ignore").writerow(row)
        print(" · ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        save_fn(os.path.join(args.out, "last.pt"))
        if cos or va["val_loss"] < best:  # kosinüste durak seçilmez: eğitim sonundaki ortalama ağırlıklar kullanılır
            best, bad = va["val_loss"], 0
            save_fn(os.path.join(args.out, "best.pt"))
        else:
            bad += 1
        if ema:
            ema.swap()
        if args.resume or args.mirror:
            torch.save({"epoch": ep, **({"ema": ema.e, "ema_n": ema.n} if ema else {}), "recipe": recipe(args), "best": best, "bad": bad, "header": header, "model": model.state_dict(),
                        "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                        "log": open(log_path).read(),
                        "best_pt": open(os.path.join(args.out, "best.pt"), "rb").read()}, _state_slots(args.out)[ep % 2])
            if args.mirror and time.time() - last_mirror > 60 * args.mirror_min:
                mirror(args.out, args.mirror, [f"state_{ep % 2}.pt", log])
                last_mirror = time.time()
        if bad >= args.patience and not cos:
            print(f"Erken durdurma: {args.patience} epoch boyunca doğrulama kaybı iyileşmedi.")
            break
    # Bitti: önce sonuçlar, en son DONE. Durum dosyaları boşaltılır (Drive kotası).
    open(os.path.join(args.out, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    mirror(args.out, args.mirror, ["config.json", log, "best.pt", "DONE"])
    for d in filter(None, [args.out, args.mirror]):
        for p in _state_slots(d):
            if os.path.exists(p):
                open(p, "wb").close()
    return os.path.join(args.out, "best.pt")
