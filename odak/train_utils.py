"""Ortak eğitim döngüsü — Hertel vd. Tablo 3 hiperparametreleri varsayılan:
Adam(1e-3, β=(0.9,0.999)), ReduceLROnPlateau(×0.5, sabır 5), en fazla 50 epoch, erken durdurma 10, batch 16, seed 11."""
from __future__ import annotations

import csv
import json
import os
import random
import time

import numpy as np
import torch

from .inference import pick_device


def seed_all(seed: int = 11) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def add_common_args(ap):
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10, help="Erken durdurma (epoch)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--steps-per-epoch", type=int, default=500, help="Epoch başına eğitim adımı")
    ap.add_argument("--max-val-batches", type=int, default=200)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True, help="Çıktı klasörü, ör. runs/student_full")
    return ap


def _to(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def fit(model, params, train_loader, val_loader, train_step, val_step, args, save_fn):
    """train_step(model, batch) -> (loss, dict); val_step(model, batch) -> dict(loss=..., + birikimler).
    val sonuçlarını 'finalize' fonksiyonu özetler (val_step.finalize(acc) -> dict, 'score' anahtarı)."""
    device = args.device or pick_device()
    model.to(device)
    opt = torch.optim.Adam(params, lr=args.lr, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "config.json"), "w"), indent=2, ensure_ascii=False)
    log_path = os.path.join(args.out, "log.csv")
    best, bad, header = float("inf"), 0, None
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr, n = {}, 0
        for i, batch in enumerate(train_loader):
            if i >= args.steps_per_epoch:
                break
            batch = _to(batch, device)
            loss, parts = train_step(model, batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            for k, v in {"loss": loss.item(), **parts}.items():
                tr[k] = tr.get(k, 0.0) + v
            n += 1
        tr = {f"train_{k}": v / max(n, 1) for k, v in tr.items()}
        model.eval()
        acc = {}
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                if i >= args.max_val_batches:
                    break
                val_step(model, _to(batch, device), acc)
        va = val_step.finalize(acc)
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
        if va["val_loss"] < best:
            best, bad = va["val_loss"], 0
            save_fn(os.path.join(args.out, "best.pt"))
        else:
            bad += 1
            if bad >= args.patience:
                print(f"Erken durdurma: {args.patience} epoch boyunca doğrulama kaybı iyileşmedi.")
                break
    return os.path.join(args.out, "best.pt")
