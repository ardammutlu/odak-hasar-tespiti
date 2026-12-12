"""Model kaydetme/yükleme. Kontrol noktası: {"meta": {...}, "model": state_dict}.

meta örnekleri:
  {"arch": "student", "head": "coral"|"ce", "dropout": 0.1}
  {"arch": "teacher", "head": "ce4"|"coral", "ch": [16,32,64,128,192], "bayesian": true}
"""
from __future__ import annotations

import os

import torch

from .model import SiameseFastSCNN
from .teacher import BayeSiamTeacher


def build(meta: dict):
    if meta.get("arch", "student") == "teacher":
        m = BayeSiamTeacher(tuple(meta.get("ch", (16, 32, 64, 128, 192))), meta.get("head", "ce4"))
        if meta.get("bayesian"):
            m.make_bayesian(moped=False)
        return m
    return SiameseFastSCNN(dropout=meta.get("dropout", 0.1), head=meta.get("head", "coral"))


def save_model(path: str, model, meta: dict, **extra) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"meta": meta, "model": model.state_dict(), **extra}, path)


def load_model(path: str | None, device: str = "cpu", default_dropout: float = 0.1):
    """Dönüş: (model.eval(), meta). meta["trained"] ağırlık yüklenip yüklenmediğini söyler."""
    if not path or not os.path.exists(path):
        meta = {"arch": "student", "head": "coral", "dropout": default_dropout, "trained": False}
        return build(meta).to(device).eval(), meta
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "meta" in ck:
        meta, state = dict(ck["meta"]), ck["model"]
    else:  # eski biçim: düz state_dict -> CORAL öğrenci
        meta, state = {"arch": "student", "head": "coral", "dropout": default_dropout}, ck
    model = build(meta)
    model.load_state_dict(state)
    meta["trained"] = True
    return model.to(device).eval(), meta
