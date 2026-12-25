"""Model kaydetme/yükleme. Kontrol noktası: {"meta": {...}, "model": state_dict}.

meta örnekleri:
  {"arch": "student", "head": "coral"|"ce", "dropout": 0.1}
  {"arch": "student", "net": "mobilenet_v2"|"convnext_tiny", "head": "ce", "dropout": 0.1, "classes": 3|4}
  {"arch": "student", "net": "fc_siam_conc"|"tinycd", "head": "ce", ...}  karşılaştırma ağları (odak/baselines.py)
  {"arch": "teacher", "head": "ce4"|"coral", "ch": [16,32,64,128,192], "bayesian": true, "classes": 3|4}
"""
from __future__ import annotations

import os

import torch

from .baselines import BASELINES
from .model import MergeDamaged, SiameseFastSCNN, SiamesePretrained
from .teacher import BayeSiamTeacher


def build(meta: dict):
    if meta.get("arch", "student") == "teacher":
        m = BayeSiamTeacher(tuple(meta.get("ch", (16, 32, 64, 128, 192))), meta.get("head", "ce4"), meta.get("classes", 3))
        if meta.get("bayesian"):
            m.make_bayesian(moped=False)
        return m
    if meta.get("net") in BASELINES:
        return BASELINES[meta["net"]](meta.get("classes", 3), meta.get("dropout", 0.1), pretrained=False)
    if meta.get("net", "fast") != "fast":  # ağırlıklar kayıttan gelir, ImageNet dosyası indirilmez
        return SiamesePretrained(meta["net"], meta.get("dropout", 0.1), meta.get("classes", 3), meta.get("head", "ce"), pretrained=False)
    return SiameseFastSCNN(meta.get("dropout", 0.1), meta.get("classes", 3), meta.get("head", "coral"))


def save_model(path: str, model, meta: dict, **extra) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"meta": meta, "model": model.state_dict(), **extra}, path)


class Ensemble(torch.nn.Module):
    """Aynı mimarinin farklı tohumlarla eğitilmiş ağları. MC geçişleri ağlara sırayla dağıtılır (odak/inference.py, student_pass):
    toplam geçiş sayısı ve hesap yükü tek ağdaki gibidir, yalnızca saklanan parametre sayısı artar."""

    def __init__(self, members):
        super().__init__()
        self.members, self.num_classes = torch.nn.ModuleList(members), members[0].num_classes


def load_model(path, device: str = "cpu", default_dropout: float = 0.1, merge: bool = False):
    """Dönüş: (model.eval(), meta). meta["trained"] ağırlık yüklenip yüklenmediğini söyler.
    path: dosya yolu ya da yolların listesi (birden çoksa Ensemble döner).
    merge: dört dereceyle eğitilmiş model üç sınıflı arayüzle döner (uygulama, telefon sayfası)."""
    if isinstance(path, (list, tuple)):
        ms = [load_model(p, device, default_dropout, merge) for p in path]
        if len(ms) == 1:
            return ms[0]
        assert len({q.get("classes", 3) for _, q in ms}) == 1, "ağların sınıf sayısı farklı"
        return Ensemble([m for m, _ in ms]).eval(), {**ms[0][1], "trained": all(q["trained"] for _, q in ms), "members": len(ms)}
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
    if merge and meta.get("classes", 3) == 4:
        model, meta["classes"], meta["merged"] = MergeDamaged(model), 3, True
    return model.to(device).eval(), meta
