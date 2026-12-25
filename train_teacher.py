"""Öğretmen (BayeSiamMTL yeniden kurulumu) eğitimi — Hertel vd. (2025) Tablo 2'deki aşamalar.

  1) seg   : Deterministik UNet bina bölütlemesi. Makale: OpenEarthMap (--oem). Yoksa --seg-data xbd
             (xBD afet öncesi ayak izleri) — bu bir sapmadır, makalede belirtin.
  2) det   : Deney 1 — UNet dondurulur, deterministik fark kod çözücü xBD'de eğitilir.
  3) bayes : Deney 3 — kod çözücü MOPED (δ=0.5) ile Bayesyen'e (Flipout) çevrilir, çok görevli ince ayar
             (CE + KL/batch). --no-moped ile Deney 2'ye benzer rastgele başlatma.

Örnek:
  python train_teacher.py --stage seg   --seg-data oem --oem /veri/OpenEarthMap --out runs/teacher_seg
  python train_teacher.py --stage det   --init runs/teacher_seg/best.pt  --out runs/teacher_det
  python train_teacher.py --stage bayes --init runs/teacher_det/best.pt  --out runs/teacher_bayes
Güncellenmiş öğretmen (önerimiz, CORAL + SAM 2): --head coral --masks sam2 (det ve bayes aşamalarında).
"""
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from odak.checkpoint import load_model, save_model
from odak.data import OEMBuildings, XBDTiles
from odak.inference import to_class_probs
from odak.losses import building_loss, ce4_loss, coral_loss
from odak.metrics import confusion4, scores_from_confusion
from odak.teacher import BayeSiamTeacher
from odak.train_utils import add_common_args, fit, forward, seed_all

def seg_only(m):
    return lambda x: (m.unet.seg(m.unet.enc(x)),)


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--stage", choices=["seg", "det", "bayes"], required=True)
    ap.add_argument("--prep", default="data/xbd_prep")
    ap.add_argument("--masks", choices=["poly", "sam2"], default="poly")
    ap.add_argument("--head", choices=["ce4", "coral"], default="ce4")
    ap.add_argument("--classes", type=int, choices=[3, 4], default=3, help="prepare_xbd.py --classes ile aynı olmalı")
    ap.add_argument("--seg-data", choices=["oem", "xbd"], default="oem")
    ap.add_argument("--oem", default=None)
    ap.add_argument("--oem-building-id", type=int, default=8)
    ap.add_argument("--init", default=None, help="Önceki aşamanın kontrol noktası")
    ap.add_argument("--no-moped", action="store_true")
    ap.add_argument("--moped-delta", type=float, default=0.5)
    ap.add_argument("--kl-weight", type=float, default=None,
                    help="ELBO'da KL katsayısı. Varsayılan 1/N (N = eğitim görüntüsü × 16 karo; minibatch ELBO). "
                         "BayesianTorch örneğindeki 1/batch KL'yi baskın yapar.")
    ap.add_argument("--finetune-unet", action="store_true", help="bayes aşamasında UNet'i de güncelle (çok görevli)")
    ap.add_argument("--disasters", nargs="*", default=None)
    args = ap.parse_args()
    seed_all(args.seed)
    K = args.classes

    # ------------------------------------------------------------------ model
    if args.init:
        model, meta = load_model(args.init)
        assert meta["arch"] == "teacher" and meta.get("classes", 3) == K, "--init aynı sınıf sayısıyla eğitilmiş bir öğretmen olmalı"
        if meta.get("head") != args.head and args.stage == "det":
            # bölütleme aşamasından gelindiyse kod çözücüyü istenen başlıkla yeniden kur
            new = BayeSiamTeacher(tuple(meta["ch"]), args.head, K)
            new.unet.load_state_dict(model.unet.state_dict())
            model = new
    else:
        if args.stage != "seg":
            raise SystemExit("det/bayes aşamaları için --init gerekli")
        model = BayeSiamTeacher(head=args.head, classes=K)
    meta = {"arch": "teacher", "head": args.head, "ch": list(model.unet.ch), "bayesian": False,
            "stage": args.stage, "masks": args.masks, "classes": K}

    if args.stage == "bayes":
        model.make_bayesian(moped=not args.no_moped, delta=args.moped_delta)
        meta["bayesian"] = True
        meta["moped"] = not args.no_moped



    def save(path):
        save_model(path, model, meta)


    # ------------------------------------------------------------------ aşama: seg
    if args.stage == "seg":
        if args.seg_data == "oem":
            if not args.oem:
                raise SystemExit("--oem yolu gerekli (ya da --seg-data xbd)")
            tr = OEMBuildings(args.oem, "train", building_id=args.oem_building_id, samples_per_epoch=args.steps_per_epoch * args.batch)
            va = OEMBuildings(args.oem, "val", building_id=args.oem_building_id)
            key_img = "img"
        else:
            tr = XBDTiles(args.prep, "train", args.masks, samples_per_epoch=args.steps_per_epoch * args.batch, disasters=args.disasters, cache=args.cache)
            va = XBDTiles(args.prep, "val", args.masks, train=False, disasters=args.disasters, cache=args.cache)
            key_img = "pre"
        params = list(model.unet.parameters())

        def train_step(m, b):
            loss = building_loss(forward(args, seg_only(m), b[key_img])[0], b["bld"])
            return loss, {}

        def val_step(m, b, acc):
            logit = forward(args, seg_only(m), b[key_img])[0]
            acc["loss"] = acc.get("loss", 0) + building_loss(logit, b["bld"]).item()
            acc["n"] = acc.get("n", 0) + 1
            p = (torch.sigmoid(logit[:, 0]) > 0.5)
            t = b["bld"] > 0
            acc["tp"] = acc.get("tp", 0) + (p & t).sum().item()
            acc["fp"] = acc.get("fp", 0) + (p & ~t).sum().item()
            acc["fn"] = acc.get("fn", 0) + (~p & t).sum().item()

        def fin(acc):
            f1 = 2 * acc["tp"] / max(2 * acc["tp"] + acc["fp"] + acc["fn"], 1)
            return {"val_loss": acc["loss"] / max(acc["n"], 1), "val_f1_building": 100 * f1}

    # ------------------------------------------------------------------ aşamalar: det / bayes
    else:
        tr = XBDTiles(args.prep, "train", args.masks, samples_per_epoch=args.steps_per_epoch * args.batch, disasters=args.disasters, cache=args.cache)
        va = XBDTiles(args.prep, "val", args.masks, train=False, disasters=args.disasters, cache=args.cache)
        if args.stage == "det" or not args.finetune_unet:
            for p in model.unet.parameters():
                p.requires_grad_(False)
        params = [p for p in model.parameters() if p.requires_grad]
        kl_w = args.kl_weight if args.kl_weight is not None else 1.0 / (len(tr.rows) * 16)
        meta["kl_weight"] = kl_w
        if args.stage == "bayes":
            print(f"KL katsayısı = {kl_w:.3g}")

        def dmg_loss(d, b):
            return ce4_loss(d, b["dmg4"]) if args.head == "ce4" else coral_loss(d, b["y"], b["dmask"])

        def train_step(m, b):
            if not args.finetune_unet or args.stage == "det":
                m.unet.eval()  # dondurulmuş UNet'in BatchNorm istatistikleri sabit kalsın
            seg, d = forward(args, m, b["pre"], b["post"])
            loss = dmg_loss(d, b)
            parts = {"dmg": loss.item()}
            if args.stage == "bayes":
                kl = m.kl()
                loss = loss + kl_w * kl
                parts["kl"] = kl.item()
                if args.finetune_unet:
                    bl = building_loss(seg, b["bld"])
                    loss = loss + bl
                    parts["bld"] = bl.item()
            return loss, parts

        def val_step(m, b, acc):
            seg, d = forward(args, m, b["pre"], b["post"])  # Bayesyen ise tek örnek (hızlı doğrulama)
            vl = dmg_loss(d, b)
            if args.stage == "bayes":  # yalnızca günlüğe; seçim ölçütü 2. aşamayla aynı (hasar kaybı)
                acc["bld"] = acc.get("bld", 0) + building_loss(seg, b["bld"]).item()
            acc["loss"] = acc.get("loss", 0) + vl.item()
            acc["n"] = acc.get("n", 0) + 1
            pred = torch.where(torch.sigmoid(seg[:, 0]) > 0.5, to_class_probs(d, K).argmax(1) + 1, 0)
            acc["cm"] = acc.get("cm", 0) + confusion4(b["dmg4"].cpu().numpy(), pred.cpu().numpy(), K + 1)

        def fin(acc):
            s = scores_from_confusion(acc["cm"])
            out = {"val_loss": acc["loss"] / max(acc["n"], 1), "val_f1_weighted": s["f1_weighted"],
                   "val_f1_macro": s["f1_macro"], "val_f1_loc": s["f1_loc"]}
            if "bld" in acc:
                out["val_bld"] = acc["bld"] / max(acc["n"], 1)
            return out

    val_step.finalize = fin
    tl = DataLoader(tr, batch_size=args.batch, num_workers=args.workers, pin_memory=torch.cuda.is_available(), shuffle=False, drop_last=True,
                    persistent_workers=args.workers > 0)
    vl = DataLoader(va, batch_size=args.batch, num_workers=args.workers, pin_memory=torch.cuda.is_available(), shuffle=False)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"Aşama={args.stage} · parametre={n_par / 1e6:.2f} M · eğitilen={sum(p.numel() for p in params) / 1e6:.2f} M · "
          f"eğitim örn/epoch={args.steps_per_epoch * args.batch} · doğrulama karo={len(va)}")
    best = fit(model, params, tl, vl, train_step, val_step, args, save)
    print("En iyi model:", best)


if __name__ == "__main__":  # macOS/Windows DataLoader işçileri (spawn) için gerekli
    main()
