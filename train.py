"""Öğrenci (Siyam Fast-SCNN + MC Dropout) eğitimi ve ablasyon koşulları (2209-A Bölüm 2.3.5).

  1. Baseline (KD'siz)         : --head ce
  2. KD + CrossEntropy         : --head ce    --soft data/soft/teacher
  3. KD + CORAL                 : --head coral --soft data/soft/teacher
  4. CORAL (KD yok)            : --head coral

Kayıp: L = L_bina(BCE+Dice) + [α·L_gerçek + (1−α)·T²·L_distill]  (KD yoksa yalnızca L_gerçek)
Örnek:
  python train.py --out runs/student_full --head coral --soft data/soft/teacher
"""
import argparse

import torch
from torch.utils.data import DataLoader

from odak.checkpoint import save_model
from odak.data import XBDTiles
from odak.inference import to_class_probs
from odak.losses import building_loss, student_damage_loss
from odak.metrics import confusion4, scores_from_confusion
from odak.model import SiameseFastSCNN, count_gmacs, count_params
from odak.train_utils import add_common_args, fit, forward, seed_all

def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--prep", default="data/xbd_prep")
    ap.add_argument("--masks", choices=["poly", "sam2"], default="poly")
    ap.add_argument("--head", choices=["coral", "ce"], default="coral")
    ap.add_argument("--soft", default=None, help="make_soft_labels.py çıktı klasörü (KD için)")
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--T", type=float, default=4.0, help="KD sıcaklığı")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--bld-weight", type=float, default=1.0)
    ap.add_argument("--disasters", nargs="*", default=None)
    args = ap.parse_args()
    seed_all(args.seed)

    model = SiameseFastSCNN(dropout=args.dropout, head=args.head)
    meta = {"arch": "student", "head": args.head, "dropout": args.dropout, "kd": bool(args.soft),
            "masks": args.masks, "alpha": args.alpha, "T": args.T}
    print(f"Öğrenci: {count_params(model) / 1e6:.2f} M parametre · {count_gmacs(model):.2f} GMAC/geçiş · "
          f"baş={args.head} · KD={'açık' if args.soft else 'kapalı'} · maske={args.masks}")

    tr = XBDTiles(args.prep, "train", args.masks, soft_dir=args.soft,
                  samples_per_epoch=args.steps_per_epoch * args.batch, disasters=args.disasters, cache=args.cache)
    va = XBDTiles(args.prep, "val", "poly", train=False, disasters=args.disasters, cache=args.cache)  # doğrulama: her zaman xBD poligonları


    def train_step(m, b):
        seg, d = forward(args, m, b["pre"], b["post"])
        lb = building_loss(seg, b["bld"])
        ld, parts = student_damage_loss(d, b["y"], b["dmask"], b.get("teacher"), args.alpha, args.T)
        return args.bld_weight * lb + ld, {"bld": lb.item(), **parts}


    def val_step(m, b, acc):
        seg, d = forward(args, m, b["pre"], b["post"])  # eval modu: dropout kapalı (tek deterministik geçiş)
        lb = building_loss(seg, b["bld"])
        ld, _ = student_damage_loss(d, b["y"], b["dmask"])
        acc["loss"] = acc.get("loss", 0) + (lb + ld).item()
        acc["n"] = acc.get("n", 0) + 1
        pred = torch.where(torch.sigmoid(seg[:, 0]) > 0.5, to_class_probs(d).argmax(1) + 1, 0)
        acc["cm"] = acc.get("cm", 0) + confusion4(b["dmg4"].cpu().numpy(), pred.cpu().numpy())


    def fin(acc):
        s = scores_from_confusion(acc["cm"])
        return {"val_loss": acc["loss"] / max(acc["n"], 1), "val_f1_weighted": s["f1_weighted"],
                "val_f1_macro": s["f1_macro"], "val_f1_loc": s["f1_loc"]}


    val_step.finalize = fin
    tl = DataLoader(tr, batch_size=args.batch, num_workers=args.workers, pin_memory=torch.cuda.is_available(), drop_last=True, persistent_workers=args.workers > 0)
    vl = DataLoader(va, batch_size=args.batch, num_workers=args.workers, pin_memory=torch.cuda.is_available())
    best = fit(model, model.parameters(), tl, vl, train_step, val_step, args,
               lambda p: save_model(p, model, meta))
    if tr.sam2_missing:
        print(f"UYARI: {tr.sam2_missing} kez SAM 2 maskesi bulunamadı, poligon kullanıldı.")
    print("En iyi model:", best)


if __name__ == "__main__":  # macOS/Windows DataLoader işçileri (spawn) için gerekli
    main()
