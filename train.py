"""Öğrenci eğitimi ve ablasyon koşulları (2209-A Bölüm 2.3.5).

Ağ (--model): fast = Siyam Fast-SCNN (sıfırdan) · mobilenet_v2 = önceden eğitilmiş hafif öğrenci · convnext_tiny = güçlü öğretmen ·
fc_siam_conc, tinycd = yayımlanmış iki küçük ağ, karşılaştırma için (odak/baselines.py; yalnızca --head ce).

  1. Baseline (KD'siz)         : --head ce
  2. KD + CrossEntropy         : --head ce    --soft data/soft/teacher
  3. KD + CORAL                 : --head coral --soft data/soft/teacher
  4. CORAL (KD yok)            : --head coral

Kayıp: L = L_bina(BCE+Dice) + [α·L_gerçek + (1−α)·T²·L_distill]  (KD yoksa yalnızca L_gerçek)
--kd-form ek: L = L_bina + L_gerçek + λ·T²·L_distill + w·L_distill,bina (yumuşak etiketler --bld ile üretilmiş olmalı)
Örnek:
  python train.py --out runs/student_full --head coral --soft data/soft/teacher
  python train.py --out runs/m1 --model mobilenet_v2 --head ce --opt adamw --sched cos --ema 0.999 --lr 2e-3 --enc-lr 0.25 --clip 10
"""
import argparse

import torch
from torch.utils.data import DataLoader

from odak.baselines import BASELINES
from odak.checkpoint import save_model
from odak.data import XBDTiles, strong_aug
from odak.inference import to_class_probs
from odak.losses import building_loss, damage_dice, distill_building, student_damage_loss
from odak.metrics import confusion4, scores_from_confusion
from odak.model import BACKBONES, SiameseFastSCNN, SiamesePretrained, count_gmacs, count_params
from odak.train_utils import add_common_args, fit, forward, seed_all

def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--prep", default="data/xbd_prep")
    ap.add_argument("--masks", choices=["poly", "sam2"], default="poly")
    ap.add_argument("--model", choices=["fast", *BACKBONES, *BASELINES], default="fast")
    ap.add_argument("--scratch", action="store_true", help="Önceden eğitilmiş kodlayıcıyı rastgele başlat (ablasyon)")
    ap.add_argument("--aug", choices=["temel", "guclu"], default="temel")
    ap.add_argument("--dmg-dice", action="store_true", help="Hasar kaybına Dice terimi ekle")
    ap.add_argument("--kd-form", choices=["karisim", "ek"], default="karisim")
    ap.add_argument("--kd-weight", type=float, default=1.0, help="ek biçimde hasar KD ağırlığı (λ)")
    ap.add_argument("--kd-bld", type=float, default=0.0, help="ek biçimde bina KD ağırlığı (w)")
    ap.add_argument("--head", choices=["coral", "ce"], default="coral")
    ap.add_argument("--classes", type=int, choices=[3, 4], default=3, help="prepare_xbd.py --classes ile aynı olmalı")
    ap.add_argument("--soft", default=None, help="make_soft_labels.py çıktı klasörü (KD için)")
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--T", type=float, default=4.0, help="KD sıcaklığı")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--bld-weight", type=float, default=1.0)
    ap.add_argument("--disasters", nargs="*", default=None)
    args = ap.parse_args()
    seed_all(args.seed)
    K = args.classes
    if args.model in BASELINES and args.head != "ce":
        ap.error("karşılaştırma ağları yalnızca --head ce ile eğitilir")

    if args.model == "fast":
        model = SiameseFastSCNN(args.dropout, K, args.head)
    elif args.model in BASELINES:
        model = BASELINES[args.model](K, args.dropout, pretrained=not args.scratch)
    else:
        model = SiamesePretrained(args.model, args.dropout, K, args.head, pretrained=not args.scratch)
    meta = {"arch": "student", "head": args.head, "dropout": args.dropout, "kd": bool(args.soft),
            "masks": args.masks, "alpha": args.alpha, "T": args.T, "net": args.model, "kd_form": args.kd_form,
            "classes": K}
    print(f"Öğrenci: {count_params(model) / 1e6:.2f} M parametre · {count_gmacs(model):.2f} GMAC/geçiş · "
          f"baş={args.head} · KD={'açık' if args.soft else 'kapalı'} · maske={args.masks}")

    tr = XBDTiles(args.prep, "train", args.masks, soft_dir=args.soft,
                  samples_per_epoch=args.steps_per_epoch * args.batch, disasters=args.disasters, cache=args.cache)
    va = XBDTiles(args.prep, "val", "poly", train=False, disasters=args.disasters, cache=args.cache)  # doğrulama: her zaman xBD poligonları


    ek = args.kd_form == "ek"


    def train_step(m, b):
        if args.aug == "guclu":
            b = strong_aug(b)
        seg, d = forward(args, m, b["pre"], b["post"])
        lb = building_loss(seg, b["bld"])
        q = b.get("teacher")
        ld, parts = student_damage_loss(d, b["y"], b["dmask"], q if q is None else q[:, :K - 1], args.alpha, args.T,
                                        args.kd_weight if ek else None, args.head == "coral")
        loss = args.bld_weight * lb + ld
        if args.dmg_dice:
            loss = loss + damage_dice(d, b["y"], b["dmask"], args.head == "coral")
        if ek and args.kd_bld and q is not None:
            kb = distill_building(seg, q[:, K - 1])
            loss, parts["kd_bld"] = loss + args.kd_bld * kb, kb.item()
        return loss, {"bld": lb.item(), **parts}


    def val_step(m, b, acc):
        seg, d = forward(args, m, b["pre"], b["post"])  # eval modu: dropout kapalı (tek deterministik geçiş)
        lb = building_loss(seg, b["bld"])
        ld, _ = student_damage_loss(d, b["y"], b["dmask"], coral=args.head == "coral")
        acc["loss"] = acc.get("loss", 0) + (lb + ld).item()
        acc["n"] = acc.get("n", 0) + 1
        pred = torch.where(torch.sigmoid(seg[:, 0]) > 0.5, to_class_probs(d, K).argmax(1) + 1, 0)
        acc["cm"] = acc.get("cm", 0) + confusion4(b["dmg4"].cpu().numpy(), pred.cpu().numpy(), K + 1)


    def fin(acc):
        s = scores_from_confusion(acc["cm"])
        return {"val_loss": acc["loss"] / max(acc["n"], 1), "val_f1_weighted": s["f1_weighted"],
                "val_f1_macro": s["f1_macro"], "val_f1_loc": s["f1_loc"]}


    val_step.finalize = fin
    tl = DataLoader(tr, batch_size=args.batch, num_workers=args.workers, pin_memory=torch.cuda.is_available(), drop_last=True, persistent_workers=args.workers > 0)
    # cos: doğrulama yalnızca izleme içindir, büyük batch ile kısalır; plateau: durağı seçen kayıp değişmesin diye batch aynı kalır
    vl = DataLoader(va, batch_size=args.batch * (4 if args.sched == "cos" else 1), num_workers=args.workers, pin_memory=torch.cuda.is_available())
    best = fit(model, model.parameters(), tl, vl, train_step, val_step, args,
               lambda p: save_model(p, model, meta))
    if tr.sam2_missing:
        print(f"UYARI: {tr.sam2_missing} kez SAM 2 maskesi bulunamadı, poligon kullanıldı.")
    print("En iyi model:", best)


if __name__ == "__main__":  # macOS/Windows DataLoader işçileri (spawn) için gerekli
    main()
