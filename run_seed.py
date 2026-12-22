"""Bir tohumun bütün deneylerini sırayla çalıştırır: öğretmen (3 aşama) -> yumuşak etiketler -> 4 öğrenci ->
tam test. Her adım kalıcı klasöre (--store, Colab'da Google Drive) yazılır; oturum kapanırsa aynı komut
kaldığı yerden devam eder.

  python run_seed.py --seed 11 --store /content/drive/MyDrive/ODAK
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import torch

from odak.data import build_cache

# (epoch, adım/epoch). Erken durdurma sabrı 'pat'. Seçimler doğrulama setiyle yapılır, test yalnızca en sonda.
PRESETS = {
    "full": {"seg": 20, "det": 20, "bayes": 15, "student": 30, "steps": 500, "pat": 10, "val": 10 ** 6,
             "Tsoft": 30, "Tteach": 100, "T": 10, "batch": 16},
    "smoke": {"seg": 1, "det": 1, "bayes": 1, "student": 2, "steps": 2, "pat": 10, "val": 2,
              "Tsoft": 2, "Tteach": 2, "T": 2, "batch": 4},
}
BAYES_LR = 1e-4  # 3. aşama eğitilmiş öğretmene ince ayardır; 1e-3 hasar başarısını düşürüyordu
STUDENTS = {"s1_baseline": ("ce", False), "s2_kd_ce": ("ce", True), "s4_coral": ("coral", False),
            "s3_kd_coral": ("coral", True)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--store", required=True, help="Kalıcı klasör")
    ap.add_argument("--work", default="work", help="Hızlı yerel klasör")
    ap.add_argument("--prep", default="data/xbd_prep")
    ap.add_argument("--preset", choices=PRESETS, default="full")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    c = PRESETS[a.preset]
    name = f"seed{a.seed}"
    W, S = os.path.join(a.work, name), os.path.join(a.store, "runs", name)
    R = os.path.join(a.store, "results", name)
    soft = os.path.join(a.work, name, "soft")
    amp = ["--amp"] if torch.cuda.is_available() else []
    t_all = time.time()

    def sh(title, *cmd):
        print(f"\n=== [{time.strftime('%H:%M')}] tohum {a.seed} · {title}", flush=True)
        t = time.time()
        subprocess.run([sys.executable, *map(str, cmd)], check=True)
        print(f"=== {title}: {(time.time() - t) / 60:.1f} dk", flush=True)

    def best(run):
        return os.path.join(W, run, "best.pt")

    def train(title, run, script, epochs, *extra):
        w, s = os.path.join(W, run), os.path.join(S, run)
        if os.path.exists(os.path.join(s, "DONE")):
            os.makedirs(w, exist_ok=True)
            shutil.copyfile(os.path.join(s, "best.pt"), best(run))
            print(f"✓ {title} (hazır)", flush=True)
            return
        sh(title, script, "--prep", a.prep, "--seed", a.seed, "--out", w, "--mirror", s, "--resume",
           "--cache", os.path.join(a.work, "cache"), "--epochs", epochs, "--steps-per-epoch", c["steps"],
           "--patience", c["pat"], "--batch", c["batch"], "--max-val-batches", c["val"], "--workers", a.workers,
           *amp, *extra)

    cfg = os.path.join(S, "teacher_bayes", "config.json")
    if os.path.exists(cfg) and json.load(open(cfg))["lr"] != BAYES_LR:
        sys.exit(f"Bu tohumun 3. aşaması eski ayarla bitirilmiş. {S} içindeki teacher_bayes, soft ve s1-s4 "
                 f"klasörleri ile {R} klasörünün adını değiştirip yeniden çalıştırın.")
    students_left = [r for r in STUDENTS if not os.path.exists(os.path.join(S, r, "DONE"))]
    if students_left or not os.path.exists(os.path.join(S, "teacher_bayes", "DONE")):
        build_cache(a.prep, os.path.join(a.work, "cache"))
    train("öğretmen 1/3: bina", "teacher_seg", "train_teacher.py", c["seg"], "--stage", "seg", "--seg-data", "xbd")
    train("öğretmen 2/3: hasar", "teacher_det", "train_teacher.py", c["det"], "--stage", "det",
          "--init", best("teacher_seg"))
    train("öğretmen 3/3: Bayesyen", "teacher_bayes", "train_teacher.py", c["bayes"], "--stage", "bayes",
          "--finetune-unet", "--lr", BAYES_LR, "--init", best("teacher_det"))

    kd_left = [r for r, (_, kd) in STUDENTS.items() if kd and not os.path.exists(os.path.join(S, r, "DONE"))]
    if kd_left and not os.path.exists(os.path.join(soft, "DONE")):
        sh("yumuşak etiketler", "make_soft_labels.py", "--teacher", best("teacher_bayes"), "--prep", a.prep,
           "--out", soft, "--T", c["Tsoft"], "--sparse", "--mirror", os.path.join(S, "soft"), "--seed", a.seed, *amp)
    for run, (head, kd) in STUDENTS.items():
        train(f"öğrenci {run}", run, "train.py", c["student"], "--head", head, *(["--soft", soft] if kd else []))

    for run in [*STUDENTS, "teacher_bayes"]:
        tag, T = ("teacher", c["Tteach"]) if run == "teacher_bayes" else (run, c["T"])
        out = os.path.join(R, tag + ".npz")
        if os.path.exists(out + ".DONE"):
            print(f"✓ test {tag} (hazır)", flush=True)
            continue
        sh(f"tam test: {tag}", "evaluate_full.py", "--model", best(run), "--out", out, "--prep", a.prep, "--T", T,
           "--seed", a.seed, *amp)
        open(out + ".DONE", "w").write("ok")
    shutil.rmtree(soft, ignore_errors=True)
    print(f"\nTOHUM {a.seed} BİTTİ · bu oturumda {(time.time() - t_all) / 3600:.1f} saat")


if __name__ == "__main__":
    main()
