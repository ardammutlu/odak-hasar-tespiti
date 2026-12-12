#!/usr/bin/env bash
# Teslim bütçesi (Apple M2, ~5-6 saat): 5 afetlik xBD alt kümesi, kısaltılmış epoch'lar.
# Makalede "Deney düzeni"ne bu değerleri yazın. SAM 2 kurulu olmadığı için koşul 4 çalıştırılmıyor.
set -euo pipefail
PY=.venv/bin/python
W="--workers 6 --batch 16 --max-val-batches 20"
EV="--max-images 80 --stride 256"  # öğretmenin 100 MC maliyeti yüzünden çakışmasız karo
ts(){ echo "[$(date +%H:%M)] $*"; }

ts "1/8 öğretmen seg";   $PY train_teacher.py --stage seg --seg-data xbd --epochs 10 --steps-per-epoch 200 --patience 10 $W --out runs/teacher_seg
ts "2/8 öğretmen det";   $PY train_teacher.py --stage det --init runs/teacher_seg/best.pt --epochs 10 --steps-per-epoch 200 --patience 10 $W --out runs/teacher_det
ts "3/8 öğretmen bayes"; $PY train_teacher.py --stage bayes --init runs/teacher_det/best.pt --finetune-unet --epochs 8 --steps-per-epoch 200 --patience 10 $W --out runs/teacher_bayes
ts "4/8 yumuşak etiketler (T=30)"; $PY make_soft_labels.py --teacher runs/teacher_bayes/best.pt --T 30 --out data/soft/teacher
ts "5/8 öğrenci 1 baseline";  $PY train.py --head ce                          --epochs 15 --steps-per-epoch 300 --patience 15 $W --out runs/s1_baseline
ts "6/8 öğrenci 2 KD+CE";     $PY train.py --head ce    --soft data/soft/teacher --epochs 15 --steps-per-epoch 300 --patience 15 $W --out runs/s2_kd_ce
ts "7/8 öğrenci 3 KD+CORAL";  $PY train.py --head coral --soft data/soft/teacher --epochs 15 --steps-per-epoch 300 --patience 15 $W --out runs/s3_kd_coral
ts "8/8 değerlendirme"
$PY evaluate.py --model runs/s1_baseline/best.pt --tag s1_baseline --T 10 $EV --ablation-row 1
$PY evaluate.py --model runs/s2_kd_ce/best.pt    --tag s2_kd_ce    --T 10 $EV --ablation-row 2
$PY evaluate.py --model runs/s3_kd_coral/best.pt --tag s3_kd_coral --T 10 $EV --ablation-row 3 --comparison-col proposed --t-sweep 1 2 5 10 20
$PY evaluate.py --model runs/teacher_bayes/best.pt --tag teacher --T 100 --batched $EV --comparison-col reproduced
mkdir -p checkpoints
cp runs/teacher_bayes/best.pt checkpoints/teacher.pt
for r in s1_baseline s2_kd_ce s3_kd_coral; do cp runs/$r/best.pt checkpoints/$r.pt; done
cp runs/s3_kd_coral/best.pt checkpoints/student.pt
$PY export_onnx.py --ckpt checkpoints/student.pt
$PY plots.py --runs runs/teacher_det runs/teacher_bayes runs/s1_baseline runs/s3_kd_coral \
  --evals results/eval_teacher.json results/eval_s1_baseline.json results/eval_s2_kd_ce.json results/eval_s3_kd_coral.json
ts "BİTTİ"
