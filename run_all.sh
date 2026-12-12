#!/usr/bin/env bash
# Tüm deney hattı: öğretmen -> yumuşak etiketler -> 4 ablasyon öğrencisi -> değerlendirme -> grafikler.
# Kullanım:  bash run_all.sh            (varsayılanlar)
#            EPOCHS=15 STEPS=300 bash run_all.sh   (kısa bütçe)
# Önce: python prepare_xbd.py --xbd <xBD klasörü> [--disasters ...] [--max-per-disaster N]
# SAM 2 maskeleri (koşul 4 için): python sam2_masks.py --splits train val
set -euo pipefail
PY=${PY:-python}
EPOCHS=${EPOCHS:-50}; STEPS=${STEPS:-500}; BATCH=${BATCH:-16}; WORKERS=${WORKERS:-4}
SEG_DATA=${SEG_DATA:-oem}; OEM=${OEM:-}        # OEM yoksa SEG_DATA=xbd
T_TEACHER=${T_TEACHER:-100}; T_STUDENT=${T_STUDENT:-10}
C="--epochs $EPOCHS --steps-per-epoch $STEPS --batch $BATCH --workers $WORKERS"

# 1) Öğretmen (Hertel vd. Tablo 2, Deney 1 -> 3)
if [ "$SEG_DATA" = "oem" ]; then SEGARGS="--seg-data oem --oem $OEM"; else SEGARGS="--seg-data xbd"; fi
$PY train_teacher.py --stage seg $SEGARGS $C --out runs/teacher_seg
$PY train_teacher.py --stage det   --init runs/teacher_seg/best.pt $C --out runs/teacher_det
$PY train_teacher.py --stage bayes --init runs/teacher_det/best.pt --finetune-unet $C --out runs/teacher_bayes

# 2) Öğretmen değerlendirmesi (tekrar = "Bizim tekrarladığımız sonuç") + yumuşak etiketler
$PY evaluate.py --model runs/teacher_bayes/best.pt --tag teacher --T $T_TEACHER --batched --comparison-col reproduced
$PY make_soft_labels.py --teacher runs/teacher_bayes/best.pt --T $T_TEACHER --out data/soft/teacher

# 3) Ablasyon öğrencileri
$PY train.py --head ce                                            $C --out runs/s1_baseline
$PY train.py --head ce    --soft data/soft/teacher                $C --out runs/s2_kd_ce
$PY train.py --head coral --soft data/soft/teacher                $C --out runs/s3_kd_coral
$PY train.py --head coral --soft data/soft/teacher --masks sam2   $C --out runs/s4_full

# 4) Değerlendirme (tam sistem = "Geliştirilmiş yöntemin sonucu"), MC taraması
$PY evaluate.py --model runs/s1_baseline/best.pt --tag s1_baseline --T $T_STUDENT --ablation-row 1
$PY evaluate.py --model runs/s2_kd_ce/best.pt    --tag s2_kd_ce    --T $T_STUDENT --ablation-row 2
$PY evaluate.py --model runs/s3_kd_coral/best.pt --tag s3_kd_coral --T $T_STUDENT --ablation-row 3
$PY evaluate.py --model runs/s4_full/best.pt     --tag s4_full     --T $T_STUDENT --ablation-row 4 \
                --comparison-col proposed --t-sweep 1 2 5 10 20

# 5) Prototip ve grafikler
mkdir -p checkpoints
cp runs/teacher_bayes/best.pt checkpoints/teacher.pt
for r in s1_baseline s2_kd_ce s3_kd_coral s4_full; do cp runs/$r/best.pt checkpoints/$r.pt; done
cp runs/s4_full/best.pt checkpoints/student.pt
$PY export_onnx.py --ckpt checkpoints/student.pt
$PY plots.py --runs runs/teacher_det runs/teacher_bayes runs/s1_baseline runs/s4_full \
             --evals results/eval_teacher.json results/eval_s1_baseline.json results/eval_s2_kd_ce.json \
                     results/eval_s3_kd_coral.json results/eval_s4_full.json
echo "Bitti. Tablolar: results/results.json · Grafikler: results/figures/"
