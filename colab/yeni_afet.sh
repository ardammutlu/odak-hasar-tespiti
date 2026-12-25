#!/bin/bash
# Yeni bir afette haritayı ne iyileştirir? 9. hücreden sonra çalıştırılır; yarıda kalırsa aynı komut sürdürür (bitmiş dosyalar atlanır).
#   1. bina tabloları (saha bildirimi, field_reports.py)   2. etiketsiz uyarlama (odak/adapt.py)
#   3. daha çok afetle eğitim (prepare_folds.py, kat.sh)   4. eşleştirilmiş karşılaştırma (fold_stats.py)
#   bash colab/yeni_afet.sh 11 22 33
set -o pipefail
cd "$(dirname "$0")/.." || exit 1
D=${D:-/content/drive/MyDrive/ODAK}; EBD=${EBD:-/content/ebd}; P4=${P4:-/content/prep4}; XBD=${XBD:-/content/xbd}
S=("$@"); [ ${#S[@]} -eq 0 ] && S=(11 22 33)
R=$D/results_v2; B=$R/buildings; U=$R/uyum; Y=$R/yeni; mkdir -p "$B" "$U" "$Y"
yap() { [ -f "$1.TAMAM" ] || { python "${@:2}" --out "$1" --views --amp && touch "$1.TAMAM"; }; }  # çıktı, betik ve seçenekleri

for s in "${S[@]}"; do M=$D/runs_v2/seed$s/m1_ce/best.pt
  yap "$B/val_$s.npz"  evaluate_buildings.py --model "$M" --seed $s --prep $P4 --split val || exit 1
  yap "$B/test_$s.npz" evaluate_buildings.py --model "$M" --seed $s --prep $P4 || exit 1
  yap "$B/ebd_$s.npz"  evaluate_buildings.py --model "$M" --seed $s --prep $EBD/prep4 --per-event 300 || exit 1
  yap "$U/bina_$s.npz" evaluate_buildings.py --model "$M" --seed $s --prep $EBD/prep4 --per-event 300 --adapt 0.5 || exit 1
  yap "$U/a0.5_$s.npz" evaluate_full.py --model "$M" --seed $s --prep $EBD/prep4 --per-event 300 --prior $D/prior.json --adapt 0.5 || exit 1
  yap "$U/test_$s.npz" evaluate_full.py --model "$M" --seed $s --prep $P4 --prior $D/prior.json --adapt 0.5 || exit 1
done
python field_reports.py --tables "$B" --prior $D/prior.json --roads data/roads --out "$R/field_reports.json" || exit 1
python field_choice.py --tables "$B" --prior $D/prior.json --out "$R/field_choice.json" || exit 1
bash colab/kat.sh "${S[@]}" || exit 1

fs() { local ad=$1; shift; python fold_stats.py --seeds "${S[@]}" --out "$Y/$ad.json" "$@"; }  # afet ortalaması ya da (--havuz) bütün pikseller
G="$D/results_v2_unseen/seed{t}/m1_ce.npz"; T="$R/seed{t}/m1_ce.npz"; KA="$D/kat/A/results_v2/seed{t}"; KB="$D/kat/B/results_v2/seed{t}"
KP=(--prior $D/prior.json --prior-sonra "$D/kat/A/prior.json" "$D/kat/B/prior.json"); LD=(--haric hurricane-laura hurricane-delta)
fs uyum_piksel --once "$G" --sonra "$U/a0.5_{t}.npz"
fs uyum_bina --once "$B/ebd_{t}.npz" --sonra "$U/bina_{t}.npz" --prior $D/prior.json
fs uyum_xbd --havuz --once "$T" --sonra "$U/test_{t}.npz"
fs kat_piksel --once "$G" --sonra "$KA/yeni_piksel.npz" "$KB/yeni_piksel.npz"
fs kat_piksel_haric --once "$G" --sonra "$KA/yeni_piksel.npz" "$KB/yeni_piksel.npz" "${LD[@]}"
fs kat_bina --once "$B/ebd_{t}.npz" --sonra "$KA/yeni_bina.npz" "$KB/yeni_bina.npz" "${KP[@]}"
fs kat_bina_haric --once "$B/ebd_{t}.npz" --sonra "$KA/yeni_bina.npz" "$KB/yeni_bina.npz" "${KP[@]}" "${LD[@]}"
fs ikisi_piksel --once "$G" --sonra "$KA/uyum_piksel.npz" "$KB/uyum_piksel.npz"
fs ikisi_bina --once "$B/ebd_{t}.npz" --sonra "$KA/uyum_bina.npz" "$KB/uyum_bina.npz" "${KP[@]}"
for i in A B; do fs kat_${i}_xbd --havuz --once "$T" --sonra "$D/kat/$i/results_v2/seed{t}/m1_ce.npz"; done
