#!/bin/bash
# Daha çok afetle eğitim (prepare_folds.py): A ve B katı yan yana. Drive'a yazılır; yarıda kalırsa aynı komut sürdürür.
#   bash colab/kat.sh 11 22 33
set -o pipefail
cd "$(dirname "$0")/.."
D=${D:-/content/drive/MyDrive/ODAK}; K=${K:-/content/kat}
[ -f $K/B/kat.json ] || python prepare_folds.py --ebd /content/ebd --prep /content/prep4 --cache /content/work/cache4 --out $K || exit 1
kosu() {  # kat tohum
  local R=$D/kat/$1 O=$D/kat/$1/results_v2/seed$2 M=$D/kat/$1/runs_v2/seed$2/m1_ce/best.pt
  [ -f $O/KAT_BITTI ] && return 0
  mkdir -p $R $O; [ -f $R/recipe.json ] || cp $D/recipe.json $R/
  python run_v2.py --seed $2 --store $R --prep4 $K/$1/prep --work $K/$1/work --targets /content/xbd/test/targets --only m1_ce --workers 4 || return 1
  python evaluate_buildings.py --model $M --out $O/yeni_bina.npz --prep $K/$1/yeni --views --amp --seed $2 || return 1   # eğitimde olmayan 6 afet
  python evaluate_full.py --model $M --out $O/yeni_piksel.npz --prep $K/$1/yeni --views --amp --seed $2 --prior $R/prior.json || return 1
  python evaluate_buildings.py --model $M --out $O/uyum_bina.npz --prep $K/$1/yeni --views --amp --seed $2 --adapt 0.5 || return 1   # aynı afetler, etiketsiz uyarlamayla
  python evaluate_full.py --model $M --out $O/uyum_piksel.npz --prep $K/$1/yeni --views --amp --seed $2 --prior $R/prior.json --adapt 0.5 || return 1
  python evaluate_buildings.py --model $M --out $O/xbd_bina.npz --prep $K/$1/prep --views --amp --seed $2 || return 1
  touch $O/KAT_BITTI
}
for s in "$@"; do
  for k in A B; do kosu $k $s 2>&1 | sed -u "s/^/[$k $s] /" & done
  wait
done
echo "KAT BİTTİ: $*"
