#!/bin/bash
# train_cut.sh: teach a trained model not to ghost at scene cuts. Fine-tunes it on the game recipe's data with a share
# of samples turned into cuts (finetune.py --cuts; target: the first frame unchanged), part of them from the same video
# (--same, like cutscene cuts), then scores it on the held-out AAA clips (normal quality) and on cuts made from the
# laptop's clips (cut_eval.py), next to the starting model.
#   nohup ./train_cut.sh 0.75:leaky:4 0.1 0.5 [tag] > train_cut.log 2>&1 < /dev/null &
cd ~/framegen
PY=venv/bin/python
FLOOR=$(grep -oP "blend baseline \K[\d.]+" prep_games.log)
IFS=: read -r W ACT DEPTH <<< "$1"
CUTS=${2:-0.1}
SAME=${3:-0}
T="w${W}_${ACT}_d${DEPTH}$4"
echo "== $T cuts $CUTS same $SAME  start $(date)"
$PY finetune.py --width "$W" --act "$ACT" --depth "$DEPTH" --init "ckpt_game_w${W}_${ACT}_d${DEPTH}/best.pt" --out "ckpt_cut_$T" \
  --games --test game_val --floor "$FLOOR" --lr 5e-5 --total 10 --chunk 10 --cuts "$CUTS" --same "$SAME" > "finetune_cut_$T.log" 2>&1 \
  || { echo "FINETUNE_CUT_FAILED $T"; tail -5 "finetune_cut_$T.log"; exit 1; }
grep -E "^epoch" "finetune_cut_$T.log"
$PY eval_scales.py "ckpt_cut_$T/best.pt" --scales 0.25 2>&1 | grep -v Warn
$PY cut_eval.py "ckpt_cut_w${W}_${ACT}_d${DEPTH}/best.pt" "ckpt_cut_$T/best.pt" 2>&1 | grep ckpt
echo "== done $(date)"
