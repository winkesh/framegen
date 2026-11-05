#!/bin/bash
# train_small.sh: the full ckpt_game recipe for narrower nets, one width after another, then score each on the
# held-out AAA clips. Same stages and flags as the current model: Vimeo 100 ep -> X4K+Valorant 30 ep -> games 20 ep.
#   nohup ./train_small.sh 0.5 0.75 > train_small.log 2>&1 < /dev/null &
cd ~/framegen
PY=venv/bin/python
FLOOR=$(grep -oP "blend baseline \K[\d.]+" prep_games.log)
for W in "$@"; do
  echo "== width $W  start $(date)"
  $PY train.py data/vimeo_triplet --width "$W" --ckpt "ckpt_w$W" --chunk 100 --total 100 > "train_w$W.log" 2>&1 \
    || { echo "TRAIN_FAILED width $W"; continue; }
  $PY finetune.py --width "$W" --init "ckpt_w$W/best.pt" --out "ckpt_hr_w$W" > "finetune_w$W.log" 2>&1 \
    || { echo "FINETUNE_HR_FAILED width $W"; continue; }
  $PY finetune.py --width "$W" --init "ckpt_hr_w$W/best.pt" --out "ckpt_game_w$W" --games --test game_val \
    --floor "$FLOOR" --lr 5e-5 --total 20 --chunk 20 > "finetune_game_w$W.log" 2>&1 \
    || { echo "FINETUNE_GAME_FAILED width $W"; continue; }
  $PY eval_scales.py "ckpt_game_w$W/best.pt" --width "$W" --scales 0.25 0.125 2>&1 | grep -v Warn
  echo "== width $W  done $(date)"
done
echo ALL_DONE
