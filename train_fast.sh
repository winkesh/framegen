#!/bin/bash
# train_fast.sh: the full ckpt_game recipe for faster net designs, one after another, then score each on the held-out
# AAA clips. A design is width:act:depth (act leaky = fused by TensorRT; depth = body convs per block, 6 now).
# Same stages and flags as the current model: Vimeo 100 ep -> X4K+Valorant 30 ep -> games 20 ep.
#   nohup ./train_fast.sh 1.0:leaky:6 0.75:leaky:4 > train_fast.log 2>&1 < /dev/null &
cd ~/framegen
PY=venv/bin/python
FLOOR=$(grep -oP "blend baseline \K[\d.]+" prep_games.log)
for D in "$@"; do
  IFS=: read -r W ACT DEPTH <<< "$D"
  T="w${W}_${ACT}_d${DEPTH}"
  NET="--width $W --act $ACT --depth $DEPTH"
  echo "== $T  start $(date)"
  $PY train.py data/vimeo_triplet $NET --ckpt "ckpt_$T" --chunk 100 --total 100 > "train_$T.log" 2>&1 \
    || { echo "TRAIN_FAILED $T"; continue; }
  $PY finetune.py $NET --init "ckpt_$T/best.pt" --out "ckpt_hr_$T" > "finetune_$T.log" 2>&1 \
    || { echo "FINETUNE_HR_FAILED $T"; continue; }
  $PY finetune.py $NET --init "ckpt_hr_$T/best.pt" --out "ckpt_game_$T" --games --test game_val \
    --floor "$FLOOR" --lr 5e-5 --total 20 --chunk 20 > "finetune_game_$T.log" 2>&1 \
    || { echo "FINETUNE_GAME_FAILED $T"; continue; }
  $PY eval_scales.py "ckpt_game_$T/best.pt" --scales 0.25 2>&1 | grep -v Warn
  echo "== $T  done $(date)"
done
echo ALL_DONE
