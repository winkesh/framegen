#!/bin/bash
# run_game_ft.sh: wait for training videos -> prep frames -> fine-tune on games -> score old vs new on held-out sets
cd ~/framegen
until grep -q FETCH_DONE data/yt_train_fetch.log; do sleep 30; done
venv/bin/python prep_games.py > prep_games.log 2>&1 || { echo PREP_FAILED >> prep_games.log; exit 1; }
FLOOR=$(grep -oP "blend baseline \K[\d.]+" prep_games.log)
venv/bin/python finetune.py --init ckpt_hr/best.pt --out ckpt_game --games --test game_val --floor "$FLOOR" \
  --lr 5e-5 --total 20 --chunk 20 > finetune_game.log 2>&1 || echo FINETUNE_FAILED >> finetune_game.log
for ck in ckpt_hr/best.pt ckpt_game/best.pt; do
  test -f "$ck" || continue
  echo "== $ck" >> game_ft_eval.log
  venv/bin/python aaa_eval.py aaa_scan_paths.log "$ck" 2>&1 | grep -v Warn | tail -4 >> game_ft_eval.log
  venv/bin/python aaa_eval.py yt_scan2.log "$ck" 1e9 2>&1 | grep -v Warn | tail -3 >> game_ft_eval.log
done
echo ALL_DONE >> game_ft_eval.log
