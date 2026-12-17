#!/bin/bash
# Mac-side watchdog for Tinkerspace (it loses power): every 2 min make sure the r5 re-map, the WavLM detector run
# (w1) and the HF backup loop are running; exits when both jobs have finished (stages/remap_r5 + stages/w1_eval).
B=tinkerspace@100.102.149.78
while true; do
  out=$(ssh -o ConnectTimeout=20 -o BatchMode=yes $B 'cd ~/alosh/t2a
    [ -f stages/remap_r5 ] && [ -f stages/w1_eval ] && { echo DONE; exit; }
    grep -q W1_TRAIN_FAILED logs/train_w1.out 2>/dev/null && echo W1_FAILED
    ps -eo args | grep -q "^/bin/bash ./box_backup.s[h]" || { echo restart-backup; setsid nohup ./box_backup.sh >> logs/box_backup.log 2>&1 < /dev/null & }
    [ -f stages/remap_r5 ] || ps -eo args | grep -q "^/bin/bash ./remap_r5.s[h]" || { echo restart-remap; setsid nohup ./remap_r5.sh >> logs/remap_r5.out 2>&1 < /dev/null & }
    [ -f stages/w1_eval ] || grep -q W1_TRAIN_FAILED logs/train_w1.out 2>/dev/null || ps -eo args | grep -q "^/bin/bash ./train_w1.s[h]" || { echo restart-w1; setsid nohup ./train_w1.sh >> logs/train_w1.out 2>&1 < /dev/null & }' </dev/null 2>/dev/null)
  [ -n "$out" ] && echo "$(date '+%F %T') $out"
  case "$out" in *DONE*) break;; esac
  sleep 120
done
ssh -o BatchMode=yes $B 'cd ~/alosh/t2a && tail -2 logs/remap_r5.log; grep TRAIN_DONE logs/train_w1.log; for L in v2 v3 v4; do echo "--- $L"; grep best.pt logs/eval_w1_$L.log; done; cat logs/moan_sweep_w1.log' </dev/null
