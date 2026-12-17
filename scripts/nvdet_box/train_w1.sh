#!/bin/bash
# Speech-encoder detector (WavLM base+) on exactly r5's data, then the same held-back human checks as r5.
cd ~/alosh/t2a; export HF_TOKEN=$(cat .hf_token); PY=venv/bin/python   # read-only token (model download)
mkdir -p stages logs
[ -f stages/w1 ] || { $PY nvdet_train.py --arch wavlm --manifest nvdet_manifest_r5.jsonl --out nvdet_runs/w1 --epochs 8 --lr 3e-5 --bs 32 --workers 8 --heldout heldout.json >> logs/train_w1.log 2>&1 && grep -q TRAIN_DONE logs/train_w1.log && touch stages/w1 || { echo W1_TRAIN_FAILED; exit 1; }; }
[ -f stages/w1_eval ] || {
  $PY nvdet_eval_human.py --labels labels/listen_v2/human.jsonl --ckpt nvdet_runs/r5/best.pt nvdet_runs/w1/best.pt --heldback-only > logs/eval_w1_v2.log 2>&1
  $PY nvdet_eval_human.py --labels labels/listen_v3/human.jsonl --ckpt nvdet_runs/r5/best.pt nvdet_runs/w1/best.pt --heldback-only > logs/eval_w1_v3.log 2>&1
  $PY nvdet_eval_human.py --labels labels/listen_v4/human.jsonl --ckpt nvdet_runs/r5/best.pt nvdet_runs/w1/best.pt --heldback-only > logs/eval_w1_v4.log 2>&1
  $PY moan_sweep.py r5 w1 > logs/moan_sweep_w1.log 2>&1 && touch stages/w1_eval; }
echo W1_DONE
