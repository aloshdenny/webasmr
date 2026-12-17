#!/bin/bash
# Full re-map of every consented recording (pool_r1.tsv) with the r5 detector. Events kept from 0.4 so per-class
# thresholds (moan 0.7, others 0.5) can be applied afterwards without rescanning. Resumable (vocal_map skips done rows).
cd ~/alosh/t2a; export HF_TOKEN=$(cat .hf_token); PY=venv/bin/python   # read-only token, downloads only
mkdir -p vm_r5 logs stages
[ -f stages/remap_r5 ] && { echo REMAP_ALREADY_DONE; exit 0; }
$PY vocal_map.py --list pool_r1.tsv --out vm_r5 --det nvdet_runs/r5/best.pt --det-thr 0.4 --fetchers 6 --prefetch 10 --tmp $PWD/dl_r5 >> logs/remap_r5.log 2>&1
grep -q VOCAL_MAP_DONE logs/remap_r5.log && touch stages/remap_r5 && echo REMAP_DONE >> logs/remap_r5.log
