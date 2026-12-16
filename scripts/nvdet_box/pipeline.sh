#!/bin/bash
# nvdet rounds 1-3 on a GPU box. Every stage leaves stages/<name>; a rerun skips finished stages.
# The box only reads from the Hub; nvdet_backup.sh (Mac side) mirrors outputs to aoxo/t2a-nvdet.
set -u
W=~/alosh/t2a; cd $W; export HF_TOKEN=$(cat .hf_token); PY=venv/bin/python
mkdir -p stages logs
mark(){ touch stages/$1; echo "STAGE_DONE $1 $(date '+%F %T')"; }
has(){ [ -f stages/$1 ]; }
fail(){ echo "PIPELINE_FAILED $1 $(date '+%F %T')"; exit 1; }
until grep -q VENV_OK logs/venv.log 2>/dev/null; do grep -q "^ERROR:" logs/venv.log && fail venv; sleep 30; done

if ! has prep; then
  if $PY restore_cache.py > logs/restore.log 2>&1; then mark prep
  else
    $PY fetch_nv.py "*/meta.jsonl" "*.md" > logs/nv_meta.log 2>&1 || fail nv_meta
    $PY fetch_nv.py "fsd50k/*" "fsd50k_agreement/*" > logs/nv_dl.log 2>&1 &
    ./cos_fetch.sh > logs/cos.log 2>&1 &
    $PY ds_fetch.py > logs/ds.log 2>&1 &
    $PY asmr_bg_fetch.py > logs/asmr_bg.log 2>&1 &
    [ -d nv_src/emogator/data ] || git clone -q --depth 1 https://github.com/fredbuhl/EmoGator.git nv_src/emogator > logs/emo_clone.log 2>&1
    wait
    for x in "NV_DONE nv_dl" "COS_DONE cos" "DS_DONE ds" "ASMR_DONE asmr_bg"; do set -- $x; grep -q $1 logs/$2.log || fail fetch_$2; done
    $PY link_emogator.py > logs/link.log 2>&1
    $PY nvdet_prep.py --nv nv --asmr asmr_bg --cache nvdet_cache --out nvdet_manifest.jsonl --workers 20 > logs/prep.log 2>&1 || fail prep
    mark prep
    ./shard_cache.sh > logs/shard.log 2>&1 && mark shards
  fi
fi
has r1 || { $PY nvdet_train.py --manifest nvdet_manifest.jsonl --out nvdet_runs/r1 --epochs 8 --workers 10 > logs/train_r1.log 2>&1 && grep -q TRAIN_DONE logs/train_r1.log && mark r1 || fail r1; }
has r1_listen || { $PY nvdet_eval_listen.py --ckpt nvdet_runs/r1/best.pt --labels labels/listen_v1/labels.jsonl > logs/listen_r1.log 2>&1 && mark r1_listen; }
has pool || { $PY vocal_map.py --list pool_r1.tsv --out vm_pool --det nvdet_runs/r1/best.pt --det-thr 0.5 --fetchers 6 --prefetch 10 --tmp $W/dl_pool > logs/pool.log 2>&1; grep -q VOCAL_MAP_DONE logs/pool.log && mark pool || fail pool; }
has pseudo || { $PY nvdet_pseudo.py --rows vm_pool/vocal_map.0of1.jsonl --manifest nvdet_manifest.jsonl --cache nvdet_cache --out nvdet_manifest_r2.jsonl > logs/pseudo.log 2>&1 && mark pseudo || fail pseudo; }
has r2 || { $PY nvdet_train.py --manifest nvdet_manifest_r2.jsonl --out nvdet_runs/r2 --epochs 8 --workers 10 > logs/train_r2.log 2>&1 && grep -q TRAIN_DONE logs/train_r2.log && mark r2 || fail r2; }
has r2_listen || { $PY nvdet_eval_listen.py --ckpt nvdet_runs/r2/best.pt --labels labels/listen_v1/labels.jsonl > logs/listen_r2.log 2>&1 && mark r2_listen; }
# round 3: the listener's round-2 answers (multi-select) as training rows, held-out recordings dropped
has human2 || { $PY nvdet_human.py --labels labels/listen_v2/human.jsonl --manifest nvdet_manifest_r2.jsonl --cache nvdet_cache --out nvdet_manifest_r3.jsonl > logs/human2.log 2>&1 && mark human2 || fail human2; }
has r3 || { $PY nvdet_train.py --manifest nvdet_manifest_r3.jsonl --out nvdet_runs/r3 --epochs 8 --workers 10 --heldout heldout.json > logs/train_r3.log 2>&1 && grep -q TRAIN_DONE logs/train_r3.log && mark r3 || fail r3; }
has r3_listen || { $PY nvdet_eval_listen.py --ckpt nvdet_runs/r3/best.pt --labels labels/listen_v1/labels.jsonl > logs/listen_r3.log 2>&1 &&
                   $PY nvdet_eval_human.py --labels labels/listen_v2/human.jsonl --ckpt nvdet_runs/r1/best.pt nvdet_runs/r2/best.pt nvdet_runs/r3/best.pt --heldback-only > logs/human_eval_r3.log 2>&1 && mark r3_listen; }
# round-3 labelling page: r3 over the consented pool, moan-heavy plan, plus the 19 unanswered round-2 clips
has pool3 || { $PY vocal_map.py --list pool_r1.tsv --out vm_pool3 --det nvdet_runs/r3/best.pt --det-thr 0.5 --fetchers 6 --prefetch 10 --tmp $W/dl_pool > logs/pool3.log 2>&1; grep -q VOCAL_MAP_DONE logs/pool3.log && mark pool3 || fail pool3; }
has page3 || { $PY nvdet_label_page.py --round 3 --rows vm_pool3/vocal_map.0of1.jsonl --out labels/listen_v3 --carry labels/listen_v2/carry_to_round3.jsonl --exclude labels/listen_v2/clips.jsonl > logs/page3.log 2>&1 && mark page3 || fail page3; }
# round 4: round-2 + round-3 answers
has human3 || { $PY nvdet_human.py --labels labels/listen_v2/human.jsonl labels/listen_v3/human.jsonl --manifest nvdet_manifest_r2.jsonl --cache nvdet_cache --out nvdet_manifest_r4.jsonl > logs/human3.log 2>&1 && mark human3 || fail human3; }
has r4 || { $PY nvdet_train.py --manifest nvdet_manifest_r4.jsonl --out nvdet_runs/r4 --epochs 8 --workers 10 --heldout heldout.json > logs/train_r4.log 2>&1 && grep -q TRAIN_DONE logs/train_r4.log && mark r4 || fail r4; }
has r4_listen || { $PY nvdet_eval_listen.py --ckpt nvdet_runs/r4/best.pt --labels labels/listen_v1/labels.jsonl > logs/listen_r4.log 2>&1 &&
                   for L in v2 v3; do $PY nvdet_eval_human.py --labels labels/listen_$L/human.jsonl --ckpt nvdet_runs/r2/best.pt nvdet_runs/r3/best.pt nvdet_runs/r4/best.pt --heldback-only > logs/human_eval_r4_$L.log 2>&1 || exit 1; done && mark r4_listen; }
# round 4: moan only, where r4 is unsure (0.4-0.8), nothing asked before
has pool4 || { $PY vocal_map.py --list pool_r1.tsv --out vm_pool4 --det nvdet_runs/r4/best.pt --det-thr 0.4 --fetchers 6 --prefetch 10 --tmp $W/dl_pool > logs/pool4.log 2>&1; grep -q VOCAL_MAP_DONE logs/pool4.log && mark pool4 || fail pool4; }
has page4 || { $PY nvdet_label_page.py --round 4 --plan '{"moan": 60}' --thr 0.4 --max-thr 0.8 --rows vm_pool4/vocal_map.0of1.jsonl --out labels/listen_v4 --exclude labels/listen_v2/clips.jsonl labels/listen_v3/clips.jsonl > logs/page4.log 2>&1 && mark page4 || fail page4; }
# round 5: rounds 2-4 answers (long clips cut to 5 s around the judged span)
has human4 || { rm -rf nvdet_cache/asmr_human; $PY nvdet_human.py --labels labels/listen_v2/human.jsonl labels/listen_v3/human.jsonl labels/listen_v4/human.jsonl --manifest nvdet_manifest_r2.jsonl --cache nvdet_cache --out nvdet_manifest_r5.jsonl > logs/human4.log 2>&1 && mark human4 || fail human4; }
has r5 || { $PY nvdet_train.py --manifest nvdet_manifest_r5.jsonl --out nvdet_runs/r5 --epochs 8 --workers 10 --heldout heldout.json > logs/train_r5.log 2>&1 && grep -q TRAIN_DONE logs/train_r5.log && mark r5 || fail r5; }
has r5_listen || { $PY nvdet_eval_listen.py --ckpt nvdet_runs/r5/best.pt --labels labels/listen_v1/labels.jsonl > logs/listen_r5.log 2>&1 &&
                   for L in v2 v3 v4; do $PY nvdet_eval_human.py --labels labels/listen_$L/human.jsonl --ckpt nvdet_runs/r3/best.pt nvdet_runs/r4/best.pt nvdet_runs/r5/best.pt --heldback-only > logs/human_eval_r5_$L.log 2>&1 || exit 1; done &&
                   $PY moan_sweep.py > logs/moan_sweep_r5.log 2>&1 && mark r5_listen; }
echo PIPELINE_DONE $(date '+%F %T')
