#!/bin/bash
# Generator eval 2026-12-21: refs -> jobs -> (A) 3 seeds -> (B) -> ASR/speaker scoring -> nvdet -> report.
# Resumable: each step leaves logs/<step>.done; batch renders skip outputs that exist; scorers skip scored rows.
cd ~/alosh/gen_eval
export HF_HOME=$HOME/alosh/gen_eval/hf TORCH_HOME=$HOME/alosh/gen_eval/torch; unset HF_ENDPOINT HF_TOKEN
export LD_LIBRARY_PATH=$(ls -d $HOME/alosh/gen_eval/venv/lib/python3.11/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')$LD_LIBRARY_PATH
P=venv/bin/python
wait_gpu() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "$f" -ge 7000 ] && break; echo "$(date +%T) GPU free ${f} MiB < 7000: waiting 2 min"; sleep 120; done; echo "$(date +%T) GPU free ${f} MiB"; }
step() { local name=$1; shift; [ -f logs/$name.done ] && { echo "skip $name"; return 0; }
  echo "== $(date '+%F %T') $name"; local t0=$(date +%s)
  if "$@"; then touch logs/$name.done; echo "== $name ok in $(( $(date +%s) - t0 )) s"; else echo "FAILED $name"; exit 1; fi; }
COMMON="--model base --adapter $HOME/alosh/gen_eval/adapter_edges/adapter --device cuda --candidates 1 --max-candidates 1 --no-clean-ref"
step refs $P scripts/prep_refs.py
step jobs $P scripts/make_jobs.py
for s in 0 1 2; do wait_gpu; step genA_s$s $P -u scripts/run_gen.py $COMMON --max-chunk-s 36 --seed $s --batch jobs/A_s$s.jsonl; done
wait_gpu; step genB $P -u scripts/run_gen.py $COMMON --max-chunk-s 20 --seed 0 --batch jobs/B.jsonl
wait_gpu; step asr $P -u scripts/score_asr.py
wait_gpu; step nvdet $HOME/alosh/t2a/venv/bin/python -u scripts/score_nvdet.py
step report $P scripts/report.py
echo PIPELINE_DONE
