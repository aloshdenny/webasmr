#!/bin/bash
# 9B caller v4 (ASMR fills + open chat/RP/dialogue mix) in WSL: train, e2e ng8_slots, backup to gated HF.
B=~/alosh/t2a_v3; W=/mnt/d/t2a/q9v2; RUN=$B/runs/v4mix; TAG=q9v4mix; PY=$B/venv/bin/python
export HF_HOME=$B/hf HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO T2A_PROJECT=$W/screens PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1
log(){ echo "$(date '+%F %T') q9v4wsl $*" >> $B/job.log; }
step(){ # name marker attempts cmd...
  n=$1; m=$2; k=$3; shift 3
  [ -f $B/v4_$n.done ] && return 0
  for i in $(seq 1 $k); do log START $n try $i; "$@" >> $B/v4_$n.log 2>&1; tail -c 4000 $B/v4_$n.log | grep -q "$m" && { touch $B/v4_$n.done; log STEP_DONE $n; return 0; }; log FAILED $n "$(tail -c 300 $B/v4_$n.log | tr '\n\r' '  ')"; sleep 120; done
  log GIVING_UP $n; exit 1; }
cd $W
step train TRAIN_DONE 8 $PY -u train_v2.py --model Qwen/Qwen3.5-9B --quant nf4 --data /mnt/d/t2a/swb/train_mix_v4.jsonl --fills $W/fills.jsonl --out $RUN --max-len 6144 --save-steps 10
step e2e SWEEP_DONE 4 env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u gen_sweep.py --model Qwen/Qwen3.5-9B --quant nf4 --adapter $RUN/final --tag $TAG --cfgs ng8_slots --no-math-sdpa --inputs /mnt/d/t2a/caller_e2e/e2e_inputs.jsonl
cp $W/gen_${TAG}_ng8_slots.jsonl $B/ 2>/dev/null
step backup BACKUP_DONE 6 env -u HF_HUB_OFFLINE HF_TOKEN_PATH=/mnt/d/t2a/keys/hf_token $PY -c "
from huggingface_hub import HfApi; import os
api=HfApi(); assert api.dataset_info('aoxo/t2a-research-pc').gated=='manual'
B=os.path.expanduser('~/alosh/t2a_v3'); D='caller_v2/q9v4mix'
api.upload_folder(repo_id='aoxo/t2a-research-pc', repo_type='dataset', folder_path=B+'/runs/v4mix/final', path_in_repo=D+'/final', commit_message='9B v4 (ASMR fills + open chat/RP mix) adapter, WSL run')
for f in ('gen_q9v4mix_ng8_slots.jsonl','v4_train.log','v4_e2e.log','job.log'):
    p=os.path.join(B,f)
    if os.path.exists(p): api.upload_file(path_or_fileobj=p, path_in_repo=D+'/'+f, repo_id='aoxo/t2a-research-pc', repo_type='dataset')
print('BACKUP_DONE')"
log ALL_DONE; touch $B/V4_DONE
