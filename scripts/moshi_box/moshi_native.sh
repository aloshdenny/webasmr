#!/bin/bash
# Moshi native-context LoRA (DATASET_PLAN 6.8 B.1) on a box that can go down: 200-step segments, each resuming from the
# newest saved LoRA (MOSHI_RESUME_LORA patch in finetune/wrapped_model.py). Safe to re-run at any time.
# v0 data: kyutai/DailyTalkContiguous subset (moshi-finetune's reference set, stereo + alignments) = native baseline
# and pipeline check; our call audio replaces/joins it once it exists.
set -u
ROOT=~/alosh/moshi; FT=$ROOT/moshi-finetune; DATA=$ROOT/dailytalk; RUNS=$ROOT/runs; LOG=$ROOT/logs
TOTAL=${TOTAL:-2000}; SEG=${SEG:-200}; NDIAL=${NDIAL:-700}; RANK=${RANK:-32}   # rank 32 (not kyutai's 128): 20 GB card, 15.4 GB of weights
mkdir -p $RUNS $LOG; exec >> $LOG/moshi_native.log 2>&1
echo "== $(date '+%F %T') start"
bash $ROOT/box_clean_caches.sh
free_gb=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
[ ! -d $ROOT/venv ] && [ "$free_gb" -lt 26 ] && { echo "NEED_DISK free ${free_gb}G < 26G"; exit 3; }
if ! $ROOT/venv/bin/python -c "import huggingface_hub, moshi" 2>/dev/null; then
  # torch==2.6 pin needs Python <= 3.12 (box default is 3.14); retry: the box's link to PyPI times out now and then
  rm -rf $ROOT/venv; ~/.local/bin/uv venv -q -p 3.11 $ROOT/venv || { echo SETUP_FAIL; exit 4; }
  for t in 1 2 3 4 5; do
    UV_NO_CACHE=1 UV_HTTP_TIMEOUT=180 ~/.local/bin/uv pip install -q -p $ROOT/venv/bin/python -e $FT hf_transfer huggingface_hub && break
    echo "install retry $t"; sleep 60
  done
  $ROOT/venv/bin/python -c "import huggingface_hub, moshi" || { echo SETUP_FAIL; exit 4; }
  bash $ROOT/box_clean_caches.sh
fi
PY=$ROOT/venv/bin/python
if [ ! -f $DATA/train.jsonl ]; then
  HF_HUB_ENABLE_HF_TRANSFER=1 $PY - "$DATA" "$NDIAL" <<'PYEOF' || { echo DATA_FAIL; exit 5; }
import json, sys, random
from huggingface_hub import snapshot_download, hf_hub_download
d, n = sys.argv[1], int(sys.argv[2])
idx = hf_hub_download("kyutai/DailyTalkContiguous", "dailytalk.jsonl", repo_type="dataset", local_dir=d)
rows = [json.loads(l) for l in open(idx)][:n]
pats = [r["path"] for r in rows] + [r["path"].rsplit(".", 1)[0] + ".json" for r in rows]
snapshot_download("kyutai/DailyTalkContiguous", repo_type="dataset", local_dir=d, allow_patterns=pats, max_workers=8)
random.Random(0).shuffle(rows); k = max(20, n // 20)
for name, part in (("eval", rows[:k]), ("train", rows[k:])):
    with open(f"{d}/{name}.jsonl", "w") as f:
        for r in part: f.write(json.dumps(r) + "\n")
print("hours", round(sum(r["duration"] for r in rows) / 3600, 1), "dialogues", n)
PYEOF
fi
# GPU must be (mostly) free: wait for other jobs (w1 / re-map) rather than fight them for 24 GB
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 3000 ]; do echo "$(date '+%T') GPU busy, waiting"; sleep 300; done
done_steps() { local s=0; for r in $RUNS/seg_*; do c=$(ls -d $r/checkpoints/checkpoint_* 2>/dev/null | sort | tail -1); [ -n "$c" ] && s=$((s + 10#${c##*_})); done; echo $s; }
latest_lora() { ls -t $RUNS/seg_*/checkpoints/checkpoint_*/consolidated/lora.safetensors 2>/dev/null | head -1; }
BS=$(cat $ROOT/bs 2>/dev/null || echo 2); DUR=$(cat $ROOT/dur 2>/dev/null || echo 100)
while [ "$(done_steps)" -lt "$TOTAL" ]; do
  n=$(ls -d $RUNS/seg_* 2>/dev/null | wc -l); seg=$RUNS/seg_$(printf %03d $n); left=$((TOTAL - $(done_steps)))
  steps=$(( left < SEG ? left : SEG )); lora=$(latest_lora)
  cat > $ROOT/seg.yaml <<YEOF
data: {train_data: '$DATA/train.jsonl', eval_data: '$DATA/eval.jsonl', shuffle: true}
moshi_paths: {hf_repo_id: "kyutai/moshiko-pytorch-bf16"}
full_finetuning: false
lora: {enable: true, rank: $RANK, scaling: 2., ft_embed: false}
first_codebook_weight_multiplier: 100.
text_padding_weight: .5
duration_sec: $DUR
batch_size: $BS
max_steps: $steps
gradient_checkpointing: true
optim: {lr: 2e-6, weight_decay: 0.1, pct_start: 0.05}
seed: $n
log_freq: 5
eval_freq: $steps
do_eval: true
do_ckpt: true
ckpt_freq: 50
num_ckpt_keep: 2
save_adapters: true
run_dir: "$seg"
YEOF
  echo "$(date '+%T') segment $seg: $steps steps, bs $BS, dur $DUR, resume ${lora:-none}, done $(done_steps)/$TOTAL"
  ( cd $FT && CUDA_VISIBLE_DEVICES=0 MOSHI_RESUME_LORA=$lora PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $ROOT/venv/bin/torchrun --nproc-per-node 1 -m train $ROOT/seg.yaml ) > $seg.log 2>&1
  rc=$?
  if grep -q "OutOfMemoryError\|CUDA out of memory" $seg.log; then
    rm -rf $seg $seg.log
    if [ $BS -gt 1 ]; then BS=$((BS / 2)); else DUR=$((DUR * 3 / 4)); fi
    echo $BS > $ROOT/bs; echo $DUR > $ROOT/dur; echo "OOM -> bs $BS dur $DUR"; [ $DUR -lt 30 ] && { echo "OOM_GIVEUP"; exit 6; }
    continue
  fi
  [ $rc -ne 0 ] && [ -z "$(ls -d $seg/checkpoints/checkpoint_* 2>/dev/null)" ] && { echo "SEGMENT_FAIL rc=$rc"; tail -20 $seg.log; exit 7; }
done
echo "MOSHI_NATIVE_DONE $(done_steps) steps, adapter $(latest_lora)"
