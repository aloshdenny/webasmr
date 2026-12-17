#!/bin/bash
# Blind calibration of open audio LLMs on the 207 human-labelled clips (round3 + round4), served by vLLM on this pod.
cd /root/job
pip install -q -U "vllm[audio]" > pip.log 2>&1 || pip install -q -U vllm librosa soundfile >> pip.log 2>&1
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_ENABLE_HF_TRANSFER=0
for M in Qwen/Qwen2.5-Omni-7B Qwen/Qwen3-Omni-30B-A3B-Instruct; do
  tag=$(basename $M)
  vllm serve $M --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.92 --limit-mm-per-prompt '{"audio": 1}' > serve_$tag.log 2>&1 &
  SP=$!
  for i in $(seq 1 120); do curl -sf localhost:8000/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 15; done
  if curl -sf localhost:8000/health >/dev/null; then
    echo "$tag serving" >> job.log
    for r in round3 round4; do
      python nvdet_gemini_label.py --html $r.html --out $tag.$r.jsonl --model $M --endpoint http://127.0.0.1:8000/v1/chat/completions --workers 8 >> label_$tag.log 2>&1
    done
  else echo "$tag FAILED to serve" >> job.log; tail -30 serve_$tag.log >> job.log; fi
  kill $SP 2>/dev/null; sleep 15; pkill -f "vllm serve" ; sleep 5
done
