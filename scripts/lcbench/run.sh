set -x
export HF_HUB_ENABLE_HF_TRANSFER=1 VLLM_USE_FLASHINFER_SAMPLER=0
pip install -q -U vllm hf_transfer "jinja2>=3.1.6" 2>&1 | tail -3
python -c "import vllm, transformers; print('vllm', vllm.__version__, 'tf', transformers.__version__)"
for M in aoxo/gpt-oss-20b-uncensored Qwen/Qwen3.8-27B Qwen/Qwen3.6-35B-A3B-FP8 google/gemma-4-26B-A4B-it Qwen/Qwen3.5-9B google/gemma-4-12B-it; do
  timeout 2400 python bench.py $M > bench_$(echo $M | tr / _).log 2>&1; echo "$M exit $?"
  grep RESULT bench_$(echo $M | tr / _).log
  rm -rf ~/.cache/huggingface/hub/models--*
done
echo BENCH_DONE
