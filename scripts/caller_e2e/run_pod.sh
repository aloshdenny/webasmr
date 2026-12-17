#!/bin/bash
# Pod side of the caller e2e test: bash run_pod.sh  (adapters/q9 and adapters/q27 copied in by the Mac)
cd /root/job
export HF_HUB_ENABLE_HF_TRANSFER=1
if [ ! -f .installed ]; then
  pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 > pip.log 2>&1
  echo "torch==2.8.0+cu128" > constraints.txt
  pip install -q -c constraints.txt "transformers==5.6.0" peft accelerate hf_transfer "jinja2>=3.1.6" flash-linear-attention \
      --extra-index-url https://download.pytorch.org/whl/cu128 >> pip.log 2>&1
  pip uninstall -y -q torchvision torchaudio torchcodec >> pip.log 2>&1
  touch .installed
fi
python -c "import torch; torch.zeros(1).cuda()" || { echo CUDA_FAIL; exit 4; }
python gen.py Qwen/Qwen3.5-9B adapters/q9 2>&1 | tee -a gen.log | grep --line-buffered -E "GEN_DONE|Error|error" 
python gen.py Qwen/Qwen3.8-27B adapters/q27 2>&1 | tee -a gen.log | grep --line-buffered -E "GEN_DONE|Error|error"
