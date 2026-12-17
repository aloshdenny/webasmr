#!/bin/bash
# Pod-side caller LoRA run (driven by scripts/runpod_train.py): bash caller_train_pod.sh <model> <max-minutes> [limit]
# torch 2.13 (Triton 3.7.1): flash-linear-attention refuses Triton 3.4-3.7.0 on Hopper (wrong gated-delta gradients, fla #640).
# fla_test.py checks the kernels' outputs and gradients against the torch reference first; on hosts whose driver cannot load
# the bundled ptxas' kernels it retries with a CUDA 12.8 ptxas, else exits early (cheap failure).
M=$1 MIN=$2 LIMIT=${3:-4000}
cd /root/job
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ ! -f .installed ]; then
  pip install -q torch==2.13.0 --index-url https://download.pytorch.org/whl/cu129 > pip.log 2>&1
  echo "torch==2.13.0+cu129" > constraints.txt
  pip install -q -c constraints.txt "transformers==5.6.0" peft trl datasets zstandard accelerate hf_transfer "jinja2>=3.1.6" \
      flash-linear-attention "nvidia-cuda-nvcc-cu12==12.8.*" --extra-index-url https://download.pytorch.org/whl/cu129 >> pip.log 2>&1
  pip uninstall -y -q torchvision torchaudio torchcodec >> pip.log 2>&1
  touch .installed
fi
python -c 'import torch,transformers,peft,trl,fla,triton;print("versions",torch.__version__,transformers.__version__,peft.__version__,trl.__version__,fla.__version__,triton.__version__,torch.cuda.get_device_name())' >> train.log 2>&1
nvidia-smi --query-gpu=driver_version --format=csv,noheader >> train.log 2>&1
if ! python fla_test.py >> train.log 2>&1; then
  export TRITON_PTXAS_PATH=$(python -c "import nvidia.cuda_nvcc,os;print(os.path.join(os.path.dirname(nvidia.cuda_nvcc.__file__),'bin','ptxas'))")
  rm -rf ~/.triton/cache; echo "retry with TRITON_PTXAS_PATH=$TRITON_PTXAS_PATH" >> train.log
  python fla_test.py >> train.log 2>&1 || { echo FLA_FAIL >> train.log; exit 5; }
fi
python train_caller_lora.py --model "$M" --data train.jsonl.zst --out out --max-len 16384 --max-minutes "$MIN" \
    --limit "$LIMIT" --save-steps 25 --grad-accum 8 >> train.log 2>&1
