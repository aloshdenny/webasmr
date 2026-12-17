M=$1; T=$(echo $M | tr / _)
export HF_HUB_ENABLE_HF_TRANSFER=1 VLLM_USE_FLASHINFER_SAMPLER=0
# vLLM >= 0.24 on PyPI needs CUDA 13 drivers; RunPod hosts are on 12.8, so use the official cu129 build
echo "installing"
pip install -q torch==2.13.0 --index-url https://download.pytorch.org/whl/cu129 > pip.log 2>&1
pip install -q "https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl" hf_transfer "jinja2>=3.1.6" --extra-index-url https://download.pytorch.org/whl/cu129 >> pip.log 2>&1; tail -2 pip.log
pip uninstall -y -q torchcodec >> pip.log 2>&1; python -c "import torchvision, torchaudio" 2>&1 | tail -1
python -c "import vllm, transformers, torch; print('vllm', vllm.__version__, 'tf', transformers.__version__, 'torch', torch.__version__, 'cuda ok', torch.cuda.is_available())" || exit 3
python -c "import torch; torch.zeros(1).cuda()" || { echo "CUDA_FAIL"; exit 4; }
echo "bench $M"
python bench.py $M 2>&1 | tee bench.log | grep --line-buffered -E "^$M |RESULT|Error|error:"
