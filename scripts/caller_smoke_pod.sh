#!/bin/bash
cd /root/job
pip install -q -U torch transformers peft trl kernels datasets zstandard accelerate hf_transfer filelock "jinja2>=3.1.6" > pip.log 2>&1
pip uninstall -y -q torchvision torchaudio >> pip.log 2>&1
python -c 'import torch,transformers,peft,trl;print(torch.__version__,transformers.__version__,peft.__version__,trl.__version__)' > train.log 2>&1
HF_HUB_ENABLE_HF_TRANSFER=1 python train_caller_lora.py --data smoke.jsonl.zst --out out --max-steps 20 --save-steps 10 --grad-accum 4 >> train.log 2>&1
