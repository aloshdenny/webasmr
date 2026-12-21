#!/bin/bash
# Own venv for the generator eval (Chatterbox 0.1.7 + torch 2.6 as on the research server), under ~/alosh/gen_eval only.
set -e
cd ~/alosh/gen_eval
V=~/alosh/gen_eval/venv
[ -x $V/bin/python ] || /usr/bin/python3.11 -m venv $V
P=$V/bin/python
$P -m pip install -q --no-cache-dir -U pip "setuptools<81" wheel
$P -m pip install -q --no-cache-dir torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
$P -m pip install -q --no-cache-dir --no-deps chatterbox-tts==0.1.7
$P -m pip install -q --no-cache-dir transformers==4.46.3 tokenizers==0.20.3 peft==0.13.2 diffusers==0.29.0 resemble-perth==1.0.1 \
  s3tokenizer==0.3.0 conformer==0.3.2 omegaconf safetensors librosa huggingface-hub==0.36.2 soundfile einops "ml_dtypes>=0.5" \
  faster-whisper jiwer noisereduce scipy
$P -m pip install -q --no-cache-dir --no-deps deepfilternet==0.5.6 deepfilterlib==0.5.6
$P -m pip install -q --no-cache-dir loguru appdirs
rm -rf ~/.cache/pip ~/.cache/uv
$P -c "import torch, chatterbox, peft, faster_whisper, perth; print('venv ok', torch.__version__, torch.cuda.is_available())"
echo SETUP_DONE
