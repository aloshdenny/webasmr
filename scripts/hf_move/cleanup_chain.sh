#!/bin/bash
# whisper -> verify+delete; rest of t2a_local -> verify+delete; then clear the HF download cache.
cd ~/t2a_local/hf_uploads
export HF_TOKEN=$(security find-generic-password -s hf-t2a-nvdet-write -w) HF_HUB_DISABLE_PROGRESS_BARS=1
while pgrep -f whisper_upload.py >/dev/null; do sleep 60; done
python3 whisper_upload.py >> whisper_upload.log 2>&1          # resumes/no-ops if already complete
grep -q WHISPER_UPLOAD_DONE whisper_upload.log || { echo CHAIN_FAILED whisper_upload; exit 1; }
IGNORE="fw_turbo/*,pod.json" python3 verify_delete.py aoxo/t2a-whisper-yt ~/t2a_local/whisper > verify_whisper.log 2>&1; tail -1 verify_whisper.log
rm -rf ~/t2a_local/whisper/fw_turbo ~/t2a_local/whisper/.cache
export IGNORE="whisper/*,expressive_acq/*,accent_acq/*,hfproxy/*,hf_uploads/*,push_stage/*,venv-turbo/*,*/.DS_Store,.DS_Store,.cache/*"
python3 archive_rest.py > archive_upload.log 2>&1 || { echo CHAIN_FAILED archive_upload; exit 1; }
python3 verify_delete.py aoxo/t2a-mac-local ~/t2a_local > verify_rest.log 2>&1; tail -1 verify_rest.log
rm -rf ~/t2a_local/.cache
rm -rf ~/.cache/huggingface/hub ~/.cache/huggingface/xet ~/.cache/huggingface/datasets
df -h ~ | tail -1; echo CHAIN_DONE
