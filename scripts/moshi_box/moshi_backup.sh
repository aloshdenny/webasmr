#!/bin/bash
# Back up everything the Moshi work downloads or produces, through the Mac relay (no write token on this box):
#   aoxo/t2a-moshi-lora            (model)    every saved adapter + config, segment logs, job log, data split
#   aoxo/t2a-mirror-dailytalk      (dataset)  the DailyTalkContiguous subset we train on
#   aoxo/t2a-mirror-moshiko-bf16   (model)    kyutai/moshiko-pytorch-bf16 weights as used
# Re-runs every 20 min; uploads are resumable and skip unchanged files. Stop with: touch ~/alosh/moshi/backup_stop
cd ~/alosh/moshi; export HF_ENDPOINT=http://127.0.0.1:18080 HF_TOKEN=relay-adds-auth HF_HUB_DISABLE_PROGRESS_BARS=1
PY=~/alosh/moshi/venv/bin/python
while true; do
  if curl -s -m 10 -o /dev/null $HF_ENDPOINT/api/whoami-v2; then
    $PY - <<'PYEOF'
import glob, os
from huggingface_hub import HfApi, snapshot_download
api = HfApi(); home = os.path.expanduser("~/alosh/moshi")
for repo, kind in (("aoxo/t2a-moshi-lora", "model"), ("aoxo/t2a-mirror-dailytalk", "dataset"), ("aoxo/t2a-mirror-moshiko-bf16", "model")):
    api.create_repo(repo, repo_type=kind, private=True, exist_ok=True)
try:
    api.upload_folder(repo_id="aoxo/t2a-moshi-lora", folder_path=f"{home}/runs", path_in_repo="native_v0/runs",
                      allow_patterns=["*/checkpoints/*/consolidated/lora.safetensors", "*/checkpoints/*/consolidated/config.json", "*.log", "*/args.yaml"],
                      commit_message="native v0: adapters + segment logs")
    for f in ("logs/moshi_native.log", "seg.yaml"):
        if os.path.exists(f"{home}/{f}"): api.upload_file(path_or_fileobj=f"{home}/{f}", path_in_repo=f"native_v0/{os.path.basename(f)}", repo_id="aoxo/t2a-moshi-lora", commit_message="job log")
    print("adapters ok", flush=True)
except Exception as e: print("adapters failed", str(e)[:200], flush=True)
if not os.path.exists(f"{home}/mirror_dailytalk_done"):
    try:
        api.upload_large_folder(repo_id="aoxo/t2a-mirror-dailytalk", repo_type="dataset", folder_path=f"{home}/dailytalk", num_workers=4)
        open(f"{home}/mirror_dailytalk_done", "w").close(); print("dailytalk mirrored", flush=True)
    except Exception as e: print("dailytalk failed", str(e)[:200], flush=True)
if not os.path.exists(f"{home}/mirror_moshiko_done"):
    try:
        snap = snapshot_download("kyutai/moshiko-pytorch-bf16", local_files_only=True, endpoint="https://huggingface.co", token=False)
        api.upload_large_folder(repo_id="aoxo/t2a-mirror-moshiko-bf16", repo_type="model", folder_path=snap, num_workers=2)
        open(f"{home}/mirror_moshiko_done", "w").close(); print("moshiko mirrored", flush=True)
    except Exception as e: print("moshiko failed", str(e)[:200], flush=True)
PYEOF
  else echo "$(date '+%F %T') relay unreachable"; fi
  [ -f ~/alosh/moshi/backup_stop ] && { echo BACKUP_STOPPED; exit 0; }
  sleep 1200
done
