#!/bin/bash
# Runs on the GPU box: every 10 min push outputs straight to aoxo/t2a-nvdet through the Mac's Hub relay
# (HF_ENDPOINT=127.0.0.1:18080 over ssh -R). The box holds no write token; if the relay is down, it waits.
cd ~/alosh/t2a; export HF_ENDPOINT=http://127.0.0.1:18080 HF_TOKEN=relay-adds-auth HF_HUB_DISABLE_PROGRESS_BARS=1
while true; do
  if curl -sf -o /dev/null --max-time 20 $HF_ENDPOINT/api/datasets/aoxo/t2a-nvdet; then
    venv/bin/python - <<'PY'
import os, pathlib
from huggingface_hub import HfApi
api = HfApi(); R = "aoxo/t2a-nvdet"; w = pathlib.Path(".")
import shutil; (w / "code_snapshot").mkdir(exist_ok=True)   # top-level scripts only (a glob would also match venv/)
for f in list(w.glob("*.py")) + list(w.glob("*.sh")): shutil.copy2(f, w / "code_snapshot" / f.name)
for src, dst, pat in [("nvdet_runs", "models", None), ("vm_pool", "results/vm_pool", None), ("vm_pool3", "results/vm_pool3", None), ("vm_pool4", "results/vm_pool4", None), ("vm_r5", "results/vm_r5", None), ("gemini_pool", "gemini_pool", None), ("labels", "labels", None), ("logs", "logs", None), ("stages", "stages", None),
                      (".", "manifests", ["nvdet_manifest*.jsonl", "pool_r1.tsv", "asmr_bg.txt", "heldout.json"]),
                      ("code_snapshot", "code", None)]:
    p = w / src
    if p.exists() and any(p.iterdir()):
        try: api.upload_folder(repo_id=R, repo_type="dataset", folder_path=str(p), path_in_repo=dst, allow_patterns=pat, commit_message=f"backup {dst}")
        except Exception as e: print("backup failed", dst, str(e)[:200], flush=True)
c = w / "cache_shards"
if (w / "stages/shards").exists() and not (w / "stages/cache_uploaded").exists():
    try:
        api.upload_folder(repo_id=R, repo_type="dataset", folder_path=str(c), path_in_repo="cache", allow_patterns=["*.tar"], commit_message="prepared clip cache")
        (w / "stages/cache_uploaded").touch(); print("CACHE_UPLOADED", flush=True)
    except Exception as e: print("cache upload failed", str(e)[:200], flush=True)
print("BACKUP_OK", flush=True)
PY
    echo "$(date '+%F %T') pass done"
  else echo "$(date '+%F %T') relay unreachable"; fi
  [ -f stages/backup_stop ] && { echo BACKUP_FINAL; venv/bin/python -c "
from huggingface_hub import HfApi; HfApi().upload_folder(repo_id='aoxo/t2a-nvdet',repo_type='dataset',folder_path='logs',path_in_repo='logs')"; break; }
  sleep 600
done
