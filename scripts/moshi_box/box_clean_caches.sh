#!/bin/bash
# Free disk on Tinkerspace: pip and uv download caches only (re-downloadable). Never venvs, HF model cache, data or results.
before=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
for py in ~/alosh/t2a/venv/bin/python ~/alosh/moshi/venv/bin/python python3; do
  [ -x "$py" ] || command -v "$py" >/dev/null || continue
  timeout 300 "$py" -m pip cache purge >/dev/null 2>&1
done
rm -rf ~/.cache/pip 2>/dev/null
for uv in uv ~/.local/bin/uv ~/.cargo/bin/uv; do
  command -v "$uv" >/dev/null 2>&1 && { timeout 300 "$uv" cache clean --force >/dev/null 2>&1 || timeout 300 "$uv" cache prune >/dev/null 2>&1; break; }
done
pgrep -x uv >/dev/null || rm -rf ~/.cache/uv 2>/dev/null
after=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
echo "$(date '+%F %T') cache clean: free ${before}G -> ${after}G"
