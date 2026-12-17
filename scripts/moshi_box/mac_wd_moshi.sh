#!/bin/zsh
# Mac watchdog for the Tinkerspace Moshi native LoRA: wait for the box, (re)start moshi_native.sh, pull each new adapter
# + logs and back them up to a private HF repo with the Keychain token (the box never gets a write token).
B=tinkerspace@100.102.149.78; S=(-o ConnectTimeout=15 -o BatchMode=yes); L=~/t2a_local/moshi/sync; mkdir -p $L
REPO=aoxo/t2a-moshi-lora; SRC=~/t2a_local/moshi/moshi-finetune; ME=${0:A:h}
log() { echo "$(date '+%F %T') $*"; }
pushed=""
while true; do
  if ! ssh $S $B true 2>/dev/null; then down=1; sleep 180; continue; fi
  if [ "${down:-1}" = 1 ]; then   # box (re)appeared: clear pip/uv caches first (standing rule)
    scp -q $S $ME/box_clean_caches.sh ${B}:alosh/ 2>/dev/null && log "$(ssh $S $B 'bash ~/alosh/box_clean_caches.sh')"; down=0
  fi
  if ! ssh $S $B 'test -f ~/alosh/moshi/moshi-finetune/.t2a_patched'; then
    ssh $S $B 'mkdir -p ~/alosh/moshi' && rsync -a --delete --exclude .git -e "ssh ${S[*]}" $SRC/ ${B}:alosh/moshi/moshi-finetune/ \
      && scp -q $S $ME/moshi_native.sh $ME/box_clean_caches.sh ${B}:alosh/moshi/ && ssh $S $B 'touch ~/alosh/moshi/moshi-finetune/.t2a_patched' && log "code synced"
  fi
  st=$(ssh $S $B 'grep -E "MOSHI_NATIVE_DONE|NEED_DISK|SETUP_FAIL|DATA_FAIL|OOM_GIVEUP|SEGMENT_FAIL" ~/alosh/moshi/logs/moshi_native.log 2>/dev/null | tail -1; pgrep -f "moshi_native\.s[h]" >/dev/null && echo RUNNING')
  if ! echo "$st" | grep -q RUNNING; then
    if echo "$st" | grep -qE "MOSHI_NATIVE_DONE"; then :; 
    elif echo "$st" | grep -qE "NEED_DISK|SETUP_FAIL|DATA_FAIL|OOM_GIVEUP|SEGMENT_FAIL" && [ "$(cat $L/acked 2>/dev/null)" != "$st" ]; then
      log "STOPPED: $st"; echo "$st" > $L/acked
    elif ! echo "$st" | grep -qE "NEED_DISK|SETUP_FAIL|DATA_FAIL|OOM_GIVEUP|SEGMENT_FAIL"; then
      ssh $S $B 'nohup ~/alosh/moshi/moshi_native.sh > /dev/null 2>&1 < /dev/null &' && log "started moshi_native.sh"
    fi
  fi
  lora=$(ssh $S $B 'find ~/alosh/moshi/runs -name lora.safetensors -printf "%T@ %p\n" 2>/dev/null | sort -n | tail -1 | cut -d" " -f2')
  scp -q $S ${B}:alosh/moshi/logs/moshi_native.log $L/ 2>/dev/null
  if [ -n "$lora" ] && [ "$lora" != "$pushed" ]; then
    tag=$(echo $lora | sed -E 's#.*/(seg_[0-9]+)/checkpoints/(checkpoint_[0-9]+)/.*#\1_\2#'); mkdir -p $L/$tag
    scp -q $S "${B}:$lora" "${B}:${lora:h}/config.json" $L/$tag/ 2>/dev/null; scp -q $S "${B}:${lora%/checkpoints/*}.log" $L/$tag/train.log 2>/dev/null
    HF_TOKEN="$(security find-generic-password -s hf-t2a-nvdet-write -w)" python3 - "$L/$tag" "$tag" "$REPO" "$L/moshi_native.log" <<'PY' && pushed=$lora && log "adapter $tag -> HF"
import sys, os
from huggingface_hub import HfApi
d, tag, repo, lg = sys.argv[1:]
api = HfApi(token=os.environ["HF_TOKEN"]); api.create_repo(repo, private=True, exist_ok=True)
api.upload_folder(repo_id=repo, folder_path=d, path_in_repo=f"native_v0/{tag}", commit_message=f"moshi native v0 {tag}")
api.upload_file(path_or_fileobj=lg, path_in_repo="native_v0/moshi_native.log", repo_id=repo, commit_message="log")
PY
  fi
  echo "$st" | grep -q MOSHI_NATIVE_DONE && [ "$lora" = "$pushed" ] && { log "MOSHI_NATIVE_DONE"; tail -3 $L/moshi_native.log; exit 0; }
  sleep 180
done
