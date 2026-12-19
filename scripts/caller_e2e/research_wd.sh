#!/bin/bash
# Mac-side keep-alive for the research PC: every 5 min run research_wd.ps1 there (relaunches our dead jobs).
# Log: ~/t2a_local/research_wd.log (one line per check). Survives SSH resets (retries) and box reboots (relaunch).
H=research@100.86.165.70; D=$(cd "$(dirname "$0")" && pwd); LOG=~/t2a_local/research_wd.log
s() { for i in $(seq 1 10); do "$@" && return 0; sleep 6; done; return 1; }
while true; do
  s scp -q -o BatchMode=yes -o ConnectTimeout=15 "$D/research_wd.ps1" "$H:D:/t2a/q4/research_wd.ps1" 2>/dev/null
  out=$(s timeout 90 ssh -o BatchMode=yes -o ConnectTimeout=15 $H 'powershell -NoProfile -ExecutionPolicy Bypass -File D:\t2a\q4\research_wd.ps1' </dev/null 2>/dev/null | tr -d '\r' | grep '^WD ')
  echo "$(date '+%F %T') ${out:-UNREACHABLE}" >> $LOG
  sleep 300
done
