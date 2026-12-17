#!/bin/zsh
# One RunPod job, start to finish, from the Mac: create a pod, copy inputs, run a command, copy outputs back, DELETE the pod.
# The pod gets no credentials (only the inputs and public models); the RunPod key stays on the Mac.
#   runpod_job.sh <name> <gpuTypeId> <max_minutes> <local_dir> "<remote command run in /root/job>" [out_glob...]
# Env: RP_CLOUD (COMMUNITY|SECURE|ALL, default COMMUNITY), RP_IMAGE, RP_DISK (GB), RP_CUDA (allowed host CUDA versions, e.g. 13.0).
# Everything in <local_dir> is copied to /root/job; files matching out_glob (default: *.jsonl *.log) come back into it.
set -u
NAME=$1 GPU=$2 MAXMIN=$3 DIR=$4 CMD=$5; shift 5; OUTS=("${(@s: :)${*:-*.jsonl *.log}}")   # split on spaces (zsh does not word-split by default)
K=$(cat ~/.config/runpod/api_key2); PUB=$(cat ~/.ssh/id_ed25519.pub)
gql() { curl -s -X POST "https://api.runpod.io/graphql?api_key=$K" -H 'content-type: application/json' -d "$1"; }
ID=$(python3 - "$K" "$PUB" "$NAME" "$GPU" "${RP_CLOUD:-COMMUNITY}" "${RP_IMAGE:-runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04}" "${RP_DISK:-150}" "${RP_CUDA:-}" <<'EOF'
import json,sys,urllib.request
K,PUB,NAME,GPU,CLOUD,IMAGE,DISK,CUDA=sys.argv[1:]
q='mutation($in: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $in) { id costPerHr } }'
inp={"cloudType":CLOUD,"gpuCount":1,"gpuTypeId":GPU,"name":NAME,"imageName":IMAGE,
     "containerDiskInGb":int(DISK),"volumeInGb":0,"ports":"22/tcp","supportPublicIp":True,"startSsh":True,"env":[{"key":"PUBLIC_KEY","value":PUB}]}
if CUDA: inp["allowedCudaVersions"]=[v.strip() for v in CUDA.split(",")]   # host driver filter (e.g. 13.0 for cu130 wheels)
errs=[]
for gpu in GPU.split(","):                      # <gpuTypeId> may be a comma list: tried in order
    for cloud in CLOUD.split(","):              # RP_CLOUD may be a list too, e.g. COMMUNITY,SECURE
        inp.update(gpuTypeId=gpu.strip(), cloudType=cloud.strip())
        r=json.load(urllib.request.urlopen(urllib.request.Request(f"https://api.runpod.io/graphql?api_key={K}",json.dumps({"query":q,"variables":{"in":inp}}).encode(),{"content-type":"application/json","User-Agent":"t2a-client"})))
        d=(r.get("data") or {}).get("podFindAndDeployOnDemand")
        if d: break
        errs.append(f"{gpu}/{cloud}: "+json.dumps(r.get("errors",""))[:120])
    if d: break
if not d: sys.exit("create failed:\n"+"\n".join(errs))
print("got", inp["gpuTypeId"], inp["cloudType"], file=sys.stderr)
print(d["id"]); print("cost/h", d["costPerHr"], file=sys.stderr)
EOF
) || exit 1
echo "pod $ID"
kill_pod() {   # retry until RunPod no longer lists the pod (a single request can be lost if the network drops)
  for t in $(seq 1 60); do
    gql "{\"query\":\"mutation { podTerminate(input:{podId:\\\"$ID\\\"}) }\"}" >/dev/null 2>&1
    gql '{"query":"query { myself { pods { id } } }"}' 2>/dev/null | grep -q '"pods"' && \
      ! gql '{"query":"query { myself { pods { id } } }"}' 2>/dev/null | grep -q "$ID" && { echo "pod $ID deleted (verified)"; return; }
    sleep 30
  done; echo "WARNING: pod $ID may still be running"; }
trap kill_pod EXIT
for i in $(seq 1 40); do
  EP=$(gql "{\"query\":\"query { pod(input:{podId:\\\"$ID\\\"}) { runtime { ports { ip isIpPublic privatePort publicPort } } } }\"}" |
       python3 -c "import sys,json;p=(json.load(sys.stdin)['data']['pod'] or {}).get('runtime') or {};print(next((f\"{x['ip']} {x['publicPort']}\" for x in p.get('ports') or [] if x['privatePort']==22 and x['isIpPublic']),''))")
  [ -n "$EP" ] && break; sleep 15
done
[ -z "$EP" ] && { echo "no ssh endpoint"; exit 1; }
IP=${EP% *}; PORT=${EP#* }; O=(-o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o BatchMode=yes -i $HOME/.ssh/id_ed25519)
t0=$(date +%s); until ssh $O -p $PORT root@$IP true </dev/null 2>/dev/null; do
  [ $(( $(date +%s) - t0 )) -gt 600 ] && { echo "ssh never came up in 10 min"; exit 1; }; sleep 10; done
# the command travels as a file (no shell-quoting through ssh), wrapped with start/exit markers
printf '%s\n' '#!/bin/bash' 'cd /root/job' 'echo JOB_STARTED >> job.log' "$CMD" > $DIR/.job_cmd.sh
ssh $O -p $PORT root@$IP 'mkdir -p /root/job' </dev/null && scp -q $O -P $PORT -r $DIR/. root@$IP:/root/job/
ssh $O -p $PORT root@$IP 'cd /root/job && nohup bash -c "bash .job_cmd.sh; echo JOB_EXIT \$? >> job.log" >> job.log 2>&1 < /dev/null &' </dev/null
sleep 20
ssh $O -p $PORT root@$IP 'grep -q JOB_STARTED /root/job/job.log' </dev/null || { echo "job did not start"; scp -q $O -P $PORT root@$IP:/root/job/job.log $DIR/ 2>/dev/null; exit 1; }
echo "job started"
end=$(( $(date +%s) + MAXMIN*60 ))
pull() { for g in $OUTS; do scp -q $O -P $PORT "root@$IP:/root/job/$g" $DIR/ 2>/dev/null; done; }
n=0
while [ $(date +%s) -lt $end ]; do
  ssh $O -p $PORT root@$IP 'grep -q "^JOB_EXIT" /root/job/job.log 2>/dev/null' </dev/null && break
  n=$((n+1))
  # every 3 min: pull partial outputs (so a timeout or a lost pod keeps what was done) and note progress
  if [ $((n % 3)) = 0 ]; then pull; echo "[$(date +%H:%M)] $(tail -1 $DIR/job.log 2>/dev/null | cut -c1-160)"; fi
  sleep 60
done
# final pull: retry while job.log can't be fetched (the Mac's network drops now and then), at most ~10 min
for t in $(seq 1 20); do
  rm -f $DIR/.pulled; scp -q $O -P $PORT root@$IP:/root/job/job.log $DIR/job.log.new 2>/dev/null && mv $DIR/job.log.new $DIR/job.log && touch $DIR/.pulled
  [ -f $DIR/.pulled ] && { pull; break; }; sleep 30
done
grep "^JOB_EXIT" $DIR/job.log 2>/dev/null || echo "JOB_TIMEOUT after $MAXMIN min"
