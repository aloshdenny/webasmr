#!/usr/bin/env python3
"""Supervise a long RunPod training run from the Mac (the only machine with keys).

- Creates a pod (GPU list tried cheapest-first, community then secure), copies <dir> to /root/job, starts <cmd>.
- Every --sync-min: copies the newest out/checkpoint-* and train.log back, uploads the checkpoint to a private HF repo
  (Keychain token; the pod never gets an HF token), and records spend.
- If the pod dies or stops answering for --dead-min, deletes it, creates a new one, restores the last checkpoint into
  /root/job/out and restarts <cmd> (which must resume from out/). Up to --max-restarts.
- Stops when <cmd> writes TRAIN_DONE / exits, or when spend reaches --max-usd. The pod is always deleted at the end.

  python runpod_train.py --name t2a-caller-v1 --gpus "NVIDIA H100 PCIe,NVIDIA H100 NVL" --dir job/ \
      --cmd "bash run.sh" --hf-repo aoxo/t2a-caller-lora --max-usd 30
"""
import argparse, json, os, shlex, subprocess, sys, time, urllib.request
from pathlib import Path

KEY = Path("~/.config/runpod/api_key2").expanduser().read_text().strip()
PUB = Path("~/.ssh/id_ed25519.pub").expanduser().read_text().strip()
SSHO = ["-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=20", "-o", "BatchMode=yes", "-i",
        str(Path("~/.ssh/id_ed25519").expanduser())]


def log(m): print(time.strftime("%F %T"), m, flush=True)


def gql(q, v=None):
    req = urllib.request.Request(f"https://api.runpod.io/graphql?api_key={KEY}", json.dumps({"query": q, "variables": v or {}}).encode(),
                                 {"content-type": "application/json", "User-Agent": "t2a-client"})
    return json.load(urllib.request.urlopen(req, timeout=60))


def create(a):
    q = "mutation($in: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $in) { id costPerHr } }"
    for gpu in a.gpus.split(","):
        for cloud in a.clouds.split(","):
            inp = {"cloudType": cloud, "gpuCount": 1, "gpuTypeId": gpu.strip(), "name": a.name, "imageName": a.image,
                   "containerDiskInGb": a.disk, "volumeInGb": 0, "ports": "22/tcp", "supportPublicIp": True, "startSsh": True,
                   "env": [{"key": "PUBLIC_KEY", "value": PUB}]}
            d = (gql(q, {"in": inp}).get("data") or {}).get("podFindAndDeployOnDemand")
            if d: log(f"pod {d['id']} {gpu}/{cloud} ${d['costPerHr']}/h"); return d["id"], float(d["costPerHr"])
    return None, 0.0


def endpoint(pid):
    q = 'query($id: String!) { pod(input:{podId:$id}) { desiredStatus runtime { ports { ip isIpPublic privatePort publicPort } } } }'
    p = (gql(q, {"id": pid}).get("data") or {}).get("pod")
    if not p: return None, "GONE"
    for x in ((p.get("runtime") or {}).get("ports") or []):
        if x["privatePort"] == 22 and x["isIpPublic"]: return (x["ip"], x["publicPort"]), p["desiredStatus"]
    return None, p["desiredStatus"]


def terminate(pid):
    """Retry until RunPod no longer lists the pod (a lost request would leave it billing)."""
    for _ in range(120):
        try:
            gql('mutation($id: String!) { podTerminate(input:{podId:$id}) }', {"id": pid})
            pods = gql("query { myself { pods { id } } }")["data"]["myself"]["pods"]
            if all(p["id"] != pid for p in pods): log(f"pod {pid} deleted (verified)"); return
        except Exception as e: log(f"terminate retry: {str(e)[:100]}")
        time.sleep(30)
    log(f"WARNING: pod {pid} may still be running")


def ssh(ep, cmd, timeout=120):
    try:
        return subprocess.run(["ssh", *SSHO, "-p", str(ep[1]), f"root@{ep[0]}", cmd], capture_output=True, text=True,
                              timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess([], 255, "", "timeout")


def _run(args, timeout):
    try: return subprocess.run(args, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired: return subprocess.CompletedProcess(args, 255, b"", b"timeout")


def scp_to(ep, src, dst):
    return _run(["scp", "-q", *SSHO, "-P", str(ep[1]), "-r", src, f"root@{ep[0]}:{dst}"], 3600)


def scp_from(ep, src, dst):
    return _run(["scp", "-q", *SSHO, "-P", str(ep[1]), "-r", f"root@{ep[0]}:{src}", dst], 3600)


def hf_upload(a, folder, path_in_repo):
    tok = subprocess.run(["security", "find-generic-password", "-s", "hf-t2a-nvdet-write", "-w"], capture_output=True, text=True).stdout.strip()
    from huggingface_hub import HfApi
    api = HfApi(token=tok)
    api.create_repo(a.hf_repo, private=True, exist_ok=True)
    api.upload_folder(repo_id=a.hf_repo, folder_path=str(folder), path_in_repo=path_in_repo, commit_message=f"{a.name}: {path_in_repo}")


def start(a, ep, local_ck):
    ssh(ep, "mkdir -p /root/job/out")
    scp_to(ep, f"{a.dir}/.", "/root/job/")
    if local_ck and local_ck.exists():
        scp_to(ep, str(local_ck), "/root/job/out/"); log(f"restored {local_ck.name}")
    # setsid detaches the job from the ssh session; never let a slow ssh return kill the supervisor (it would
    # delete a pod whose job is already running): check that the job wrote its marker instead
    launch = f"cd /root/job && echo JOB_START >> job.log && setsid nohup bash -c {shlex.quote(a.cmd + '; echo JOB_EXIT $? >> job.log')} >> job.log 2>&1 < /dev/null & disown"
    try: r = ssh(ep, launch, 60); log(f"started: rc={r.returncode}")
    except subprocess.TimeoutExpired: log("start: ssh timed out (job may still have started)")
    for _ in range(10):
        try:
            if ssh(ep, "grep -q JOB_START /root/job/job.log", 30).returncode == 0: log("job running"); return
        except subprocess.TimeoutExpired: pass
        time.sleep(15)
    log("WARNING: could not confirm job start")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--gpus", required=True); ap.add_argument("--dir", required=True)
    ap.add_argument("--cmd", required=True); ap.add_argument("--hf-repo", required=True)
    ap.add_argument("--clouds", default="COMMUNITY,SECURE"); ap.add_argument("--image", default="runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04")
    ap.add_argument("--disk", type=int, default=200); ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--sync-min", type=float, default=15); ap.add_argument("--dead-min", type=float, default=12)
    ap.add_argument("--max-restarts", type=int, default=3); ap.add_argument("--state", default=None)
    a = ap.parse_args()
    work = Path(a.state or f"{a.dir}/../{a.name}_state").resolve(); work.mkdir(parents=True, exist_ok=True)
    spend = json.loads((work / "spend.json").read_text())["usd"] if (work / "spend.json").exists() else 0.0
    restarts, pid = 0, None
    try:
        while restarts <= a.max_restarts:
            if spend >= a.max_usd: log(f"spend cap reached ${spend:.2f}"); break
            pid, rate = create(a)
            if not pid: log("no GPU available; retry in 10 min"); time.sleep(600); continue
            t_start = time.time(); ep = None
            while time.time() - t_start < 900:
                ep, st = endpoint(pid)
                if ep and ssh(ep, "true", 30).returncode == 0: break
                time.sleep(15)
            if not ep: log("pod never came up"); terminate(pid); pid = None; restarts += 1; continue
            cks = sorted(work.glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-", 1)[1]))
            start(a, ep, cks[-1] if cks else None)
            last_ok, last_sync, last_t = time.time(), 0.0, time.time()
            finished = False
            while True:
                time.sleep(60)
                now = time.time(); spend += rate * (now - last_t) / 3600; last_t = now
                (work / "spend.json").write_text(json.dumps({"usd": round(spend, 3)}))
                ep2, st = endpoint(pid)
                alive = ep2 is not None and ssh(ep2, "true", 30).returncode == 0
                if alive: ep, last_ok = ep2, now
                elif now - last_ok > a.dead_min * 60 or st in ("GONE", "EXITED", "TERMINATED"):
                    log(f"pod lost ({st}); restarting from last synced checkpoint"); break
                if alive and (now - last_sync > a.sync_min * 60):
                    scp_from(ep, "/root/job/train.log", str(work / "train.log")); scp_from(ep, "/root/job/job.log", str(work / "job.log"))
                    r = ssh(ep, "ls -d /root/job/out/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1")
                    ck = r.stdout.strip()
                    if ck and not (work / Path(ck).name).exists():
                        scp_from(ep, ck, str(work))
                        for old in sorted(work.glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-", 1)[1]))[:-1]:
                            subprocess.run(["rm", "-rf", str(old)])
                        try: hf_upload(a, work / Path(ck).name, f"{a.name}/{Path(ck).name}"); log(f"synced {Path(ck).name} -> HF")
                        except Exception as e: log(f"HF upload failed: {str(e)[:150]}")
                    tail = (work / "train.log").read_text(errors="ignore")[-400:] if (work / "train.log").exists() else ""
                    log(f"spend ${spend:.2f} | {tail.strip().splitlines()[-1][:160] if tail.strip() else ''}")
                    last_sync = now
                if alive and ssh(ep, "grep -q '^JOB_EXIT' /root/job/job.log").returncode == 0:
                    scp_from(ep, "/root/job/train.log", str(work / "train.log")); scp_from(ep, "/root/job/job.log", str(work / "job.log"))
                    if ssh(ep, "test -d /root/job/out/final").returncode == 0:
                        scp_from(ep, "/root/job/out/final", str(work)); hf_upload(a, work / "final", f"{a.name}/final"); log("final adapter -> HF")
                    finished = True; break
                if spend >= a.max_usd:
                    log(f"spend cap ${a.max_usd} reached: syncing and stopping")
                    r = ssh(ep, "ls -d /root/job/out/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1"); ck = r.stdout.strip()
                    if ck: scp_from(ep, ck, str(work)); hf_upload(a, work / Path(ck).name, f"{a.name}/{Path(ck).name}")
                    finished = True; break
            terminate(pid); pid = None
            if finished: break
            restarts += 1
    finally:
        if pid: terminate(pid)
        (work / "spend.json").write_text(json.dumps({"usd": round(spend, 3)}))
        log(f"SUPERVISOR_DONE spend ${spend:.2f}")


if __name__ == "__main__": main()
