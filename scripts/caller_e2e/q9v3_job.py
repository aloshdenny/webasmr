#!/usr/bin/env python3
"""9B caller v3 on the research PC: v2's 1,713 filled ASMR calls + 1,713 two-sided SwDA calls (train_mix_v3.jsonl),
then the e2e test with the slot-count lock (ng8_slots), then backup to gated HF. Resumable, one step at a time,
relaunched by research_wd.ps1 via D:\\t2a\\q4\\job.cmd; job.done there ends the relaunches.
The 4090 is shared, so each training attempt waits for 20 GB free (training peaks at ~35 GB with Windows shared memory)."""
import os, subprocess, sys, time
W, Q, SWB, E2E = r"D:\t2a\q9v2", r"D:\t2a\q4", r"D:\t2a\swb", r"D:\t2a\caller_e2e"
PY = r"D:\t2a\venv-llm\Scripts\python.exe"
BASE = "Qwen/Qwen3.5-9B"; RUN = os.path.join(W, "runs", "v3swb"); TAG = "q9v3swb"
ENV = dict(os.environ, PYTHONPATH=r"D:\t2a\tf-latest;" + W, PYTHONUTF8="1", USE_HUB_KERNELS="NO", HF_HOME=r"D:\t2a\hf",
           HF_TOKEN_PATH=r"D:\t2a\keys\hf_token", HF_HUB_DISABLE_PROGRESS_BARS="1", HF_XET_CHUNK_CACHE_SIZE_BYTES="0",
           T2A_PROJECT=os.path.join(W, "screens"))  # training env = v2's exactly (expandable_segments: +20 GB shared-memory paging on Windows)
log = open(os.path.join(Q, "job.log"), "a", encoding="utf-8")
def say(*a): print(time.strftime("%F %T"), "q9v3", *a, file=log, flush=True)
def done(name): return os.path.exists(os.path.join(W, "v3_" + name + ".done"))
def mark(name): open(os.path.join(W, "v3_" + name + ".done"), "w").close(); say("STEP_DONE", name)
def free():
    try: return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]).split()[0])
    except Exception: return 0

def run(name, args, ok_marker, attempts=3, need_mib=0, env=None):
    for k in range(attempts):
        while free() < need_mib: say("WAIT_GPU", name, "free", free()); time.sleep(300)
        say("START", name, "try", k + 1)
        out = os.path.join(W, f"v3_{name}.log")
        start = os.path.getsize(out) if os.path.exists(out) else 0
        with open(out, "a", encoding="utf-8") as fh:
            rc = subprocess.call([PY, "-u", *args], cwd=W, env=env or ENV, stdout=fh, stderr=subprocess.STDOUT)
        with open(out, "rb") as fh: fh.seek(start); text = fh.read().decode("utf-8", "replace")
        if ok_marker in text: return text
        say("FAILED", name, "rc", rc, "tail:", text[-400:].replace("\n", " | "))
        time.sleep(120)
    say("GIVING_UP", name); sys.exit(1)

if not done("train"):
    run("train", [os.path.join(W, "train_v2.py"), "--model", BASE, "--quant", "nf4", "--data", os.path.join(SWB, "train_mix_v3.jsonl"),
                  "--fills", os.path.join(W, "fills.jsonl"), "--out", RUN, "--max-len", "6144", "--save-steps", "10"],
        "TRAIN_DONE", attempts=12, need_mib=20000)
    mark("train")
if not done("e2e"):
    run("e2e", [os.path.join(W, "gen_sweep.py"), "--model", BASE, "--quant", "nf4", "--adapter", os.path.join(RUN, "final"),
                "--tag", TAG, "--cfgs", "ng8_slots", "--no-math-sdpa", "--inputs", os.path.join(E2E, "e2e_inputs.jsonl")],
        "SWEEP_DONE", attempts=6, need_mib=12000, env=dict(ENV, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"))
    mark("e2e")
if not done("backup"):
    from huggingface_hub import HfApi
    os.environ.update({k: ENV[k] for k in ("HF_HOME", "HF_TOKEN_PATH")})
    api = HfApi(); assert api.dataset_info("aoxo/t2a-research-pc").gated == "manual"
    api.upload_folder(repo_id="aoxo/t2a-research-pc", repo_type="dataset", folder_path=os.path.join(RUN, "final"),
                      path_in_repo="caller_v2/q9v3swb/final", commit_message="9B v3 (ASMR fills + SwDA) adapter")
    for f in (f"gen_{TAG}_ng8_slots.jsonl", "v3_train.log", "v3_e2e.log"):
        api.upload_file(path_or_fileobj=os.path.join(W, f), path_in_repo=f"caller_v2/q9v3swb/{f}", repo_id="aoxo/t2a-research-pc",
                        repo_type="dataset", commit_message="9B v3 e2e")
    mark("backup")
open(os.path.join(Q, "job.done"), "w").close(); say("JOB_DONE")
