#!/usr/bin/env python3
"""9B caller v2 on the research PC, one resumable step at a time (research_wd.ps1 relaunches it via D:\\t2a\\q4\\job.cmd).
Steps: teacher fills for open slots (9B v1 LoRA) -> screen/clean -> v2 LoRA on real replies + fills -> e2e test with ng8.
Status lines go to D:\\t2a\\q4\\job.log (the watchdog shows its last line); job.done there ends the watchdog's relaunches."""
import os, subprocess, sys, time
W, Q, V2, E2E = r"D:\t2a\q9v2", r"D:\t2a\q4", r"D:\t2a\caller_v2", r"D:\t2a\caller_e2e"
PY = r"D:\t2a\venv-llm\Scripts\python.exe"
BASE, N = "Qwen/Qwen3.5-9B", 2200
RUN = os.path.join(W, "runs", "v2fills")
ENV = dict(os.environ, PYTHONPATH=r"D:\t2a\tf-latest;" + W, PYTHONUTF8="1", USE_HUB_KERNELS="NO", HF_HOME=r"D:\t2a\hf",
           HF_TOKEN_PATH=r"D:\t2a\keys\hf_token", HF_HUB_DISABLE_PROGRESS_BARS="1", HF_XET_CHUNK_CACHE_SIZE_BYTES="0",
           T2A_PROJECT=os.path.join(W, "screens"))
log = open(os.path.join(Q, "job.log"), "a", encoding="utf-8")
def say(*a): print(time.strftime("%F %T"), "q9v2", *a, file=log, flush=True)
def done(name): return os.path.exists(os.path.join(W, name + ".done"))
def mark(name): open(os.path.join(W, name + ".done"), "w").close(); say("STEP_DONE", name)

def run(name, args, ok_marker, attempts=3):
    for k in range(attempts):
        say("START", name, "try", k + 1)
        out = os.path.join(W, f"{name}.log")
        start = os.path.getsize(out) if os.path.exists(out) else 0
        with open(out, "a", encoding="utf-8") as fh:
            rc = subprocess.call([PY, "-u", *args], cwd=W, env=ENV, stdout=fh, stderr=subprocess.STDOUT)
        with open(out, "rb") as fh: fh.seek(start); text = fh.read().decode("utf-8", "replace")
        if ok_marker in text: return text
        say("FAILED", name, "rc", rc, "tail:", text[-400:].replace("\n", " | "))
        time.sleep(60)
    say("GIVING_UP", name); sys.exit(1)

if not done("fills"):
    run("fills", [os.path.join(W, "q9v2_fills.py"), "--model", BASE, "--quant", "nf4", "--adapter", os.path.join(W, "teacher"),  # local snapshot of aoxo/t2a-qwen3.5-9b (peft 0.22 + hub 2.8 cannot fetch a hub subfolder here)
                  "--subfolder", "v1-step300", "--data", os.path.join(V2, "train_inputs.jsonl"), "--n", str(N),
                  "--out", os.path.join(W, "fills_raw.jsonl")], "FILLS_DONE", attempts=6)
    mark("fills")
if not done("clean"):
    t = run("clean", [os.path.join(W, "q9v2_clean.py"), "--raw", os.path.join(W, "fills_raw.jsonl"),
                      "--data", os.path.join(V2, "train_inputs.jsonl"), "--fills", os.path.join(W, "fills.jsonl"),
                      "--calls", os.path.join(W, "train_filled.jsonl")], "CLEAN_DONE")
    say([l for l in t.splitlines() if l.startswith("CLEAN_STATS")]); mark("clean")
if not done("train"):
    run("train", [os.path.join(W, "train_v2.py"), "--model", BASE, "--quant", "nf4", "--data", os.path.join(W, "train_filled.jsonl"),
                  "--fills", os.path.join(W, "fills.jsonl"), "--out", RUN, "--max-len", "6144", "--save-steps", "10"],
        "TRAIN_DONE", attempts=8)
    mark("train")
if not done("e2e"):
    run("e2e", [os.path.join(W, "gen_sweep.py"), "--model", BASE, "--quant", "nf4", "--adapter", os.path.join(RUN, "final"),
                "--tag", "q9v2fills", "--cfgs", "ng8", "--inputs", os.path.join(E2E, "e2e_inputs.jsonl")], "SWEEP_DONE")
    mark("e2e")
open(os.path.join(Q, "job.done"), "w").close(); say("JOB_DONE")
