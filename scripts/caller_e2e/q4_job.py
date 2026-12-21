"""Qwen4-35B-A3B caller-model pipeline on the research PC, one resumable step at a time (each step leaves a .done marker;
research_wd.ps1 relaunches this if it dies). Steps: wait for conversion -> sanity -> e2e test of the base model ->
v2 LoRA training in bursts -> e2e test with the adapter. Log: D:\\t2a\\q4\\job.log"""
import os, subprocess, sys, time
Q, E2E, V2 = r"D:\t2a\q4", r"D:\t2a\caller_e2e", r"D:\t2a\caller_v2"
MODEL = os.path.join(Q, "Qwen4-35B-A3B-offload"); RUN = os.path.join(Q, "runs", "v2")
PY = r"D:\t2a\venv-llm\Scripts\python.exe"
ENV = dict(os.environ, PYTHONPATH=r"D:\t2a\tf-latest", PYTHONUTF8="1", HF_HOME=r"D:\t2a\hf",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
TRAIN_LIMIT = int(os.environ.get("Q4_TRAIN_LIMIT", "2000"))
log = open(os.path.join(Q, "job.log"), "a", encoding="utf-8", buffering=1)
def say(*a): print(time.strftime("%F %T"), *a, file=log, flush=True)
def done(name): return os.path.exists(os.path.join(Q, name + ".done"))
def mark(name): open(os.path.join(Q, name + ".done"), "w").close(); say("STEP_DONE", name)

def run(name, args, cwd, ok_marker, attempts=3):
    for k in range(attempts):
        say("START", name, "try", k + 1)
        out = os.path.join(Q, f"{name}.log")
        start = os.path.getsize(out) if os.path.exists(out) else 0
        with open(out, "a", encoding="utf-8") as fh:
            rc = subprocess.call([PY, "-u", *args], cwd=cwd, env=ENV, stdout=fh, stderr=subprocess.STDOUT)
        with open(out, "rb") as fh: fh.seek(start); text = fh.read().decode("utf-8", "replace")  # this attempt only
        if ok_marker in text: return text
        say("FAILED", name, "rc", rc, "tail:", text[-400:].replace("\n", " | "))
        time.sleep(60)
    say("GIVING_UP", name); sys.exit(1)

while "CONVERT_DONE" not in open(os.path.join(Q, "convert.log"), encoding="utf-8", errors="replace").read():
    time.sleep(120)
if not done("sanity"):
    t = run("sanity", [os.path.join(Q, "q4_offload.py"), MODEL], Q, "SANITY_GEN")
    say([l for l in t.splitlines() if l.startswith(("Q4_LOADED", "SANITY"))]); mark("sanity")
if not done("gen_base"):
    run("gen_base", [os.path.join(Q, "gen_local.py"), "--model", MODEL, "--tag", "qwen4_35b_a3b", "--n", "40"], E2E, "GEN_DONE")
    mark("gen_base")
MID = os.path.join(RUN, "checkpoint-60")                 # halfway check: decides whether the rest of training is worth it
if not done("gen_s60") and os.path.exists(os.path.join(MID, "adapter_model.safetensors")):
    run("gen_s60", [os.path.join(Q, "gen_local.py"), "--model", MODEL, "--adapter", MID,
                    "--tag", "qwen4_35b_a3b_v2_s60", "--n", "40"], E2E, "GEN_DONE")
    mark("gen_s60")
if not done("train"):
    while True:  # 2-hour bursts; each resumes from the latest checkpoint
        t = run("train", [os.path.join(Q, "train_q4.py"), "--model", MODEL, "--data", os.path.join(V2, "train_inputs.jsonl"),
                          "--out", RUN, "--limit", str(TRAIN_LIMIT), "--max-minutes", "120"], Q, "TRAIN_")
        if "TRAIN_DONE" in t: break
    mark("train")
if not done("gen_v2"):
    run("gen_v2", [os.path.join(Q, "gen_local.py"), "--model", MODEL, "--adapter", os.path.join(RUN, "final"),
                   "--tag", "qwen4_35b_a3b_v2", "--n", "40"], E2E, "GEN_DONE")
    mark("gen_v2")
open(os.path.join(Q, "job.done"), "w").close(); say("JOB_DONE")
