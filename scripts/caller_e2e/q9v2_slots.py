"""Rerun the 9B v2+fills e2e with the slot-count lock (ng8_slots), on a shared GPU: wait for 12 GB free, retry, resume."""
import os, subprocess, time
W = r"D:\t2a\q9v2"; PY = r"D:\t2a\venv-llm\Scripts\python.exe"; LOG = r"D:\t2a\q4\job.log"
ENV = dict(os.environ, PYTHONPATH=r"D:\t2a\tf-latest;" + W, PYTHONUTF8="1", USE_HUB_KERNELS="NO", HF_HOME=r"D:\t2a\hf",
           HF_HUB_OFFLINE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
def free():
    try: return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]).split()[0])
    except Exception: return 0
for k in range(40):
    while free() < 12000: time.sleep(60)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(f"slots try {k} free={free()}\n"); fh.flush()
        rc = subprocess.call([PY, "-u", os.path.join(W, "gen_sweep.py"), "--model", "Qwen/Qwen3.5-9B", "--quant", "nf4",
                              "--adapter", os.path.join(W, "runs", "v2fills", "final"), "--tag", "q9v2fills", "--cfgs", "ng8_slots",
                              "--no-math-sdpa", "--inputs", r"D:\t2a\caller_e2e\e2e_inputs.jsonl"], cwd=W, env=ENV, stdout=fh, stderr=subprocess.STDOUT)
    if rc == 0:
        open(r"D:\t2a\q4\job.done", "w").write("slots"); open(LOG, "a").write("SLOTS_DONE\n"); break
    time.sleep(120)
