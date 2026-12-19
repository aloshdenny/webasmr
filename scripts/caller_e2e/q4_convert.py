"""Qwen4-35B-A3B -> offload-friendly local copy, one source shard at a time (D: is small).

Layout written to OUT:
  experts/L{ii}.{gate_up|down}.safetensors  NF4 (bitsandbytes, blocksize 64, no double-quant) packed per expert:
                                            q [256, bytes_per_expert] uint8, absmax [256, blocks_per_expert] fp16
                                            -> any subset of experts can be copied to the GPU as one contiguous slice
  ngram/shard_{jjj}.q.npy / .s.npy          n-gram table rows, int8 with one fp16 scale per row (np.load(mmap_mode='r'))
  rest/{shard}.safetensors                  everything else, bf16 (keys renamed to Qwen4MoeForCausalLM's: model.*)
MTP and vision weights are dropped. Each finished source shard gets a .done marker, so a restart resumes. When D: is
too full for the next shard the script waits (WAIT_DISK) for space to come free instead of failing.
Usage: python q4_convert.py [OUT]"""
import gc, json, os, re, shutil, sys, time
import numpy as np, torch
import bitsandbytes.functional as BF
from safetensors import safe_open
from safetensors.torch import save_file
from huggingface_hub import hf_hub_download, HfApi

REPO = "Qwen/Qwen4-35B-A3B"
OUT = sys.argv[1] if len(sys.argv) > 1 else r"D:\t2a\q4\Qwen4-35B-A3B-offload"
SRC = OUT + "_src"
MARGIN_GB = 5.0
for d in ("experts", "ngram", "rest", "done"): os.makedirs(os.path.join(OUT, d), exist_ok=True)
os.makedirs(SRC, exist_ok=True)

def free_gb(): return shutil.disk_usage(OUT).free / 1e9
def say(*a): print(time.strftime("%F %T"), *a, flush=True)

for fn in ("config.json", "generation_config.json", "model.safetensors.index.json", "tokenizer-compat/tokenizer.json",
           "tokenizer-compat/tokenizer_config.json", "tokenizer-compat/chat_template.jinja", "tokenizer-compat/vocab.json",
           "tokenizer-compat/merges.txt"):
    p = os.path.join(OUT, fn)
    if not os.path.exists(p):
        q = hf_hub_download(REPO, fn, local_dir=SRC); os.makedirs(os.path.dirname(p), exist_ok=True); shutil.copy(q, p)
idx = json.load(open(os.path.join(OUT, "model.safetensors.index.json")))["weight_map"]
sizes = {s.rfilename: s.size for s in HfApi().model_info(REPO, files_metadata=True).siblings}
shards = sorted(set(idx.values()))
has_ngram = {s: any("ngram_embedding" in k and v == s for k, v in idx.items()) for s in shards}
shards.sort(key=lambda s: (has_ngram[s], s))          # n-gram shards last: by then the move job has freed more of D:

def out_estimate(s):
    keys = [k for k, v in idx.items() if v == s]
    if any("ngram_embedding" in k for k in keys): return sizes[s] * 0.52
    if any(".experts." in k for k in keys): return sizes[s] * 0.56
    return sizes[s]

EXP = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$")
NG = re.compile(r"ngram_embedding\.shard_(\d+)\.weight$")
for i, s in enumerate(shards):
    mark = os.path.join(OUT, "done", s + ".done")
    if os.path.exists(mark): continue
    need = (sizes[s] + out_estimate(s)) / 1e9 + MARGIN_GB
    while free_gb() < need:
        say(f"WAIT_DISK {s}: need {need:.1f} GB free, have {free_gb():.1f}"); time.sleep(300)
    t0 = time.time(); path = hf_hub_download(REPO, s, local_dir=SRC)
    say(f"[{i+1}/{len(shards)}] {s} downloaded {sizes[s]/1e9:.1f} GB in {time.time()-t0:.0f}s")
    rest = {}
    with safe_open(path, "pt") as f:
        for k in f.keys():
            if k.startswith("mtp.") or ".visual." in k or k.startswith("model.visual"): continue
            t = f.get_tensor(k)
            m = EXP.match(k)
            if m:
                L, name = int(m.group(1)), ("gate_up" if m.group(2) == "gate_up_proj" else "down")
                E = t.shape[0]; per = t[0].numel()
                assert per % 64 == 0
                q, st = BF.quantize_4bit(t.to("cuda", torch.bfloat16).contiguous(), blocksize=64, quant_type="nf4",
                                         compress_statistics=False, quant_storage=torch.uint8)
                save_file({"q": q.view(E, per // 2).cpu(), "absmax": st.absmax.view(E, per // 64).to(torch.float16).cpu()},
                          os.path.join(OUT, "experts", f"L{L:02d}.{name}.safetensors"),
                          metadata={"shape": json.dumps(list(t.shape)), "blocksize": "64", "quant_type": "nf4"})
                del q, st; continue
            m = NG.search(k)
            if m:
                j = int(m.group(1)); x = t.to("cuda", torch.float32)
                sc = (x.abs().amax(dim=1) / 127.0).clamp_min(1e-8)
                qi = torch.round(x / sc[:, None]).clamp_(-127, 127).to(torch.int8)
                np.save(os.path.join(OUT, "ngram", f"shard_{j:03d}.q.npy"), qi.cpu().numpy())
                np.save(os.path.join(OUT, "ngram", f"shard_{j:03d}.s.npy"), sc.to(torch.float16).cpu().numpy())
                del x, sc, qi; continue
            rest[k.replace("model.language_model.", "model.")] = t.to(torch.bfloat16) if t.is_floating_point() else t
    if rest: save_file(rest, os.path.join(OUT, "rest", s.replace(".safetensors", "") + ".safetensors"))
    del rest; gc.collect(); torch.cuda.empty_cache()
    os.remove(path)
    for r, ds, fs in os.walk(os.path.join(SRC, ".cache")):
        for fn in fs:
            if fn.startswith(s):
                try: os.remove(os.path.join(r, fn))
                except OSError: pass
    open(mark, "w").close()
    say(f"[{i+1}/{len(shards)}] {s} converted; free {free_gb():.1f} GB")
say("CONVERT_DONE")
