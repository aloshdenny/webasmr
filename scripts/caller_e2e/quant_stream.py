#!/usr/bin/env python3
"""Make a bitsandbytes-NF4 checkpoint from a bf16 HF repo one shard at a time, so a 27B model (54 GB) can be
converted on a box with ~25 GB of free disk. Output loads with AutoModelForCausalLM like any pre-quantized bnb repo.

  python quant_stream.py HemmingwayAI/Hemmingway-1.5 D:\\t2a\\models\\hemm15-nf4
Quantized: attention q/k/v/o, MLP gate/up/down, linear_attn in_proj_z/out_proj. Kept in bf16, as in unsloth's Qwen3.8
bnb build: embeddings, lm_head, norms, conv1d, linear_attn in_proj_qkv/a/b. MTP weights are dropped (text-only use).
"""
import json, os, re, shutil, sys
import torch, bitsandbytes.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file

QUANT = re.compile(r"\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_z|out_proj)\.weight$")
SKIP_MODULES = ["lm_head", "model.visual", r".*\.visual\..*", "in_proj_a", "in_proj_b", "in_proj_qkv", "mtp"]


def main():
    repo, out = sys.argv[1], sys.argv[2]
    tmp = out + "_src"; os.makedirs(out, exist_ok=True); os.makedirs(tmp, exist_ok=True)
    idx = json.load(open(hf_hub_download(repo, "model.safetensors.index.json", local_dir=tmp)))
    shards = sorted(set(idx["weight_map"].values())); new_map = {}
    for n, sh in enumerate(shards):
        dst = os.path.join(out, sh)
        if os.path.exists(dst + ".done"):
            new_map.update(json.load(open(dst + ".done"))); continue
        p = hf_hub_download(repo, sh, local_dir=tmp); sd = {}
        with safe_open(p, "pt") as f:
            for k in f.keys():
                if k.startswith("mtp.") or ".mtp." in k: continue
                t = f.get_tensor(k)
                if QUANT.search(k) and t.dim() == 2:
                    q, st = F.quantize_4bit(t.to("cuda", torch.bfloat16), blocksize=64, quant_type="nf4",
                                            compress_statistics=True, quant_storage=torch.uint8)
                    sd[k] = q.cpu()
                    for sk, sv in st.as_dict(packed=True).items(): sd[f"{k}.{sk}"] = sv.cpu()
                else:
                    sd[k] = t.to(torch.bfloat16) if t.is_floating_point() else t
        save_file(sd, dst, metadata={"format": "pt"})
        m = {k: sh for k in sd}; new_map.update(m); json.dump(m, open(dst + ".done", "w"))
        os.remove(p); print(f"shard {n + 1}/{len(shards)} {sh}: {len(sd)} tensors", flush=True)
        torch.cuda.empty_cache()
    json.dump({"metadata": {}, "weight_map": new_map}, open(os.path.join(out, "model.safetensors.index.json"), "w"))
    for fn in ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
               "special_tokens_map.json", "vocab.json", "merges.txt"]:
        try: shutil.copy(hf_hub_download(repo, fn, local_dir=tmp), os.path.join(out, fn))
        except Exception: pass
    c = json.load(open(os.path.join(out, "config.json")))
    c["quantization_config"] = {"quant_method": "bitsandbytes", "load_in_4bit": True, "load_in_8bit": False,
                                "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True,
                                "bnb_4bit_compute_dtype": "bfloat16", "bnb_4bit_quant_storage": "uint8",
                                "llm_int8_skip_modules": SKIP_MODULES, "_load_in_4bit": True, "_load_in_8bit": False}
    json.dump(c, open(os.path.join(out, "config.json"), "w"), indent=1)
    for fn in os.listdir(out):
        if fn.endswith(".done"): os.remove(os.path.join(out, fn))
    shutil.rmtree(tmp, ignore_errors=True); print("QUANT_DONE", out, flush=True)


if __name__ == "__main__": main()
