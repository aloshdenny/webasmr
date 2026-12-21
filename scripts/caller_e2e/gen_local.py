#!/usr/bin/env python3
"""Research-PC (single RTX 4090) version of gen.py: one model variant per run, optional 4-bit loading, same prompts,
sampling and output format, so score.py compares it directly with the pod runs.

  python gen_local.py --model unsloth/Qwen3.8-27B-unsloth-bnb-4bit --tag q27_base_nf4
  python gen_local.py --model HemmingwayAI/Hemmingway-1.5 --quant nf4 --tag hemm15_nf4
  python gen_local.py --model ... --adapter path/or/repo --subfolder v1-step50 --tag q27_lora_nf4
  python gen_local.py --model D:/t2a/q4/Qwen4-35B-A3B-offload --tag qwen4_35b_a3b   (offloaded MoE, see q4_offload.py)
"""
import argparse, json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def load(a):
    if os.path.isdir(os.path.join(a.model, "experts")):  # q4_convert.py layout: offloaded Qwen4 MoE
        import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from q4_offload import load_q4
        m, _ = load_q4(a.model, resident=a.resident if a.resident == "auto" else int(a.resident))
        if a.adapter:
            from peft import PeftModel
            m = PeftModel.from_pretrained(m, a.adapter, subfolder=a.subfolder or None)
        return m.eval()
    kw = dict(dtype=torch.bfloat16, device_map="cuda", trust_remote_code=a.trust)
    if a.quant == "nf4":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
                                                       llm_int8_skip_modules=["lm_head", "visual", "in_proj_a", "in_proj_b", "in_proj_qkv", "mtp"])
    elif a.quant == "int8":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    try:
        m = AutoModelForCausalLM.from_pretrained(a.model, attn_implementation="sdpa", **kw)
    except (ValueError, KeyError) as e:  # multimodal-only auto class (e.g. Gemma 4 unified)
        print("CausalLM load failed, trying ImageTextToText:", str(e)[:200], flush=True)
        from transformers import AutoModelForImageTextToText
        m = AutoModelForImageTextToText.from_pretrained(a.model, attn_implementation="sdpa", **kw)
    if a.adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, a.adapter, subfolder=a.subfolder or None)
    return m.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True); p.add_argument("--tag", required=True)
    p.add_argument("--adapter"); p.add_argument("--subfolder"); p.add_argument("--quant", default="none", choices=["none", "nf4", "int8"])
    p.add_argument("--n", type=int, default=40); p.add_argument("--trust", action="store_true")
    p.add_argument("--inputs", default="e2e_inputs.jsonl")
    p.add_argument("--resident", default="auto", help="q4 offload: expert layers kept on the GPU (auto = fill to headroom)")
    a = p.parse_args()
    rows = [json.loads(l) for l in open(a.inputs, encoding="utf-8")][:a.n]
    q4 = os.path.isdir(os.path.join(a.model, "experts"))
    tok = AutoTokenizer.from_pretrained(os.path.join(a.model, "tokenizer-compat")) if q4 else AutoTokenizer.from_pretrained(a.adapter if a.adapter and os.path.isdir(a.adapter) and
                                        os.path.exists(os.path.join(a.adapter, "tokenizer_config.json")) else a.model,
                                        trust_remote_code=a.trust)
    model = load(a)
    path = f"gen_{a.tag}.jsonl"
    done = {json.loads(l)["id"] for l in open(path, encoding="utf-8")} if os.path.exists(path) else set()
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            if r["id"] in done: continue
            try: text = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError: text = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
            ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
            n = len(r["refs"]); t0 = time.time(); torch.manual_seed(0)
            with torch.no_grad():
                o = model.generate(ids, max_new_tokens=min(2500, 40 * n + 200), do_sample=True, temperature=0.7, top_p=0.95,
                                   pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
            out = tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True)
            f.write(json.dumps({"id": r["id"], "tag": a.tag, "prompt_tokens": ids.shape[1], "new_tokens": o.shape[1] - ids.shape[1],
                                "secs": round(time.time() - t0, 1), "out": out}, ensure_ascii=False) + "\n"); f.flush()
            print(f"{a.tag} {r['id']} {ids.shape[1]}+{o.shape[1] - ids.shape[1]} tok {time.time() - t0:.0f}s "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
    print("GEN_DONE", a.tag, flush=True)


if __name__ == "__main__": main()
