#!/usr/bin/env python3
"""Pod side: fill the caller slots of e2e_inputs.jsonl with base and LoRA-tuned models (transformers + PEFT, one call
at a time so Gated-DeltaNet padding never matters). Writes gen_<tag>.jsonl per variant; resumable per record.

  python gen.py Qwen/Qwen3.5-9B adapters/q9   # -> gen_qwen3.5-9b_base.jsonl, gen_qwen3.5-9b_lora.jsonl
Every variant gets the no-thinking prompt. (The default template opens a <think> block, and the LoRAs answer it with a
"Thinking Process" instead of slot lines: this invalidated the first 9B run, 2026-12-18.)
"""
import json, os, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def run(model, tok, rows, tag, think_kw):
    path = f"gen_{tag}.jsonl"
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    with open(path, "a") as f:
        for r in rows:
            if r["id"] in done: continue
            text = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True, **think_kw)
            ids = tok(text, return_tensors="pt").input_ids.cuda()
            n = len(r["refs"]); t0 = time.time()
            torch.manual_seed(0)
            with torch.no_grad():
                o = model.generate(ids, max_new_tokens=min(2500, 40 * n + 200), do_sample=True, temperature=0.7,
                                   top_p=0.95, pad_token_id=tok.eos_token_id)
            out = tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True)
            f.write(json.dumps({"id": r["id"], "tag": tag, "prompt_tokens": ids.shape[1], "new_tokens": o.shape[1] - ids.shape[1],
                                "secs": round(time.time() - t0, 1), "out": out}, ensure_ascii=False) + "\n"); f.flush()
            print(f"{tag} {r['id']} {ids.shape[1]}+{o.shape[1] - ids.shape[1]} tok {time.time() - t0:.0f}s", flush=True)


def main():
    M, adapter = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None
    short = M.split("/")[-1].lower()
    rows = [json.loads(l) for l in open("e2e_inputs.jsonl")]
    tok = AutoTokenizer.from_pretrained(M)
    model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
    run(model, tok, rows, f"{short}_base", {"enable_thinking": False})
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).eval()
        run(model, tok, rows, f"{short}_lora", {"enable_thinking": False})
    print("GEN_DONE", short, flush=True)


if __name__ == "__main__": main()
