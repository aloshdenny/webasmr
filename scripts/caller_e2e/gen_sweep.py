#!/usr/bin/env python3
"""Decoding sweep for the caller-slot test: load one model (+adapter) once, run the e2e prompts under several decoding
configs, write gen_<tag>_<cfg>.jsonl in gen_local.py's format so score.py compares them directly.

The penalties count only tokens the model has generated in this call, never the prompt: a standard repetition_penalty
also punishes words in the transcript, which is exactly what echo slots must copy.

  python gen_sweep.py --model models/q35-9b-nf4 --adapter models/t2a-qwen3.5-9b --subfolder v1-step300 \
      --tag qwen3.5-9b_lora_nothink_nf4 --cfgs rp115,rp130,rp115_t09
"""
import argparse, contextlib, json, os, re, sys, time
import torch
from transformers import AutoTokenizer, LogitsProcessor, LogitsProcessorList

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_local import load

CFGS = {  # name: (temperature, generated-only repetition penalty, generated-only no-repeat n-gram size)
    "rp115": (0.7, 1.15, 0), "rp130": (0.7, 1.30, 0), "rp115_t09": (0.9, 1.15, 0),
    "ng8": (0.7, 1.0, 8), "rp115_ng8": (0.7, 1.15, 8),
    "ng8_slots": (0.7, 1.0, 8),  # + SlotCount: no end-of-output before line N, end right after it
}


class GenOnly(LogitsProcessor):
    """Repetition penalty (CTRL-style) and no-repeat n-grams over generated tokens only."""
    def __init__(self, start, penalty, ngram):
        self.start, self.penalty, self.ngram = start, penalty, ngram

    def __call__(self, input_ids, scores):
        gen = input_ids[:, self.start:]
        if gen.shape[1] == 0: return scores
        if self.penalty != 1.0:
            s = torch.gather(scores, 1, gen)
            s = torch.where(s < 0, s * self.penalty, s / self.penalty)
            scores = scores.scatter(1, gen, s)
        n = self.ngram
        if n and gen.shape[1] >= n:
            for b in range(gen.shape[0]):
                g = gen[b].tolist(); prefix = tuple(g[-(n - 1):])
                banned = [g[i + n - 1] for i in range(len(g) - n + 1) if tuple(g[i:i + n - 1]) == prefix]
                if banned: scores[b, banned] = -float("inf")
        return scores


class SlotCount(LogitsProcessor):
    """The call's slot count N is known: block end-of-output until N numbered lines are written, then end."""
    def __init__(self, tok, start, n, stop_ids):
        self.tok, self.start, self.n, self.stop = tok, start, n, list(stop_ids)

    def __call__(self, input_ids, scores):
        for b in range(input_ids.shape[0]):
            text = self.tok.decode(input_ids[b, self.start:], skip_special_tokens=True)
            done = len(re.findall(r"(?m)^\s*\d+\s*:", text))
            if done >= self.n and text.endswith("\n"):          # line N finished: end here
                keep = scores[b, self.stop].clone(); scores[b] = -float("inf"); scores[b, self.stop] = keep.clamp(min=0)
            elif done < self.n or not text.endswith("\n"):
                scores[b, self.stop] = -float("inf")
        return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True); p.add_argument("--tag", required=True); p.add_argument("--cfgs", required=True)
    p.add_argument("--adapter"); p.add_argument("--subfolder"); p.add_argument("--quant", default="none", choices=["none", "nf4", "int8"])
    p.add_argument("--n", type=int, default=40); p.add_argument("--trust", action="store_true")
    p.add_argument("--inputs", default="e2e_inputs.jsonl"); p.add_argument("--resident", default="auto")
    p.add_argument("--no-math-sdpa", action="store_true", help="forbid the math SDPA kernel (it builds an LxL matrix: OOM on 20k-token prompts on Windows)")
    a = p.parse_args()
    rows = [json.loads(l) for l in open(a.inputs, encoding="utf-8")][:a.n]
    tok = AutoTokenizer.from_pretrained(a.adapter if a.adapter and os.path.exists(os.path.join(a.adapter, "tokenizer_config.json")) else a.model,
                                        trust_remote_code=a.trust)
    if a.no_math_sdpa:  # the efficient kernel can't do enable_gqa; expand K/V instead so it (not math) is picked
        import transformers.integrations.sdpa_attention as sd
        sd.use_gqa_in_sdpa = lambda *x, **k: False
    model = load(a)
    for c in a.cfgs.split(","):
        temp, pen, ng = CFGS[c]
        path = f"gen_{a.tag}_{c}.jsonl"
        done = {json.loads(l)["id"] for l in open(path, encoding="utf-8")} if os.path.exists(path) else set()
        with open(path, "a", encoding="utf-8") as f:
            for r in rows:
                if r["id"] in done: continue
                try: text = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError: text = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
                ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
                n = len(r["refs"]); t0 = time.time(); torch.manual_seed(0)
                procs = [GenOnly(ids.shape[1], pen, ng)]
                if c.endswith("_slots"):
                    stop = {i for i in [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")] if isinstance(i, int) and i >= 0}
                    procs.append(SlotCount(tok, ids.shape[1], n, stop))
                kern = contextlib.nullcontext()
                if a.no_math_sdpa:
                    from torch.nn.attention import SDPBackend, sdpa_kernel
                    kern = sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION])
                with torch.no_grad(), kern:
                    o = model.generate(ids, max_new_tokens=min(2500, 40 * n + 200), do_sample=True, temperature=temp, top_p=0.95,
                                       logits_processor=LogitsProcessorList(procs),
                                       pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
                out = tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True)
                f.write(json.dumps({"id": r["id"], "tag": f"{a.tag}_{c}", "prompt_tokens": ids.shape[1],
                                    "new_tokens": o.shape[1] - ids.shape[1], "secs": round(time.time() - t0, 1), "out": out},
                                   ensure_ascii=False) + "\n"); f.flush()
                print(f"{c} {r['id']} {ids.shape[1]}+{o.shape[1] - ids.shape[1]} tok {time.time() - t0:.0f}s", flush=True)
        print("CFG_DONE", c, flush=True)
    print("SWEEP_DONE", flush=True)


if __name__ == "__main__": main()
