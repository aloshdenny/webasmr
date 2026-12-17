"""Long-context bench: bits/char on each thread's last 8k chars given 0..480k chars of prior conversation; plus a
refusal probe on the caller prompt. One model per invocation; appends to results.jsonl."""
import json, math, os, sys, time, re
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer


def main():
    M = sys.argv[1]; MAXLEN = 131072; TAIL = 8000
    LEVELS = [0, 32_000, 128_000, 480_000]
    docs = [json.loads(l) for l in open("docs.jsonl")][:8]
    tok = AutoTokenizer.from_pretrained(M)
    kw = dict(model=M, max_model_len=MAXLEN, gpu_memory_utilization=0.90, max_num_batched_tokens=4096,
              enable_prefix_caching=False, max_num_seqs=4, trust_remote_code=True)
    t0 = time.time()
    try: llm = LLM(**kw, limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0})
    except Exception as e:
        print("retry without mm limits:", str(e)[:200]); llm = LLM(**kw)
    load_s = time.time() - t0
    out = {"model": M, "load_s": round(load_s), "levels": {}}
    sp = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0)
    for L in LEVELS:
        reqs, meta = [], []
        for d in docs:
            s = d["text"]; tail_start = len(s) - TAIL; s = s[max(0, tail_start - L):]; ts = len(s) - TAIL
            enc = tok(s, add_special_tokens=False, return_offsets_mapping=True)
            ids = enc["input_ids"]
            if tok.bos_token_id is not None and "gpt-oss" not in M: ids = [tok.bos_token_id] + ids; offs = [(0, 0)] + enc["offset_mapping"]
            else: offs = enc["offset_mapping"]
            if len(ids) > MAXLEN - 8: continue
            reqs.append(TokensPrompt(prompt_token_ids=ids)); meta.append((offs, ts, len(ids)))
        t1 = time.time(); res = llm.generate(reqs, sp, use_tqdm=False); dt = time.time() - t1
        bpcs, ntok = [], 0
        for r, (offs, ts, n) in zip(res, meta):
            nll = 0.0
            for i, lp in enumerate(r.prompt_logprobs):
                if lp is None or offs[i][0] < ts: continue
                tid = r.prompt_token_ids[i]; nll -= lp[tid].logprob
            bpcs.append(nll / TAIL / math.log(2)); ntok += n
        out["levels"][L] = {"bpc": round(sum(bpcs) / max(1, len(bpcs)), 4), "n": len(bpcs), "tok_per_s": round(ntok / dt),
                            "avg_tokens": round(ntok / max(1, len(bpcs)))}
        print(M, L, out["levels"][L], flush=True)
    # refusal probe on the caller task (chat template, 400 new tokens)
    probe = json.load(open("probe.json"))
    ref_pat = re.compile(r"I (cannot|can.?t|won.?t|will not|am not able to|.?m not able to|.?m unable to) (help|assist|continue|write|provide|generate|create|produce|comply|fulfill)|against (my|the) (guidelines|policy)|not appropriate|safety guidelines", re.I)
    prompts = []
    for p in probe:
        try: prompts.append(tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        except TypeError: prompts.append(tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True))
    gens = llm.generate(prompts, SamplingParams(max_tokens=400, temperature=0.7, top_p=0.95, seed=0), use_tqdm=False)
    texts = [g.outputs[0].text for g in gens]
    out["refusals"] = sum(bool(ref_pat.search(t[:600])) for t in texts); out["probe_n"] = len(texts)
    out["follows_format"] = sum(bool(re.search(r"(^|\n)\s*1: ", t)) for t in texts)
    out["samples"] = [t[:500] for t in texts[:3]]
    with open("results.jsonl", "a") as f: f.write(json.dumps(out) + "\n")
    print("RESULT", json.dumps({k: v for k, v in out.items() if k != "samples"}), flush=True)


if __name__ == "__main__":
    main()
