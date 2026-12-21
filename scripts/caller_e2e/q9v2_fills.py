#!/usr/bin/env python3
"""Teacher lines for the open caller slots of v2 training calls, so the v2 LoRA learns open slots too.

The v2 data trains only on slots whose real words we know (yes / no / echo). A model trained on that alone answers
"Yeah." almost everywhere (Qwen4 v2 halfway: 63% of open slots). Here the 9B v1 LoRA (good at open lines, bad at
answering) writes the open slots of each call, seeing the call with every known caller line already in place:
known slots are shown as "B: <real words>", open slots stay "B: <slot N.Ns>" and are renumbered 1..m.
Decoding = gen_sweep.py's ng8 (no repeated 8-token runs within the generated text). Order = train_v2.SlotData's
shuffle (seed 0), so the first --n rows here are the calls the training run sees first. Resumable.
Output rows: {"id", "open": [slot keys in order], "secs": [slot seconds], "out": raw teacher text}.
q9v2_clean.py screens and length-checks the lines before any of them is trained on.

  python q9v2_fills.py --model Qwen/Qwen3.5-9B --quant nf4 --adapter aoxo/t2a-qwen3.5-9b --subfolder v1-step300 \
      --data D:/t2a/caller_v2/train_inputs.jsonl --n 2200 --out fills_raw.jsonl
"""
import argparse, json, os, random, re, sys, time
import torch
from transformers import AutoTokenizer, LogitsProcessorList

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_local import load
from gen_sweep import GenOnly

SLOT = re.compile(r"B: <slot ([0-9.]+)s>")
COUNT = re.compile(r"The call has \d+ caller slots\.")


def teacher_messages(row):
    """Known caller lines in place, open slots renumbered. Returns (messages, open keys, open seconds) or None."""
    msgs = [dict(m) for m in row["messages"]]
    u = next(m for m in msgs if m["role"] == "user")
    slots = list(SLOT.finditer(u["content"]))
    if len(slots) != len(row["refs"]): return None
    out, last, open_keys, secs = [], 0, [], []
    for k, mo in enumerate(slots, 1):
        out.append(u["content"][last:mo.start()]); last = mo.end()
        ref = (row["refs"].get(str(k)) or {}).get("ref")
        if ref: out.append(f"B: {ref}")
        else: out.append(mo.group(0)); open_keys.append(str(k)); secs.append(float(mo.group(1)))
    out.append(u["content"][last:])
    if not open_keys: return None
    u["content"] = COUNT.sub(f"The call has {len(open_keys)} caller slots.", "".join(out))
    return msgs, open_keys, secs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True); p.add_argument("--adapter"); p.add_argument("--subfolder")
    p.add_argument("--quant", default="nf4", choices=["none", "nf4", "int8"]); p.add_argument("--trust", action="store_true")
    p.add_argument("--resident", default="auto"); p.add_argument("--data", required=True); p.add_argument("--n", type=int, default=2200)
    p.add_argument("--out", required=True); p.add_argument("--max-prompt", type=int, default=5600)
    a = p.parse_args()
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    random.Random(0).shuffle(rows)                       # same order as train_v2.SlotData
    rows = rows[:a.n]
    done = {json.loads(l)["id"] for l in open(a.out, encoding="utf-8")} if os.path.exists(a.out) else set()
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=a.trust)
    model = load(a)
    with open(a.out, "a", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            if r["id"] in done: continue
            t = teacher_messages(r)
            if t is None: f.write(json.dumps({"id": r["id"], "skip": "no open slots or slot mismatch"}) + "\n"); continue
            msgs, keys, secs = t
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
            if ids.shape[1] > a.max_prompt: f.write(json.dumps({"id": r["id"], "skip": "too long"}) + "\n"); continue
            ids = ids.cuda(); t0 = time.time(); torch.manual_seed(i)
            with torch.no_grad():
                o = model.generate(ids, max_new_tokens=min(2000, 40 * len(keys) + 200), do_sample=True, temperature=0.7,
                                   top_p=0.95, logits_processor=LogitsProcessorList([GenOnly(ids.shape[1], 1.0, 8)]),
                                   pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
            out = tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True)
            f.write(json.dumps({"id": r["id"], "open": keys, "secs": secs, "out": out}, ensure_ascii=False) + "\n"); f.flush()
            print(f"{i} {r['id']} {ids.shape[1]}+{o.shape[1] - ids.shape[1]} tok {len(keys)} open {time.time() - t0:.0f}s", flush=True)
    print("FILLS_DONE", flush=True)


if __name__ == "__main__": main()
