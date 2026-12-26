#!/usr/bin/env python3
"""Caller-line SFT set from aoxo/t2a-caller-corpus (+ our own call records): the slot-filling task the caller model
does at inference. One two-speaker window -> a call script where one speaker is A (fixed) and the other is B; every
B turn becomes 'B: <slot N.Ns>' (N = words / 2.5 words per second) and the target is the numbered B lines.

Length mix (docs/DATASET_PLAN.md 6.8 A): consecutive windows of the same thread are re-joined into 16k / 32k-token
samples for part of the set, so the LoRA keeps long-range use of gpt-oss's 131k YaRN context.
Output: prompt/completion conversational JSONL (loss on the completion only), zstd.

  python build_sft.py --cache ~/t2a_local/caller_corpus --out ~/t2a_local/caller_sft/train_v1.jsonl.zst --tokens 150e6
"""
from __future__ import annotations
import argparse, io, json, os, random, re
from pathlib import Path
import zstandard

SYS = ("You write the CALLER's side (B) of an intimate audio roleplay call between two consenting adults, for a speech "
       "dataset. Speaker A's lines are fixed. Each 'B: <slot N.Ns>' is where the caller speaks for about N.N seconds "
       "(about 2.5 spoken words per second). Write what B says in each slot so it fits what A said before and after, "
       "in B's own voice and the scene's register, explicit when the scene is explicit. Nonverbal sounds go in square "
       "brackets. Both people are adults. Output one line per slot, in order, as 'N: text', and nothing else.")
WPS = 2.5


def read_zst(p):
    with open(p, "rb") as f:
        for l in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f), encoding="utf-8"):
            if l.strip(): yield json.loads(l)


# threads held out for evaluation (long-context base-model bench); never used for training
HELDOUT = {tuple(k) for k in json.load(open(Path(__file__).with_name("heldout") / "lcbench_threads.json"))}


EXCLUDE_FILES = re.compile(r"(?!x)x")  # nothing excluded; menewsha allowed 2026-12-18 (creators confirmed no minor RP)


def units(path):
    """Group a corpus file's windows by thread (they are written in order). Held-out threads are skipped."""
    cur, key = [], None
    if EXCLUDE_FILES.search(path.name): return              # teen-heavy community: never in caller training
    for r in read_zst(path):
        if r["n_speakers"] < 2: continue
        k = (r["file"], r["unit"])
        if k in HELDOUT: continue
        if k != key and cur: yield cur; cur = []
        key = k; cur.append(r)
    if cur: yield cur


def flat(t): return " ".join(t.split())


def sample(windows, rng, register):
    """windows of one thread -> (prompt messages, completion) with a random choice of who is B."""
    turns, speakers = [], []
    for w in windows:
        for t in w["turns"]:
            sp = w["speakers"][t["s"]]
            if sp not in speakers: speakers.append(sp)
            turns.append((sp, flat(t["t"])))
    # B = one of the two most active speakers; A = everyone else (merged, as the call has two channels)
    top = sorted(speakers, key=lambda s: -sum(len(x) for sp, x in turns if sp == s))[:2]
    b = rng.choice(top)
    lines, outs, n = [f"#t2a v=1 mode=call register={register}"], [], 0
    for sp, t in turns:
        if sp == b:
            n += 1; secs = max(0.5, round(len(t.split()) / WPS, 1))
            lines.append(f"B: <slot {secs}s>"); outs.append(f"{n}: {t}")
        else:
            if lines[-1].startswith("A: "): lines[-1] += " " + t
            else: lines.append(f"A: {t}")
    if n == 0 or len(lines) - n == 1: return None
    title = windows[0].get("title") or ""
    user = (f"Title: {title}\n" if title else "") + f"The call has {n} caller slots.\n\n" + "\n".join(lines)
    return {"prompt": [{"role": "system", "content": SYS}, {"role": "user", "content": user}],
            "completion": [{"role": "assistant", "content": "\n".join(outs)}],
            "meta": {"src": windows[0]["src"], "file": windows[0]["file"], "unit": windows[0]["unit"], "n_slots": n,
                     "chars": len(user) + sum(map(len, outs))}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=float, default=150e6); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--long-frac", type=float, default=0.25, help="share of tokens in re-joined 16k/32k samples")
    ap.add_argument("--max-chars", type=int, default=56000, help="~14k tokens, fits a 16k training window")
    a = ap.parse_args(); rng = random.Random(a.seed)
    files = sorted(Path(a.cache).rglob("*.jsonl.zst"))
    # streamed in two passes (the corpus does not fit in RAM on the Mac): count chars, then keep each thread with
    # probability budget/total, and shuffle the kept samples (budget-sized) in memory before writing
    budget = a.tokens * 4
    total = sum(w["chars"] for p in files for u in units(p) for w in u)
    keep_p = min(1.0, 1.05 * budget / max(total, 1))
    long_budget = budget * a.long_frac; used = used_long = 0; n_long = 0; n_threads = 0; rows = []
    for p in files:
        for u in units(p):
            n_threads += 1
            if rng.random() > keep_p: continue
            reg = "nsfw" if any(w["register"] == "nsfw" for w in u) else "sfw"
            if used_long < long_budget and len(u) >= 3:          # long sample: as many consecutive windows as fit
                take, c = [], 0
                for w in u:
                    if c + w["chars"] > a.max_chars: break
                    take.append(w); c += w["chars"]
                groups = [take] if len(take) >= 2 else [[w] for w in u]
            else:
                groups = [[w] for w in u]
            for g in groups:
                s = sample(g, rng, reg)
                if not s: continue
                rows.append(json.dumps(s, ensure_ascii=False))
                used += s["meta"]["chars"]
                if len(g) >= 2: used_long += s["meta"]["chars"]; n_long += 1
    rng.shuffle(rows)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as raw, zstandard.ZstdCompressor(level=10).stream_writer(raw) as z:
        fo = io.TextIOWrapper(z, encoding="utf-8")
        for r in rows: fo.write(r + "\n")
        fo.flush()
    pool = range(n_threads)
    print(json.dumps({"threads": len(pool), "tokens_est": int(used / 4), "long_tokens_est": int(used_long / 4),
                      "long_samples": n_long, "samples": len(rows), "keep_p": round(keep_p, 4), "out": str(out)}))


if __name__ == "__main__": main()
