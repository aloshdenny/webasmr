#!/usr/bin/env python3
"""Voice-control SFT set (docs/VOICE_CONTROL.md): seed command turns spliced into real call contexts.

Seeds (~/t2a_local/voice_ctl/seeds/*.jsonl, one category per file) are cleaned, then each is placed mid-call in K
different real calls (caller_v2 inputs): the creator's lines become the companion's (assistant) turns, real caller
lines (refs kind yes/no/echo/unheard with text) become the listener's (user) turns, open slots with no words are
dropped. The listener's command follows a random assistant turn; the target is the last assistant turn,
"<ctl>{json}</ctl> reply" or just "reply" when ctl is null. Loss goes on that turn only (target_index).

  python build_voice_ctl.py --seeds ~/t2a_local/voice_ctl/seeds --calls ~/t2a_local/caller_v2 --out ~/t2a_local/voice_ctl/sft
Calls are matched to the seed's voice by title tag (F4x = female, M4x = male); train seeds use train calls, dev seeds
dev calls. Minor-coded seeds are dropped (project screens + a stricter word list), as are duplicate listener lines.
"""
import argparse, collections, hashlib, json, random, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t2a_text"))
import screens

MINOR = re.compile(r"\b(kid|kids|child|children|teen|teens|teenager|teenage|schoolgirl|school ?boy|little (girl|boy)|"
                   r"young(er)? (girl|boy)|year[- ]old|underage|loli|shota|minor)\b", re.I)
SYSTEM = (
    "You are A, the voice on a live, intimate audio call with an adult listener (B). Stay in character and in the scene. "
    "The listener can ask you to change how your voice sounds. When, and only when, they ask for a change, begin your reply "
    "with one <ctl>{...}</ctl> tag, then a short in-character acknowledgement spoken in the new voice. Keys: pitch, formant, "
    "speed, warmth (\"+n\"/\"-n\" deltas or \"=n\"); preset (androgynous|default); whisper (true|false); position "
    "({\"azimuth\": -90..90, \"distance\": close|normal|far} or {\"motion\": ear_to_ear|circle|still}); accent "
    "(American|British|Australian|Irish|Scottish|Indian); voice (female|male); reset (true). Totals stay within pitch -4..4 "
    "semitones, formant -1..1, speed 0.8..1.2, warmth -1..1. Never imitate a real person. Questions about your voice, "
    "compliments and passing mentions get no tag.")


def h(s): return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def load_seeds(d):
    rows, seen, dropped = [], set(), collections.Counter()
    for f in sorted(Path(d).glob("*.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            text = r["user"] + " " + r["reply"]
            if MINOR.search(text) or not screens.passed(screens.screen_text(r["user"])) or not screens.passed(screens.screen_text(r["reply"])):
                dropped["minor/screen"] += 1; continue
            key = re.sub(r"\W+", " ", r["user"].lower()).strip()
            if key in seen: dropped["duplicate user line"] += 1; continue
            seen.add(key); rows.append(r)
    return rows, dropped


def voice_of(title):
    m = re.search(r"\b([FM])4[AFMTNB]\b", title, re.I)
    return {"F": "female", "M": "male"}.get(m.group(1).upper()) if m else None


def turns_of(call):
    """Real call -> [(role, text)]: A lines as assistant, worded caller refs as user, open slots dropped."""
    body = call["messages"][1]["content"]; title = body.split("\n", 1)[0].removeprefix("Title: ").strip()
    refs = call["refs"]
    seq, slot, a_buf = [], 0, []
    for line in body.split("\n"):
        if line.startswith("A: "): a_buf.append(re.sub(r"\s*<asr gap [\d.]+s>\s*", " ", line[3:]).strip())
        elif line.startswith("B: <slot"):
            slot += 1; ref = refs.get(str(slot), {}).get("ref")
            ref = re.sub(r"\s*<asr gap [\d.]+s>\s*", " ", str(ref)).strip() if ref else ""
            if ref:
                if a_buf: seq.append(("assistant", " ".join(a_buf))); a_buf = []
                seq.append(("user", ref))
    if a_buf: seq.append(("assistant", " ".join(a_buf)))
    return title, seq


def load_calls(path, limit_chars):
    pools = collections.defaultdict(list)
    for line in open(path, encoding="utf-8"):
        c = json.loads(line)
        title, seq = turns_of(c)
        v = voice_of(title)
        if not v or sum(1 for r, _ in seq if r == "user") < 2: continue
        # keep assistant turns readable: clip very long monologue chunks to their last limit_chars
        seq = [(r, t if len(t) <= limit_chars else "... " + t[-limit_chars:]) for r, t in seq]
        pools[v].append({"id": c["id"], "title": title, "seq": seq})
    return pools


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True); ap.add_argument("--calls", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=3, help="contexts per train seed (dev seeds get 1)")
    ap.add_argument("--dev-frac", type=float, default=0.1); ap.add_argument("--max-ctx-turns", type=int, default=8)
    ap.add_argument("--max-ctx-chars", type=int, default=6000); ap.add_argument("--chunk-chars", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); rnd = random.Random(a.seed)
    seeds, dropped = load_seeds(a.seeds)
    calls = {"train": load_calls(Path(a.calls) / "train_inputs.jsonl", a.chunk_chars),
             "dev": load_calls(Path(a.calls) / "dev_inputs.jsonl", a.chunk_chars)}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stats = collections.Counter()
    files = {s: open(out / f"{s}.jsonl", "w", encoding="utf-8") for s in ("train", "dev")}
    for r in seeds:
        split = "dev" if (h(r["id"]) % 1000) / 1000 < a.dev_frac else "train"
        voice = "male" if "voice=male" in r["state"] else "female"
        pool = calls[split][voice] or calls["train"][voice]
        target = (f"<ctl>{json.dumps(r['ctl'], ensure_ascii=False)}</ctl> " if r["ctl"] else "") + r["reply"]
        for j in range(a.k if split == "train" else 1):
            c = pool[rnd.randrange(len(pool))]
            seq = c["seq"]
            cut_choices = [i + 1 for i, (role, _) in enumerate(seq) if role == "assistant"]
            cut = rnd.choice(cut_choices)
            ctx = seq[:cut][-a.max_ctx_turns:]
            while sum(len(t) for _, t in ctx) > a.max_ctx_chars and len(ctx) > 1: ctx = ctx[1:]
            if ctx and ctx[0][0] == "user": ctx = ctx[1:]
            msgs = [{"role": "system", "content": f"{SYSTEM}\nTitle: {c['title']}\n{r['state']}"}]
            msgs += [{"role": role, "content": t} for role, t in ctx]
            msgs += [{"role": "user", "content": r["user"]}, {"role": "assistant", "content": target}]
            files[split].write(json.dumps({"id": f"{r['id']}#{j}", "seed_id": r["id"], "category": r["category"], "call_id": c["id"],
                                           "split": split, "has_ctl": r["ctl"] is not None, "messages": msgs,
                                           "target_index": len(msgs) - 1}, ensure_ascii=False) + "\n")
            stats[(split, "ctl" if r["ctl"] else "no_tag")] += 1
    for f in files.values(): f.close()
    summary = {"seeds_kept": len(seeds), "dropped": dict(dropped),
               "calls": {s: {v: len(p) for v, p in d.items()} for s, d in calls.items()},
               "examples": {f"{k[0]}/{k[1]}": v for k, v in sorted(stats.items())}}
    json.dump(summary, open(out / "summary.json", "w"), indent=1); print(json.dumps(summary, indent=1))


if __name__ == "__main__": main()
