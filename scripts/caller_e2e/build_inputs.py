#!/usr/bin/env python3
"""End-to-end caller test set from the dyadic call records (dataset/t2a_text/backtrans.py, split test_heldout).

Every caller turn becomes 'B: <slot Xs>' (X = the real silence). Turns whose words we know from the transcript
(echo / yes / no, written 'B: <gap Xs> text' in the record) are masked too and kept as references; open slots have
no reference. The prompt is the caller-model training prompt (dataset/caller_corpus/build_sft.py SYS).

  python build_inputs.py call_backtrans.jsonl e2e_inputs.jsonl --n 40
"""
import argparse, json, random, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dataset" / "caller_corpus"))
from build_sft import SYS

B_GAP = re.compile(r"^B: <gap ([\d.]+)s>\s*(.*)$"); B_SLOT = re.compile(r"^B: <slot ([\d.]+)s>\s*$")


def convert(script):
    out, refs, n = [], {}, 0
    for line in script.split("\n"):
        m, k = B_GAP.match(line), B_SLOT.match(line)
        if m or k:
            n += 1; secs = float((m or k).group(1))
            out.append(f"B: <slot {secs:.1f}s>")
            refs[n] = {"secs": secs, "ref": m.group(2).strip() if m and m.group(2).strip() else None}
        elif line.startswith("B:"):
            n += 1; out.append("B: <slot 1.0s>"); refs[n] = {"secs": 1.0, "ref": line[2:].strip() or None}
        else:
            out.append(line)
    return "\n".join(out), refs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--n", type=int, default=40); ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(); rng = random.Random(a.seed); pool = []
    for l in open(a.src):
        r = json.loads(l)
        if r["split"] != "test_heldout" or r["register"] != "nsfw": continue
        if any(v not in ("pass", "not_run") for k, v in r["screens"].items() if k != "version"): continue
        if r["turn_stats"]["span_min"] < 8: continue
        script, refs = convert(r["response"]["script"])
        known = [k for k, v in refs.items() if v["ref"]]
        if len(refs) < 5 or len(known) < 2: continue
        kinds = {i + 1: t["kind"] for i, t in enumerate(r["input"]["caller_turns"])}
        for k, v in refs.items(): v["kind"] = kinds.get(k)
        title = re.sub(r"\.(m4a|mp3|wav|ogg)$", "", r.get("provenance", {}).get("title") or "").replace("-", " ")
        user = (f"Title: {title}\n" if title else "") + f"The call has {len(refs)} caller slots.\n\n" + script
        pool.append({"id": r["id"], "creator": r["provenance"].get("creator"), "span_min": r["turn_stats"]["span_min"],
                     "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": user}], "refs": refs})
    rng.shuffle(pool); seen, out = set(), []
    for p in pool:                                        # at most 2 calls per creator, for spread
        c = p["creator"]
        if sum(1 for q in out if q["creator"] == c) >= 2: continue
        out.append(p)
        if len(out) >= a.n: break
    with open(a.out, "w") as f:
        for p in out: f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(json.dumps({"pool": len(pool), "kept": len(out), "creators": len({p['creator'] for p in out}),
                      "slots": sum(len(p["refs"]) for p in out), "known": sum(1 for p in out for v in p["refs"].values() if v["ref"])}))


if __name__ == "__main__": main()
