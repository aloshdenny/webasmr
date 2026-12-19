#!/usr/bin/env python3
"""v2 caller-training inputs: the same slot format as the e2e test (build_inputs.convert), built from the train and
dev splits (creators disjoint from test_heldout). Slot targets come later: real caller words where the transcript has
them (echo / yes / no), and lines distilled from the chosen base model for open slots (distill_merge.py).

  python build_train_inputs.py call_backtrans.jsonl train_inputs.jsonl dev_inputs.jsonl
"""
import json, re, sys
from build_inputs import convert, SYS


def main():
    src, out_tr, out_dev = sys.argv[1:4]
    held = set(); stats = {"train": 0, "dev": 0, "skipped": 0}
    rows = [json.loads(l) for l in open(src)]
    for r in rows:
        if r["split"] == "test_heldout": held.add(r["provenance"].get("creator"))
    fo = {"train": open(out_tr, "w"), "dev": open(out_dev, "w")}
    for r in rows:
        sp = r["split"]
        if sp not in fo or r["register"] != "nsfw" or r["provenance"].get("creator") in held: stats["skipped"] += 1; continue
        if any(v not in ("pass", "not_run") for k, v in r["screens"].items() if k != "version"): stats["skipped"] += 1; continue
        script, refs = convert(r["response"]["script"])
        if len(refs) < 3: stats["skipped"] += 1; continue
        kinds = {i + 1: t["kind"] for i, t in enumerate(r["input"]["caller_turns"])}
        for k, v in refs.items(): v["kind"] = kinds.get(k)
        title = re.sub(r"\.(m4a|mp3|wav|ogg)$", "", r.get("provenance", {}).get("title") or "").replace("-", " ")
        user = (f"Title: {title}\n" if title else "") + f"The call has {len(refs)} caller slots.\n\n" + script
        fo[sp].write(json.dumps({"id": r["id"], "creator": r["provenance"].get("creator"), "span_min": r["turn_stats"]["span_min"],
                                 "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": user}],
                                 "refs": refs}, ensure_ascii=False) + "\n"); stats[sp] += 1
    print(json.dumps(stats))


if __name__ == "__main__": main()
