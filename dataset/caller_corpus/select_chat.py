#!/usr/bin/env python3
"""Pick the v4 external share from chat_calls.jsonl: per-source caps, preferring windows with yes/no/echo slots and
short caller lines (the 9B's gap is answering yes/no slots with a sentence). Train split only."""
import argparse, json, random, statistics as st
from collections import Counter, defaultdict
CAPS = {"chub": 900, "literotica": 600, "limarp": 260, "ao3": 300, "wildchat": 300, "charcards": 150, "soda": 300, "esconv": 200, "expresso": 150}
ap = argparse.ArgumentParser(); ap.add_argument("--inp", required=True); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--caps", default="", help="JSON dict of extra/override per-source caps (v5)")
a = ap.parse_args(); CAPS.update(json.loads(a.caps) if a.caps else {}); rnd = random.Random(a.seed); by = defaultdict(list)
import glob
for l in (l for f in a.inp.split(",") for l in open(f)):
    r = json.loads(l)
    if r["split"] != "train": continue
    v = list(r["refs"].values()); short = sum(x["kind"] in ("yes", "no", "echo") for x in v) / len(v)
    medw = st.median(len(x["ref"].split()) for x in v)
    r["_score"] = short + (0.3 if medw <= 8 else 0) - (0.3 if medw > 18 else 0) + rnd.random() * 0.25
    by[r["source"]].append(r)
out, n = [], Counter()
for s, cap in CAPS.items():
    rows = sorted(by[s], key=lambda r: -r["_score"])[:cap]
    # at most 3 windows per conversation so one long chat doesn't dominate
    per = Counter(); keep = []
    for r in rows:
        c = r["id"].rsplit("-", 1)[0]
        if per[c] < 3: keep.append(r); per[c] += 1
    for r in keep: r.pop("_score"); out.append(r); n[s] += 1; n["slots_" + s] += len(r["refs"])
    n["kinds"] = 0
k = Counter(v["kind"] for r in out for v in r["refs"].values())
with open(a.out, "w") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(json.dumps({"rows": {s: n[s] for s in CAPS}, "total": len(out), "kinds": k}))
