#!/usr/bin/env python3
"""Agreement of blind model labels (nvdet_gemini_label.py output) with human labels, per class and for moan, the class
that decides whether model labels are good enough to train on.

  python nvdet_label_agree.py --human ~/t2a_labels/round3/human.jsonl ~/t2a_labels/round4/human.jsonl --model out.jsonl
"""
import argparse, json, sys, os
from collections import Counter
# same mapping as nvdet_human.classes() (copied: that module needs librosa): "y" = the clip's detector class
MAP = {"groan": "moan", "whimper": "crying", "roar": "shout"}; DROP = {"growl", "mouth", "speech", "none", "other"}
def classes(r):
    return sorted({r["cls"] if l == "y" else MAP.get(l, l) for l in r["answers"] if l == "y" or l not in DROP}), None

ap = argparse.ArgumentParser(); ap.add_argument("--human", nargs="+", required=True); ap.add_argument("--model", required=True)
a = ap.parse_args()
H = {}
for f in a.human:
    for l in open(f):
        r = json.loads(l); H[r["id"]] = set(classes(r)[0]) if r.get("answers") else set()
M = {}
for l in open(a.model):
    r = json.loads(l)
    if "answers" in r: M[r["id"]] = set(classes({"answers": r["answers"], "cls": ""})[0]) - {""}
ids = sorted(set(H) & set(M)); n = len(ids)
if not n: raise SystemExit("no overlapping labelled clips")
print(f"{n} clips with both labels ({len(H)} human, {len(M)} model, {sum(1 for l in open(a.model))} model rows incl. errors)")
classes = sorted({c for i in ids for c in H[i] | M[i]} - {"none", "other"})
tp, fp, fn = Counter(), Counter(), Counter()
for i in ids:
    for c in classes:
        h, m = c in H[i], c in M[i]
        tp[c] += h and m; fp[c] += m and not h; fn[c] += h and not m
print(f"{'class':10s} {'human':>5s} {'model':>5s} {'both':>5s}  precision recall")
for c in classes:
    hp, mp = tp[c] + fn[c], tp[c] + fp[c]
    if hp + mp == 0: continue
    print(f"{c:10s} {hp:5d} {mp:5d} {tp[c]:5d}  {tp[c]/mp if mp else float('nan'):9.2f} {tp[c]/hp if hp else float('nan'):6.2f}")
agree = sum(("moan" in H[i]) == ("moan" in M[i]) for i in ids)
print(f"MOAN yes/no agreement {agree}/{n} = {agree/n:.2f} | precision {tp['moan']/max(1,tp['moan']+fp['moan']):.2f} recall {tp['moan']/max(1,tp['moan']+fn['moan']):.2f}")
