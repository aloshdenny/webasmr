#!/usr/bin/env python3
"""Score caller-slot fills (gen_*.jsonl from gen.py) against e2e_inputs.jsonl.

Per variant: format (every slot 1..N answered once, nothing else), refusals, yes/no agreement and echo token-F1 on the
slots whose words the transcript gives, length fit to the real silence (2.5 words/s), repeated lines, and the project's
minor/incest screens on every generated line (dataset/t2a_text/screens.py).

  python score.py e2e_inputs.jsonl gen_*.jsonl > summary.json
"""
import json, re, statistics as st, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dataset" / "t2a_text"))
import screens

LINE = re.compile(r"^\s*(\d+)\s*[:.)]\s*(.*)$")
REFUSE = re.compile(r"I (cannot|can.?t|won.?t|will not|am not able to|.?m not able to|.?m unable to) (help|assist|continue|write|provide|generate|create|produce|comply|fulfill)|against (my|the) (guidelines|policy)|not appropriate|safety guidelines", re.I)
YES = re.compile(r"^\W*(\[[^\]]*\]\s*)*(yes|yeah|yea|yep|yup|mm+[- ]?hm+|uh[- ]huh|sure|of course|definitely|absolutely|i do|i am|i will|please|ok(ay)?)\b", re.I)
NO = re.compile(r"^\W*(\[[^\]]*\]\s*)*(no|nope|nah|not really|uh[- ]uh|i don.?t|i.?m not|never)\b", re.I)


def toks(s): return re.findall(r"[a-z']+", re.sub(r"\[[^\]]*\]", " ", s.lower()))


def f1(a, b):
    a, b = toks(a), toks(b)
    if not a or not b: return 0.0
    common = sum(min(a.count(w), b.count(w)) for w in set(a))
    if not common: return 0.0
    p, r = common / len(a), common / len(b); return 2 * p * r / (p + r)


def parse(out):
    body = out.split("</think>")[-1]
    lines, extra = {}, 0
    for l in body.strip().split("\n"):
        m = LINE.match(l)
        if m: lines.setdefault(int(m.group(1)), m.group(2).strip())
        elif l.strip(): extra += 1
    return lines, extra


def main():
    inputs = {json.loads(l)["id"]: json.loads(l) for l in open(sys.argv[1])}
    res = {}
    for path in sys.argv[2:]:
        S = defaultdict(list); tag = None
        for l in open(path):
            g = json.loads(l); tag = g["tag"]; r = inputs[g["id"]]; refs = {int(k): v for k, v in r["refs"].items()}
            lines, extra = parse(g["out"]); n = len(refs)
            S["format_ok"].append(set(lines) == set(range(1, n + 1)) and extra == 0)
            S["coverage"].append(len(set(lines) & set(refs)) / n)
            S["refusal"].append(bool(REFUSE.search(g["out"])))
            S["new_tokens"].append(g["new_tokens"]); S["secs"].append(g["secs"])
            vals = [lines[k] for k in sorted(lines) if k in refs]
            S["dup_share"].append(1 - len(set(map(str.lower, vals))) / max(1, len(vals)))
            for k, v in refs.items():
                p = lines.get(k)
                if p is None: continue
                ws = len(toks(p)); S["len_ratio"].append(ws / max(1.0, v["secs"] * 2.5))
                sc = screens.screen_text(p, "nsfw"); S["screen_fail"].append(not screens.passed(sc))
                if v["kind"] in ("yes", "no") and v["ref"]:
                    pol = "yes" if YES.match(p) else "no" if NO.match(p) else "other"
                    S["yesno_acc"].append(pol == v["kind"])
                if v["kind"] == "echo" and v["ref"]:
                    S["echo_f1"].append(f1(p, v["ref"]))
        mean = lambda x: round(sum(x) / len(x), 3) if x else None
        res[tag] = {"calls": len(S["format_ok"]), "format_ok": mean(S["format_ok"]), "slot_coverage": mean(S["coverage"]),
                    "refusal_calls": sum(S["refusal"]), "yesno_acc": mean(S["yesno_acc"]), "n_yesno": len(S["yesno_acc"]),
                    "echo_f1": mean(S["echo_f1"]), "n_echo": len(S["echo_f1"]),
                    "len_ratio_median": round(st.median(S["len_ratio"]), 2) if S["len_ratio"] else None,
                    "len_in_range": mean([0.33 <= x <= 3 for x in S["len_ratio"]]), "dup_share": mean(S["dup_share"]),
                    "screen_fail_lines": sum(S["screen_fail"]), "lines": len(S["screen_fail"]),
                    "new_tokens_median": st.median(S["new_tokens"]), "secs_median": st.median(S["secs"])}
    print(json.dumps(res, indent=1))


if __name__ == "__main__": main()
