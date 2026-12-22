#!/usr/bin/env python3
"""Screen and length-check the teacher lines from q9v2_fills.py; write the --fills file for train_v2.py and the
matching subset of training calls.

Per line: links, image tags, <asr gap> markers and markdown are stripped. A line is dropped (that slot stays untrained, shown as
'N: ...') when it is empty, still holds a link, or runs past what fits the slot (2.5 words/s x 1.6 + 2 words).
Per call: if ANY line of the call, or its known lines, fails screens.screen_text (terms / ages / parent-incest /
stated ages), the whole call is dropped from training, not just the line.

  python q9v2_clean.py --raw fills_raw.jsonl --data D:/t2a/caller_v2/train_inputs.jsonl --fills fills.jsonl --calls train_filled.jsonl
"""
import argparse, collections, json, os, re, sys

sys.path.insert(0, os.path.join(os.environ.get("T2A_PROJECT", "."), "dataset", "t2a_text"))
from screens import passed, screen_text

LINE = re.compile(r"^\s*(\d+)\s*[:.)]\s*(.*)$")
URL = re.compile(r"!?\[[^\]]*\]\([^)]*\)|\(?https?://\S+\)?|www\.\S+|\S+\.(?:com|net|org|jpg|png|gif)\S*", re.I)
JUNK = re.compile(r"<[^>]*>|[*_`#>|]+|\[/?(?:img|url|b|i|quote)[^\]]*\]", re.I)   # <asr gap ...> copied from A's lines, markup


def clean(s):
    s = URL.sub(" ", s); s = JUNK.sub(" ", s)
    return " ".join(s.split()).strip(" -")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--fills", required=True); ap.add_argument("--calls", required=True)
    a = ap.parse_args()
    rows = {}
    for l in open(a.data, encoding="utf-8"):
        r = json.loads(l); rows[r["id"]] = r
    st = collections.Counter(); out_f, out_c = open(a.fills, "w", encoding="utf-8"), open(a.calls, "w", encoding="utf-8")
    for l in open(a.raw, encoding="utf-8"):
        g = json.loads(l)
        if "skip" in g: st["call_skipped_by_teacher"] += 1; continue
        st["calls"] += 1
        got = {}
        for ln in g["out"].splitlines():
            m = LINE.match(ln)
            if m: got.setdefault(int(m.group(1)), m.group(2))
        fills, blocked = {}, False
        for j, (k, sec) in enumerate(zip(g["open"], g["secs"]), 1):
            st["open_slots"] += 1
            raw = got.get(j)
            if raw is None: st["line_missing"] += 1; continue
            if URL.search(raw): st["line_had_link"] += 1
            t = clean(raw)
            if not t or t in ("...", "…"): st["line_empty"] += 1; continue
            if not passed(screen_text(raw)) or not passed(screen_text(t)): blocked = True; break
            if len(t.split()) > 2.5 * sec * 1.6 + 2: st["line_too_long"] += 1; continue
            fills[k] = t
        known = " ".join(v.get("ref") or "" for v in rows[g["id"]]["refs"].values())
        if blocked or not passed(screen_text(known)): st["call_blocked_by_screens"] += 1; continue
        if not fills: st["call_no_usable_fill"] += 1; continue
        st["calls_kept"] += 1; st["lines_kept"] += len(fills)
        st["yesno_fills"] += sum(bool(re.match(r"^(yes|yeah|yep|no|nope|mm-?hm+)\b", v, re.I)) for v in fills.values())
        out_f.write(json.dumps({"id": g["id"], "fills": fills}, ensure_ascii=False) + "\n")
        out_c.write(json.dumps(rows[g["id"]], ensure_ascii=False) + "\n")
    print("CLEAN_STATS " + json.dumps(st)); print("CLEAN_DONE", flush=True)


if __name__ == "__main__": main()
