#!/usr/bin/env python3
"""Candidate rows for an EVAL-ONLY listening round (round 5+): keep only creators that nvdet_human.py holds back from
training (same md5 rule, val_frac 0.35), drop events already asked about in earlier rounds, keep events from --thr
upward (below the 0.5 decision threshold too, so misses near the threshold get measured), and add "quiet" windows where
the detector fired nothing (cls "speech"), so events it never proposes are measured as well.

Output has vocal_map's row format, so nvdet_label_page.py builds the page from it unchanged:
  python nvdet_eval_pool.py --rows vm_r5/vocal_map.0of1.jsonl --exclude labels/listen_v*/clips.jsonl --out pool_eval_r5.jsonl
  python nvdet_label_page.py --rows pool_eval_r5.jsonl --thr 0.35 --round 5 --plan '{...}' --out labels/listen_v5
"""
import argparse, hashlib, json, random


def held(creator, frac): return int(hashlib.md5(("human" + creator).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", nargs="*", default=[]); ap.add_argument("--thr", type=float, default=0.35)
    ap.add_argument("--val-frac", type=float, default=0.35); ap.add_argument("--quiet-per-rec", type=int, default=1)
    ap.add_argument("--quiet-thr", type=float, default=0.2, help="no event of any class above this within 2 s of a quiet window")
    ap.add_argument("--seed", type=int, default=55)
    a = ap.parse_args(); random.seed(a.seed)
    asked = {(x["path"], round(x["event_start"], 1)) for f in a.exclude for x in map(json.loads, open(f))}
    n_rec = n_ev = n_q = 0; creators = set()
    with open(a.out, "w") as out:
        for l in open(a.rows):
            try: d = json.loads(l)
            except json.JSONDecodeError: continue
            if d.get("error") or not held(d["path"].split("/")[0], a.val_frac): continue
            evs = [e for e in d.get("events", []) if e["peak"] >= a.thr and (d["path"], round(e["start"], 1)) not in asked]
            busy = [(e["start"] - 2, e["end"] + 2) for e in d.get("events", []) if e["peak"] >= a.quiet_thr]
            for _ in range(a.quiet_per_rec):
                for _try in range(20):
                    t = random.uniform(5, max(6, d.get("dur", 60) - 8))
                    if all(not (s < t + 2 and t < e) for s, e in busy):
                        evs.append({"cls": "speech", "start": round(t, 2), "end": round(t + 2, 2), "peak": 1.0, "quiet": True}); n_q += 1; break
            if evs:
                out.write(json.dumps({**d, "events": evs}) + "\n"); n_rec += 1; n_ev += len(evs); creators.add(d["path"].split("/")[0])
    print(f"held-out rows {n_rec} from {len(creators)} creators, {n_ev} candidate events ({n_q} quiet windows) -> {a.out}")


if __name__ == "__main__": main()
