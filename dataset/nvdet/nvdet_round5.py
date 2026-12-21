#!/usr/bin/env python3
"""Score detector checkpoints on an EVAL-ONLY listening round and pick a threshold per class.

1. Answers: the page's code "NVDET5:moan12=y+speech,breath3=other,..." (ids without the "v5_" prefix) is joined with
   labels/listen_v5/clips.jsonl into human.jsonl (same row format as rounds 2-4: the clips row + "answers").
2. Scores every clip with each checkpoint (max sigmoid over time per class, as nvdet_eval_human.py does) and reports,
   per class: hits / heard and false fires / not heard at the fixed 0.5, then the threshold in --grid that maximises F1
   (ties -> higher threshold, fewer false fires), with the counts at that threshold. Answer -> classes mapping is
   nvdet_human.classes (y = the asked class; groan -> moan; whimper -> crying; speech / none / other = no positive).
   Quiet windows (cls "speech") carry no detector class of their own: any class the listener picks there is a miss
   if the detector stays under the threshold.

  python nvdet_round5.py --code-file nvdet_round5_answers.txt --round-dir labels/listen_v5 \
      --ckpt nvdet_runs/r5/best.pt nvdet_runs/w1/best.pt --out labels/listen_v5/eval_r5.json
"""
import argparse, json, sys
from pathlib import Path
import librosa, numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
from nvdet_train import build
from nvdet_human import classes


def parse_code(text, prefix):
    text = text.strip()
    head, _, body = text.partition(":")
    if not head.startswith("NVDET"): raise SystemExit("code must start with NVDET<round>:")
    out = {}
    for item in filter(None, body.split(",")):
        k, _, v = item.partition("=")
        out[prefix + k.strip()] = [x for x in v.strip().split("+") if x]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-file", required=True); ap.add_argument("--round-dir", type=Path, required=True)
    ap.add_argument("--ckpt", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--grid", default="0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9"); ap.add_argument("--min-heard", type=int, default=3)
    a = ap.parse_args()
    clips = [json.loads(l) for l in open(a.round_dir / "clips.jsonl")]
    prefix = clips[0]["id"].split("_")[0] + "_"
    ans = parse_code(open(a.code_file).read(), prefix)
    unknown = sorted(set(ans) - {c["id"] for c in clips})
    if unknown: print("WARNING answers for unknown ids:", unknown[:10])
    rows = [{**c, "answers": ans[c["id"]]} for c in clips if c["id"] in ans]
    with open(a.round_dir / "human.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(f"{len(rows)}/{len(clips)} clips answered -> {a.round_dir / 'human.jsonl'}")
    audio = {r["id"]: librosa.load(a.round_dir / r["file"], sr=32000, mono=True)[0] for r in rows}
    grid = [float(x) for x in a.grid.split(",")]; res = {}
    for ck_path in a.ckpt:
        ck = torch.load(ck_path, map_location="cpu"); C = ck["classes"]; m = build(ck).eval()
        P, POS, KNOWN = [], [], []
        for r in rows:
            with torch.no_grad():
                lg, _ = m(torch.from_numpy(audio[r["id"]])[None]); P.append(torch.sigmoid(lg.float()).amax(1)[0].numpy())
            pos, known = classes(r); POS.append(set(pos)); KNOWN.append(set(known) | set(pos))
        per = {}
        for ci, c in enumerate(C):
            idx = [i for i in range(len(rows)) if c in KNOWN[i]]
            heard = [i for i in idx if c in POS[i]]; quiet = [i for i in idx if c not in POS[i]]
            if not heard and not quiet: continue
            def at(t):
                h = sum(P[i][ci] >= t for i in heard); ff = sum(P[i][ci] >= t for i in quiet)
                prec = h / (h + ff) if h + ff else 0.0; rec = h / len(heard) if heard else 0.0
                f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
                return {"thr": t, "hit": int(h), "heard": len(heard), "false_fire": int(ff), "not_heard": len(quiet),
                        "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3)}
            fixed = at(0.5)
            best = max((at(t) for t in grid), key=lambda d: (d["f1"], d["thr"])) if len(heard) >= a.min_heard else None
            per[c] = {"at_0.5": fixed, "best": best}
        res[ck_path] = per
        print(f"\n{ck_path}  ({len(rows)} clips)")
        print(f"  {'class':8s} {'heard':>5s} | at 0.5: hit  false-fire  F1   | best thr: hit  false-fire  F1")
        for c, d in sorted(per.items(), key=lambda kv: -kv[1]["at_0.5"]["heard"]):
            f, b = d["at_0.5"], d["best"]
            bs = f"{b['thr']:.1f}  {b['hit']:>3d}/{b['heard']:<3d} {b['false_fire']:>3d}/{b['not_heard']:<3d} {b['f1']:.2f}" if b else "too few heard"
            print(f"  {c:8s} {f['heard']:5d} | {f['hit']:>3d}/{f['heard']:<3d} {f['false_fire']:>3d}/{f['not_heard']:<3d} {f['f1']:.2f} | {bs}")
    json.dump({"clips": len(rows), "checkpoints": res}, open(a.out, "w"), indent=1)
    print("\nwrote", a.out)


if __name__ == "__main__": main()
