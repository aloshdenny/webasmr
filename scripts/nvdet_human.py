#!/usr/bin/env python3
"""Turn a human listening round (multi-select answers on labels/listen_vN clips) into training rows.
Answer -> classes: y = the detector's class; groan -> moan; whimper -> crying; roar -> shout; growl / mouth / speech /
none / other give no positive. "known" = every class the answer menu covers, plus the clip's detector class, so an
unpicked class is a real negative; lipsmack / whisper stay masked (the menu folds them into mouth / speech).
Creators are split by hash: --val-frac of them are held back for nvdet_eval_human.py and never trained on.

  python nvdet_human.py --labels labels/listen_v2/human.jsonl --manifest nvdet_manifest_r2.jsonl --cache nvdet_cache --out nvdet_manifest_r3.jsonl
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np, librosa

MAP = {"groan": "moan", "whimper": "crying", "roar": "shout"}
MENU = ["moan", "scream", "laugh", "giggle", "chuckle", "sigh", "gasp", "breath", "crying", "cough", "shout"]
DROP = {"growl", "mouth", "speech", "none", "other"}


def classes(r):
    pos = set()
    for l in r["answers"]:
        if l == "y": pos.add(r["cls"])
        elif l not in DROP: pos.add(MAP.get(l, l))
    return sorted(pos), sorted(set(MENU) | {r["cls"]})


def held(creator, frac): return int(hashlib.md5(("human" + creator).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--labels", nargs="+", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache", type=Path, required=True); ap.add_argument("--out", required=True); ap.add_argument("--val-frac", type=float, default=0.35)
    ap.add_argument("--source", default="asmr_human", help="asmr_gemini for Gemini-labelled pool clips (own cache dir and weight)")
    a = ap.parse_args(); rows = []; nval = 0
    for lf in a.labels:
      base = Path(lf).parent
      for l in open(lf):
        r = json.loads(l); creator = r["path"].split("/")[0]
        if held(creator, a.val_frac): nval += 1; continue
        pos, known = classes(r)
        npy = a.cache / a.source / (r["id"] + ".npy")
        if not npy.exists():
            y, _ = librosa.load(base / r["file"], sr=32000, mono=True)
            if len(y) > 5 * 32000 and "event_start" in r:      # long clip: keep the 5 s around the detector's span the listener judged
                mid = int(((r["event_start"] + r["event_end"]) / 2 - r["clip_start"]) * 32000)
                s0 = min(max(0, mid - 80000), len(y) - 160000); y = y[s0:s0 + 160000]
            npy.parent.mkdir(parents=True, exist_ok=True); np.save(npy, (np.clip(y, -1, 1) * 32767).astype(np.int16))
        rows.append({"id": a.source.replace("asmr_", "") + "/" + r["id"], "npy": str(npy), "dur": min(r["clip_dur"], 5.0), "pos": pos, "known": known, "emo": -1,
                     "split": "train", "source": a.source, "group": creator})
    with open(a.out, "w") as fo:
        for l in open(a.manifest): fo.write(l)
        for r in rows: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"added {len(rows)} human rows; {nval} clips from held-back creators kept for eval")


if __name__ == "__main__": main()
