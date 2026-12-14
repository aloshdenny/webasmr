#!/usr/bin/env python3
"""Score checkpoints on a human listening round, multi-label: per class, how often the detector fires (>= thr) when
the listener heard that sound (hit) and when they did not (false fire). --heldback-only scores just the creators
nvdet_human.py kept out of training, so checkpoints that trained on the round are compared fairly.

  python nvdet_eval_human.py --labels labels/listen_v2/human.jsonl --ckpt nvdet_runs/r2/best.pt nvdet_runs/r3/best.pt --heldback-only
"""
import argparse, collections, json, os, sys
from pathlib import Path
import librosa, torch
sys.path.insert(0, str(Path(__file__).parent))
from nvdet_train import Det
from nvdet_human import classes, held
ap = argparse.ArgumentParser(); ap.add_argument("--labels", required=True); ap.add_argument("--ckpt", nargs="+", required=True)
ap.add_argument("--thr", type=float, default=0.5); ap.add_argument("--heldback-only", action="store_true"); ap.add_argument("--val-frac", type=float, default=0.35)
a = ap.parse_args(); base = Path(a.labels).parent; dev = "cuda" if torch.cuda.is_available() else "cpu"
rows = [json.loads(l) for l in open(a.labels)]
if a.heldback_only: rows = [r for r in rows if held(r["path"].split("/")[0], a.val_frac)]
audio = {r["id"]: librosa.load(base / r["file"], sr=32000, mono=True)[0] for r in rows}
res = {}
for ck_path in a.ckpt:
    ck = torch.load(ck_path, map_location="cpu"); C = ck["classes"]
    m = Det(os.path.expanduser("~/panns_data/Cnn14_DecisionLevelMax.pth")); m.load_state_dict(ck["head"]); m.to(dev).eval()
    t = collections.defaultdict(lambda: [0, 0, 0, 0])                      # hit, heard, false fire, not heard
    own = [0, 0]
    for r in rows:
        with torch.no_grad():
            lg, _ = m(torch.from_numpy(audio[r["id"]])[None].to(dev)); p = torch.sigmoid(lg.float()).amax(1)[0].cpu().numpy()
        pos, known = classes(r)
        for c in known:
            if c not in C: continue
            f = p[C.index(c)] >= a.thr
            if c in pos: t[c][0] += int(f); t[c][1] += 1
            else: t[c][2] += int(f); t[c][3] += 1
        if r["cls"] in C:                                                   # the question the listener was asked
            own[0] += int((p[C.index(r["cls"])] >= a.thr) == (r["cls"] in pos)); own[1] += 1
    hits = sum(v[0] for v in t.values()); heard = sum(v[1] for v in t.values()); ff = sum(v[2] for v in t.values()); nh = sum(v[3] for v in t.values())
    print(f"\n{ck_path}: {len(rows)} clips | detector-class call agrees with listener {own[0]}/{own[1]} | hits {hits}/{heard} | false fires {ff}/{nh}")
    for c, (h, n, f_, m_) in sorted(t.items()):
        if n or f_: print(f"  {c:8s} hit {h}/{n:<3d} false fire {f_}/{m_}")
    res[ck_path] = {"clips": len(rows), "agree": own, "hits": [hits, heard], "false_fires": [ff, nh],
                    "per_class": {c: v for c, v in t.items()}}
print("RESULT " + json.dumps(res))
