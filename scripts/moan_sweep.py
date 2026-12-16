import json, os, sys
from pathlib import Path
import librosa, torch, numpy as np
sys.path.insert(0, "."); from nvdet_train import Det; from nvdet_human import classes, held
rows = []
for L in ["labels/listen_v2/human.jsonl", "labels/listen_v3/human.jsonl", "labels/listen_v4/human.jsonl"]:
    for l in open(L):
        r = json.loads(l)
        if held(r["path"].split("/")[0], 0.35): r["_base"] = str(Path(L).parent); rows.append(r)
au = {r["id"]: librosa.load(Path(r["_base"]) / r["file"], sr=32000, mono=True)[0] for r in rows}
for ck in ["r3", "r4", "r5"]:
    c = torch.load(f"nvdet_runs/{ck}/best.pt", map_location="cpu"); C = c["classes"]
    m = Det(os.path.expanduser("~/panns_data/Cnn14_DecisionLevelMax.pth")); m.load_state_dict(c["head"]); m.cuda().eval()
    ys, ps = [], []
    for r in rows:
        with torch.no_grad(): lg, _ = m(torch.from_numpy(au[r["id"]])[None].cuda())
        p = torch.sigmoid(lg.float()).amax(1)[0].cpu().numpy()[C.index("moan")]
        ys.append("moan" in classes(r)[0]); ps.append(float(p))
    ys, ps = np.array(ys), np.array(ps); o = np.argsort(-ps); tp = np.cumsum(ys[o]); prec = tp / np.arange(1, len(o) + 1)
    ap = float((prec * ys[o]).sum() / ys.sum())
    best = max(((t, ((ps >= t) & ys).sum(), ((ps >= t) & ~ys).sum()) for t in np.linspace(0.05, 0.99, 95)), key=lambda x: x[1] - x[2])
    print(f"{ck}: {len(rows)} clips, {ys.sum()} moans | moan AP {ap:.2f} (chance {ys.mean():.2f}) | thr 0.5: hit {((ps>=.5)&ys).sum()} false {((ps>=.5)&~ys).sum()} | best thr {best[0]:.2f}: hit {best[1]} false {best[2]}")
