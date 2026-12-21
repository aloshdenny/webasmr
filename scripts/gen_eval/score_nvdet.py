#!/usr/bin/env python3
"""Non-verbal detector (nvdet r5, ~/alosh/t2a/nvdet_runs/r5/best.pt) on every eval file: 32 kHz mono, framewise
sigmoid per class (as nvdet_eval_human.py, which takes the max over time at threshold 0.5). Saves the framewise
probabilities (scores/nvdet/<key>.npz) and the clip max per class (scores/nvdet.jsonl). Run with ~/alosh/t2a/venv."""
import json, sys
from pathlib import Path
import numpy as np, librosa, torch
ROOT = Path.home() / "alosh/gen_eval"
sys.path.insert(0, str(Path.home() / "alosh/t2a"))
from nvdet_train import build
dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(Path.home() / "alosh/t2a/nvdet_runs/r5/best.pt", map_location="cpu", weights_only=False); C = ck["classes"]
m = build(ck); m.to(dev).eval()
out_f = ROOT / "scores/nvdet.jsonl"; (ROOT / "scores/nvdet").mkdir(parents=True, exist_ok=True)
done = {json.loads(l)["key"] for l in open(out_f)} if out_f.exists() else set()
files = []
for wav in sorted((ROOT / "out/A").glob("*/*.wav")):
    files.append((f"A/{wav.parent.name}/{wav.stem}", wav))
    files.append((f"A/{wav.parent.name}/{wav.stem}/raw", wav.with_suffix(".takes") / "chunk00.wav"))
for wav in sorted((ROOT / "out/B").glob("*.wav")):
    files.append((f"B/{wav.stem}/full", wav))
    for w in sorted(wav.with_suffix(".takes").glob("win*.wav")): files.append((f"B/{wav.stem}/{w.stem}", w))
for key, wav in files:
    if key in done or not wav.exists(): continue
    y = librosa.load(wav, sr=32000, mono=True)[0]
    with torch.no_grad():
        lg, _ = m(torch.from_numpy(y)[None].to(dev)); p = torch.sigmoid(lg.float())[0].cpu().numpy()   # (T, C)
    np.savez_compressed(ROOT / "scores/nvdet" / (key.replace("/", "__") + ".npz"), p=p.astype(np.float16), seconds=len(y) / 32000)
    with open(out_f, "a") as f:
        f.write(json.dumps({"key": key, "wav": str(wav), "seconds": round(len(y) / 32000, 2), "frames": int(p.shape[0]),
                            "max": {c: round(float(p[:, i].max()), 4) for i, c in enumerate(C)}}) + "\n")
    done.add(key)
json.dump(C, open(ROOT / "scores/nvdet_classes.json", "w"))
print(f"NVDET_DONE {len(done)} files")
