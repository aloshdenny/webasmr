#!/usr/bin/env python3
"""Reference voices + adapter for the generator eval.
Cuts a clean 7-11 s speech span (starts after a pause, ends on a pause) from one recording each of two consented
creators in aoxo/t2a-expressive, writes refs/<v>.wav (as cut) and refs/<v>_clean.wav (generate_t2a_v1.clean_reference,
i.e. exactly what the generator does to a reference without --no-clean-ref), and fetches the adapter via the relay."""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np, soundfile as sf
ROOT = Path.home() / "alosh/gen_eval"
sys.path.insert(0, str(ROOT / "scripts"))
import generate_t2a_v1 as G
from huggingface_hub import hf_hub_download, snapshot_download
RELAY = dict(endpoint="http://127.0.0.1:18080", token="relay-adds-auth")
SRC = {"f": ("aoxo/t2a-expressive", "youtube/MindfulMess_ASMR/0ACkbFVIHys.webm"),
       "m": ("aoxo/t2a-expressive", "youtube/Nora_ASMR/7BDZPa7LKTI.webm")}
(ROOT / "refs").mkdir(exist_ok=True)
ad = ROOT / "adapter_edges"
if not (ad / "adapter" / "adapter_model.safetensors").exists():
    snapshot_download("aoxo/text2asmr-t2a-v2-edges", allow_patterns=["adapter/*", "README.md"], local_dir=str(ad), **RELAY)
print("adapter", sorted(p.name for p in (ad / "adapter").iterdir()))
from faster_whisper import WhisperModel
asr = WhisperModel("medium.en", device="cpu", compute_type="int8", cpu_threads=12)
meta = {}
for v, (repo, f) in SRC.items():
    out = ROOT / "refs" / f"{v}.wav"
    if out.exists() and (ROOT / "refs" / f"{v}_clean.wav").exists():
        meta[v] = json.loads((ROOT / "refs" / f"{v}.json").read_text()); continue
    src = hf_hub_download(repo, f, repo_type="dataset", **RELAY)
    full = ROOT / "refs" / f"{v}_src8min.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-t", "480", "-ac", "1", "-ar", "48000", str(full)], check=True)
    y, sr = sf.read(full, dtype="float32")
    words = [w for s in asr.transcribe(str(full), language="en", word_timestamps=True, vad_filter=False,
                                       condition_on_previous_text=False)[0] for w in (s.words or [])]
    h = int(0.02 * sr); n = len(y) // h
    db = 10 * np.log10((y[: n * h].reshape(n, h).astype(np.float64) ** 2).mean(1) + 1e-12)
    best = None
    for i in range(1, len(words)):
        if words[i].start - words[i - 1].end < 0.35: continue
        for j in range(i, len(words) - 1):
            d = words[j].end - words[i].start
            if d > 11: break
            if j > i and words[j].start - words[j - 1].end > 1.2: break
            if d < 7 or words[j + 1].start - words[j].end < 0.5: continue
            ws = words[i:j + 1]
            if min(w.probability for w in ws) < 0.4: continue
            seg = db[int(words[i].start / 0.02): int(words[j].end / 0.02)]
            # floor in the pause after the span, against the voice inside it: a clean room reads as a large gap
            after = db[int((words[j].end + 0.1) / 0.02): int((words[j + 1].start - 0.05) / 0.02)]
            snr = float(np.percentile(seg, 95) - (np.median(after) if len(after) else np.percentile(seg, 5)))
            score = float(np.mean([w.probability for w in ws])) + 0.01 * min(snr, 50)
            if best is None or score > best[0]:
                best = (score, i, j, snr)
    _, i, j, snr = best
    t0, t1 = max(0.0, words[i].start - 0.15), min(words[j].end + 0.35, words[j + 1].start - 0.05)
    sf.write(out, y[int(t0 * sr): int(t1 * sr)], sr)
    text = "".join(w.word for w in words[i:j + 1]).strip()
    G.clean_reference(str(out), ROOT / "refs" / f"{v}_clean.wav")
    gender, f0 = G.ref_voice(str(out))
    meta[v] = {"repo": repo, "file": f, "t0": round(t0, 2), "t1": round(t1, 2), "seconds": round(t1 - t0, 2),
               "text": text, "snr_db": round(snr, 1), "pitch_gender": gender, "f0": f0}
    (ROOT / "refs" / f"{v}.json").write_text(json.dumps(meta[v], indent=1))
    full.unlink()
print(json.dumps(meta, indent=1))
print("REFS_DONE")
