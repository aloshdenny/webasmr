"""asmr-m1-preview as a WebASMR voice, through scripts/generate_t2a_v1.py. All turns are rendered with one model load."""
from __future__ import annotations
import json, subprocess, sys, tempfile
from pathlib import Path

import numpy as np

from .call import SR, Voice, parse
from .models import VOICE

GENERATOR = Path(__file__).resolve().parents[1] / "scripts" / "generate_t2a_v1.py"


def load(path: str | Path) -> np.ndarray:
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32", always_2d=True); y = y.mean(1)
    if sr != SR:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(SR, sr); y = resample_poly(y, SR // g, sr // g).astype(np.float32)
    return y


def prepare(script: str, refs: dict[str, str], adapter: str = VOICE, extra: tuple[str, ...] = ()) -> dict[str, Voice]:
    """Render every spoken turn up front; returns voices for call.render. refs: {"A": clip, "B": clip}, each 6-12 s of a
    voice you have permission to use."""
    turns = [t for t in parse(script) if not t.slot]
    for w in sorted({t.speaker for t in turns}):
        if not refs.get(w) or not Path(refs[w]).is_file(): raise ValueError(f"speaker {w} needs a reference clip")
    todo = list(dict.fromkeys((t.speaker, t.text) for t in turns)); clips: dict[tuple[str, str], np.ndarray] = {}
    with tempfile.TemporaryDirectory() as d:
        rows = [{"ref": str(Path(refs[w]).resolve()), "script": text, "out": f"{d}/{i:04d}.wav"} for i, (w, text) in enumerate(todo)]
        batch = Path(d) / "batch.jsonl"; batch.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        subprocess.run([sys.executable, str(GENERATOR), "--batch", str(batch), "--model", "base", "--adapter", adapter,
                        "--max-chunk-s", "36", *extra], check=True)
        for key, r in zip(todo, rows):
            if not Path(r["out"]).exists(): raise RuntimeError(f"no audio for {key[0]}: {key[1][:60]!r} (see the generator's log above)")
            clips[key] = load(r["out"])
    return {w: (lambda text, w=w: clips[(w, text)]) for w in {k[0] for k in todo}}
