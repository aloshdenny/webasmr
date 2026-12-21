#!/usr/bin/env python3
"""generate_t2a_v1.py, unchanged, run in --batch mode; the only addition is that each render's trimmed windows (the
pieces assemble() joins: align-trimmed, before gate/watermark) are also written as <out>.takes/winNN.wav, so
per-window metrics are measured on exactly what went into the finished file. All CLI args pass through."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import soundfile as sf
import generate_t2a_v1 as G
_assemble = G.assemble
def assemble(pieces, chunks, sr, a, pauses, wants=None):
    d = Path(str(Path(a.out).with_suffix("")) + ".takes")
    for i, (w, _, _) in enumerate(pieces):
        sf.write(d / f"win{i:02d}.wav", w, sr, subtype="PCM_16")
    return _assemble(pieces, chunks, sr, a, pauses, wants)
G.assemble = assemble
sys.argv = ["generate_t2a_v1.py"] + sys.argv[1:]
raise SystemExit(G.main())
