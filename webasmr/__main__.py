"""python -m webasmr examples/goodnight.txt --voice-a her.wav --voice-b him.wav --out call.wav   (--check: parse only)"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

from . import call
from .models import VOICE


def main() -> int:
    ap = argparse.ArgumentParser(prog="webasmr", description="Render a two-person ASMR call from a script.")
    ap.add_argument("script", type=Path); ap.add_argument("--out", type=Path, default=Path("call.wav"))
    ap.add_argument("--voice-a", help="companion's reference clip, 6-12 s"); ap.add_argument("--voice-b", help="caller's reference clip, 6-12 s")
    ap.add_argument("--adapter", default=VOICE); ap.add_argument("--width", type=float, default=0.35, help="stereo separation, 0-1")
    ap.add_argument("--check", action="store_true", help="parse the script and list its turns; no model")
    a = ap.parse_args()
    try:
        script = a.script.read_text(encoding="utf-8"); turns = call.parse(script)
        if a.check:
            for t in turns: print(f"{t.speaker} {t.offset:+.1f}s  {t.text or f'(silence {t.slot:.1f}s for the caller)'}")
            return 0
        from . import voice
        import soundfile as sf
        y, placed = call.render(script, voice.prepare(script, {"A": a.voice_a, "B": a.voice_b}, a.adapter), a.width)
    except (OSError, ValueError, RuntimeError) as e: print(f"webasmr: {e}", file=sys.stderr); return 2
    sf.write(a.out, y, call.SR)
    for p in placed: print(f"{p.start:7.2f}-{p.end:7.2f}  {p.turn.speaker}  {p.turn.text or '(silence)'}")
    print(f"{a.out}  {len(y) / call.SR:.1f} s"); return 0


if __name__ == "__main__":
    raise SystemExit(main())
