"""Spoken voice changes mid-call: the dialogue model starts its reply with one <ctl>{...}</ctl> tag, which is stripped
from the speech and applied to the voice settings. The format is in docs/VOICE_CONTROL.md."""
from __future__ import annotations
import json, re
from dataclasses import dataclass, replace

TAG = re.compile(r"^\s*<ctl>(.*?)</ctl>\s*", re.S)
ANY = re.compile(r"</?ctl>")
RANGE = {"pitch": (-4.0, 4.0), "formant": (-1.0, 1.0), "speed": (0.8, 1.2), "warmth": (-1.0, 1.0)}
ACCENTS = {"American", "British", "Australian", "Irish", "Scottish", "Indian"}


@dataclass(frozen=True)
class Settings:
    voice: str = "female"
    accent: str = "American"
    pitch: float = 0.0           # semitones
    formant: float = 0.0
    speed: float = 1.0
    warmth: float = 0.0
    whisper: bool = False
    azimuth: float = 0.0         # -90 = the listener's left ear, 90 = right
    distance: str = "normal"
    motion: str = "still"


def split(reply: str) -> tuple[dict | None, str]:
    """A model reply -> (control, words to speak). A broken tag changes nothing and is never read aloud."""
    m = TAG.match(reply)
    if not m: return None, ANY.sub("", re.sub(r"<ctl>.*?</ctl>", "", reply, flags=re.S)).strip()
    try: ctl = json.loads(m.group(1))
    except json.JSONDecodeError: ctl = None
    return (ctl if isinstance(ctl, dict) else None), ANY.sub("", reply[m.end():]).strip()


def _number(key: str, now: float, v) -> float:
    s = str(v).strip(); lo, hi = RANGE[key]
    try: x = float(s[1:]) if s.startswith("=") else now + float(s) if s[:1] in "+-" else float(s)
    except ValueError: return now
    return round(min(hi, max(lo, x)), 3) if x == x else now


def apply(s: Settings, ctl: dict | None, start: Settings = Settings()) -> Settings:
    """New settings. Values outside the allowed range stop at its edge; unknown keys and values are ignored."""
    if not ctl: return s
    if ctl.get("reset") is True: s = start
    if ctl.get("voice") in ("female", "male"): s = replace(s, voice=ctl["voice"])
    if ctl.get("accent") in ACCENTS: s = replace(s, accent=ctl["accent"])
    if ctl.get("preset") == "default": s = replace(s, pitch=0.0, formant=0.0)
    if ctl.get("preset") == "androgynous":
        s = replace(s, pitch=-2.0, formant=-0.3) if s.voice == "female" else replace(s, pitch=3.0, formant=0.3)
    for k in RANGE:
        if k in ctl: s = replace(s, **{k: _number(k, getattr(s, k), ctl[k])})
    if isinstance(ctl.get("whisper"), bool): s = replace(s, whisper=ctl["whisper"])
    p = ctl.get("position")
    if isinstance(p, dict):
        a = p.get("azimuth")
        if isinstance(a, (int, float)) and not isinstance(a, bool) and a == a: s = replace(s, azimuth=float(min(90, max(-90, a))), motion="still")
        if p.get("distance") in ("close", "normal", "far"): s = replace(s, distance=p["distance"])
        if p.get("motion") in ("ear_to_ear", "circle", "still"): s = replace(s, motion=p["motion"])
    return s
