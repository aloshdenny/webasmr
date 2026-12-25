"""A two-person call script -> a timeline -> one stereo file.

    A: Hey... [pause 1.2s] you made it. How was your day?
    B: <gap 0.6s> Long. I'm so tired.
    A: <overlap 0.3s> Mm, come here. [breathing] Tell me everything.
    B: <slot 2.0s>

A is the companion and B the caller. A turn may start with one timing mark: <gap Xs> waits X seconds after the turn
before it, <overlap Xs> starts X seconds before that turn ends. <slot Xs> is a silence left for a live caller. Inline
[tags] belong to the voice model and pass through untouched. These are the marks dataset/t2a_text/build_call.py writes.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Callable

import numpy as np

SR = 24000
DEFAULT_GAP = 0.4
LINE = re.compile(r"^([AB]):\s*(.*)$")
MARK = re.compile(r"^<(gap|overlap|slot) (\d+(?:\.\d+)?)s>\s*")
Voice = Callable[[str], np.ndarray]    # one turn's text -> mono float32 at SR


@dataclass
class Turn:
    speaker: str
    text: str                # "" for a slot
    offset: float            # seconds after the previous turn's end; negative = overlap
    slot: float = 0.0        # seconds of silence left for a live caller


@dataclass
class Placed:
    turn: Turn
    start: float
    end: float


def parse(script: str) -> list[Turn]:
    turns: list[Turn] = []
    for n, raw in enumerate(script.splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("#"): continue
        m = LINE.match(raw.strip())
        if not m: raise ValueError(f"line {n}: expected 'A: ...' or 'B: ...', got {raw.strip()!r}")
        who, text = m.groups(); offset, slot = DEFAULT_GAP if turns else 0.0, 0.0
        k = MARK.match(text)
        if k:
            kind, secs, text = k.group(1), float(k.group(2)), text[k.end():]
            if kind == "slot":
                if text: raise ValueError(f"line {n}: a <slot> is silence, it cannot have words")
                offset, slot = 0.0, secs
            else: offset = secs if kind == "gap" else -secs
        if MARK.match(text): raise ValueError(f"line {n}: only one timing mark per turn")
        if not text and not slot: raise ValueError(f"line {n}: empty turn")
        turns.append(Turn(who, text.strip(), offset, slot))
    if not turns: raise ValueError("empty script")
    return turns


def place(turns: list[Turn], seconds: list[float]) -> list[Placed]:
    """Start and end of every turn. Nobody starts before 0, or before their own previous turn has ended."""
    out: list[Placed] = []; own = {"A": 0.0, "B": 0.0}
    for t, s in zip(turns, seconds, strict=True):
        start = max(0.0, (out[-1].end if out else 0.0) + t.offset, own[t.speaker])
        out.append(Placed(t, start, start + s)); own[t.speaker] = start + s
    return out


def mix(placed: list[Placed], audio: list[np.ndarray], width: float = 0.35) -> np.ndarray:
    """[n, 2] stereo with constant-power panning: A a little left, B a little right. width 0 = both centred, 1 = hard."""
    if not 0 <= width <= 1: raise ValueError("width must be between 0 and 1")
    out = np.zeros((max((round(p.start * SR) + len(a) for p, a in zip(placed, audio, strict=True)), default=0), 2), np.float32)
    for p, a in zip(placed, audio):
        th = (1 + (width if p.turn.speaker == "B" else -width)) * np.pi / 4; i = round(p.start * SR)
        out[i:i + len(a), 0] += a * np.cos(th); out[i:i + len(a), 1] += a * np.sin(th)
    peak = float(np.abs(out).max(initial=0.0))
    return out / peak * 0.99 if peak > 0.99 else out


def render(script: str, voices: dict[str, Voice], width: float = 0.35) -> tuple[np.ndarray, list[Placed]]:
    turns = parse(script)
    missing = {t.speaker for t in turns if not t.slot} - set(voices)
    if missing: raise ValueError(f"no voice for {', '.join(sorted(missing))}")
    audio = [np.zeros(round(t.slot * SR), np.float32) if t.slot else np.asarray(voices[t.speaker](t.text), np.float32) for t in turns]
    placed = place(turns, [len(a) / SR for a in audio])
    return mix(placed, audio, width), placed
