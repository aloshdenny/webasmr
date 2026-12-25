from pathlib import Path

import numpy as np
import pytest

from webasmr import call, voice
from webasmr.voice_control import Settings, apply, split

EX = (Path(__file__).parents[1] / "examples" / "goodnight.txt").read_text()
tone = lambda secs, amp=0.1: (lambda text: np.full(int(secs * call.SR), amp, np.float32))


def test_example_parses_and_keeps_the_voice_model_tags():
    t = call.parse(EX)
    assert [x.speaker for x in t] == list("ABABABA") and "[pause 1.0s]" in t[0].text and t[5].slot == 2.0 and t[5].text == ""


def test_gaps_overlaps_and_slots_land_where_the_script_says():
    y, p = call.render("A: one\nB: <gap 0.5s> two\nA: <overlap 0.25s> three\nB: <slot 2.0s>\nA: <gap 0.5s> four", {"A": tone(1), "B": tone(1)})
    assert [(x.start, x.end) for x in p] == [(0, 1), (1.5, 2.5), (2.25, 3.25), (3.25, 5.25), (5.75, 6.75)]
    assert y.shape == (int(6.75 * call.SR), 2) and np.abs(y[int(3.5 * call.SR):int(5.5 * call.SR)]).max() == 0


def test_nobody_talks_over_themselves():
    p = call.place(call.parse("A: one\nB: <overlap 0.9s> two\nA: <overlap 5.0s> three"), [2.0, 0.2, 1.0])
    assert p[1].start == pytest.approx(1.1) and p[2].start == 2.0


def test_speakers_sit_on_their_own_side_and_loud_mixes_do_not_clip():
    y, _ = call.render("A: one\nB: <gap 0.0s> two", {"A": tone(1), "B": tone(1)})
    a, b = y[100], y[-100]
    assert a[0] > a[1] and b[1] > b[0] and np.hypot(*a) == pytest.approx(0.1, abs=1e-4)
    assert np.abs(call.render("A: one\nB: <overlap 1.0s> two", {"A": tone(1, 0.9), "B": tone(1, 0.9)})[0]).max() <= 0.9901


@pytest.mark.parametrize("bad", ["", "C: hi", "A:", "A: <gap 1.0s>", "A: <slot 1.0s> words", "A: <gap 1.0s> <overlap 1.0s> hi"])
def test_bad_scripts_are_refused(bad):
    with pytest.raises(ValueError): call.parse(bad)


def test_missing_voice_is_refused_but_a_slot_needs_none():
    with pytest.raises(ValueError, match="B"): call.render("A: hi\nB: hey", {"A": tone(1)})
    call.render("A: hi\nB: <slot 1.0s>", {"A": tone(1)})


def test_voice_renders_each_line_once_with_the_released_model(tmp_path, monkeypatch):
    sf = pytest.importorskip("soundfile"); import json
    ref = tmp_path / "ref.wav"; sf.write(ref, np.zeros(call.SR), call.SR); seen = {}
    def fake(cmd, check):
        seen["cmd"] = cmd
        for r in map(json.loads, open(cmd[cmd.index("--batch") + 1])): seen.setdefault("text", []).append(r["script"]); sf.write(r["out"], np.full(call.SR, 0.1), call.SR)
    monkeypatch.setattr(voice.subprocess, "run", fake); s = "A: hi\nB: hey\nA: hi"
    y, p = call.render(s, voice.prepare(s, {"A": str(ref), "B": str(ref)}))
    assert seen["text"] == ["hi", "hey"] and "aoxo/asmr-m1-preview" in seen["cmd"] and len(p) == 3 and np.abs(y).max() > 0.05
    with pytest.raises(ValueError, match="reference"): voice.prepare(s, {"A": str(ref)})


def test_control_tag_is_stripped_and_applied():
    ctl, words = split('<ctl>{"pitch": "+1", "formant": "-0.2"}</ctl> Mm... like this?')
    s = apply(Settings(), ctl); assert words == "Mm... like this?" and (s.pitch, s.formant) == (1, -0.2)
    assert apply(s, {"pitch": "+9", "speed": "=0.1"}).pitch == 4 and apply(s, {"speed": "=0.1"}).speed == 0.8
    assert apply(s, {"reset": True}) == Settings() and apply(s, {"preset": "androgynous"}).pitch == -2


def test_broken_or_unknown_controls_change_nothing_and_are_never_spoken():
    assert split("<ctl>{oops</ctl> Okay.") == (None, "Okay.") and split("Sure. <ctl>{}</ctl>") == (None, "Sure.") and split("Hi.") == (None, "Hi.")
    assert apply(Settings(), {"accent": "Martian", "pitch": "lots", "position": {"azimuth": "left"}, "x": 1}) == Settings()
