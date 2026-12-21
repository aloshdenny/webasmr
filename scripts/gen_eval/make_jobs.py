#!/usr/bin/env python3
"""Batch files for run_gen.py. (A) 6 lines x {untagged control, [breathing], [moaning], [oral sounds]} x 2 voices, one
batch per seed (0, 1, 2) = 3 takes. (B) 2 stories x 2 voices. Every text was screened (screens.json, made on the Mac
with dataset/t2a_text/screens.py); a text missing from it, or blocked, stops here."""
import json, sys
from pathlib import Path
ROOT = Path.home() / "alosh/gen_eval"
spec = json.load(open(ROOT / "scripts/scripts_text.json"))
scr = json.load(open(ROOT / "scripts/screens.json"))
ok = {r["text"] for r in scr["rows"] if r["passed"]}
VOICES = ["f", "m"]
COND = {"none": None, "breathing": "breathing", "moaning": "moaning", "oral": "oral sounds"}
(ROOT / "jobs").mkdir(exist_ok=True); (ROOT / "scripts_txt").mkdir(exist_ok=True)
items = []
for li, line in enumerate(spec["lines"]):
    for c, tag in COND.items():
        text = line.replace("{TAG}", f"[{tag}]") if tag else " ".join(line.replace("{TAG}", "").split())
        assert text in ok, f"not screened / blocked: {text}"
        p = ROOT / "scripts_txt" / f"A_l{li}_{c}.txt"; p.write_text(text)
        items.append((li, c, p))
for s in (0, 1, 2):
    with open(ROOT / f"jobs/A_s{s}.jsonl", "w") as f:
        for v in VOICES:
            for li, c, p in items:
                f.write(json.dumps({"ref": str(ROOT / f"refs/{v}_clean.wav"), "script": str(p),
                                    "out": str(ROOT / f"out/A/{v}/l{li}_{c}_s{s}.wav")}) + "\n")
with open(ROOT / "jobs/B.jsonl", "w") as f:
    for name, story in spec["stories"].items():
        assert story in ok, name
        p = ROOT / "scripts_txt" / f"B_{name}.txt"; p.write_text(story)
        for v in VOICES:
            f.write(json.dumps({"ref": str(ROOT / f"refs/{v}_clean.wav"), "script": str(p),
                                "out": str(ROOT / f"out/B/{name}_{v}.wav")}) + "\n")
print("jobs written:", len(items) * len(VOICES), "A rows per seed, 4 B rows")
