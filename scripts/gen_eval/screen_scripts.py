#!/usr/bin/env python3
"""Run every eval script line (tagged + untagged lines, story sentences, whole stories) through the project's
dataset/t2a_text/screens.py (screen_text, passed). Writes screens.json; exits 1 if anything is blocked.
  T2A_PROJECT=~/vscode/text2asmr-t2a-v2 python screen_scripts.py scripts_text.json screens.json"""
import json, os, re, sys
from pathlib import Path
repo = Path(os.environ.get("T2A_PROJECT", Path.home() / "vscode/text2asmr-t2a-v2"))
sys.path.insert(0, str(repo / "dataset/t2a_text"))
from screens import screen_text, passed, SCREENS_VERSION
spec = json.load(open(sys.argv[1]))
texts = []
for l in spec["lines"]:
    texts.append(" ".join(l.replace("{TAG}", "").split()))
    texts += [l.replace("{TAG}", f"[{t}]") for t in spec["tags"]]
for name, s in spec["stories"].items():
    texts.append(s)
    texts += [x for x in re.split(r"(?<=[.!?])\s+", s) if x.strip()]
rows = [{"text": t, "screens": screen_text(t), "passed": passed(screen_text(t))} for t in texts]
bad = [r for r in rows if not r["passed"]]
json.dump({"screens_version": SCREENS_VERSION, "n": len(rows), "blocked": bad, "rows": rows}, open(sys.argv[2], "w"), indent=1)
print(f"{SCREENS_VERSION}: {len(rows)} texts screened, {len(bad)} blocked")
for r in bad: print("BLOCKED", r["screens"], r["text"][:100])
sys.exit(1 if bad else 0)
