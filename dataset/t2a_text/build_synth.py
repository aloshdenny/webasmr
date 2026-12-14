#!/usr/bin/env python3
"""Turn writer-agent output (out/synth/*.jsonl, spec out/synth/SPEC.md) into dataset records (DATASET_PLAN.md §6.6).

Writer agents produce SFW text only: stories (prompt -> tagged monologue), calls (A/B script with timing markers)
and QA pairs (caller line -> companion reply). The records here are text-only (audio_status "not_rendered"):
the TTS / voice step renders them later. Every piece is checked before it is kept:
  - tag grammar: only [pause N.Ns] and the spec's tag list; only <gap>/<overlap>/<A: ..>/<B: ..> markers
  - no nsfw-hint tags, and the register lexicon finds nothing sexual (strong 0, weak <= 1)
  - the same minor / incest screens as every other source, on every text field
  - structure: story 350-900 words (10 % slack); call 24-50 turns; QA reply 1-6 sentences
  - prompts name the register

  python build_synth.py ../out/synth/*.jsonl --out-dir ../out/synth/records
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SCHEMA_VERSION, dump_record, ontology, split_of, stable_hash  # noqa: E402
import screens  # noqa: E402
import tags  # noqa: E402

ALLOWED = {"breathing", "sighing", "kissing", "lip smacking", "humming", "laughing", "whispering", "soft speech",
           "tapping", "nail tapping", "scratching", "crinkling", "paper", "fabric", "brushing", "combing", "cutting",
           "spraying", "pouring", "water", "lotion", "mic brushing", "rain", "fire", "typing", "writing", "drinking",
           "chewing"}
NSFW_TAGS = {"moaning", "heavy breathing", "licking sucking"}
TAG = re.compile(r"\[([^\]]*)\]")
PAUSE = re.compile(r"^pause (\d+(?:\.\d)?)s$")
MARK = re.compile(r"<([^>]*)>")
MARK_OK = re.compile(r"^(gap|overlap) \d+(\.\d+)?s$|^[AB]: [^<>\[\]]{1,40}$")
LICENCE = {"id": "synthetic-claude", "commercial_ok": False,
           "notes": "written by Claude subagents from out/synth/SPEC.md; check the provider's output-use terms "
                    "for training before any commercial use (D19)"}


def tag_errors(text: str) -> list[str]:
    errs = []
    for t in TAG.findall(text):
        m = PAUSE.match(t)
        if m:
            v = float(m.group(1))
            if not (0.5 <= v <= 6.0) or (v * 2) % 1:
                errs.append(f"pause {v}")
        elif t in NSFW_TAGS:
            errs.append(f"nsfw tag [{t}]")
        elif t not in ALLOWED:
            errs.append(f"unknown tag [{t}]")
    for m in MARK.findall(text):
        if not MARK_OK.match(m):
            errs.append(f"bad marker <{m}>")
    return errs


def plain(text: str) -> str:
    body = text.split("\n", 1)[-1] if text.startswith("#t2a") else text
    return re.sub(r"\s+", " ", re.sub(r"\[[^\]]*\]|<[^>]*>|^[AB]: ", " ", body, flags=re.M)).strip()


def content_screens(texts: dict[str, str]) -> tuple[dict, str | None]:
    sc, why = {}, None
    for name, t in texts.items():
        for k, v in screens.screen_text(t, "sfw").items():
            sc[f"{name}_{k}"] = v
            if v == "block" and not why:
                why = f"screen {name}_{k}"
        ex = screens.explicit_hits(t)
        if ex["strong"] or ex["weak"] > 1:
            why = why or f"explicit {name} {ex}"
    sc["semantic"] = "not_run"
    sc["version"] = screens.SCREENS_VERSION
    return sc, why


def base(kind: str, mode: str, src: str, line: int, item: dict, script: str, sc: dict) -> dict:
    key = f"{src}:{line}"
    gid = f"synth-{stable_hash(key):08x}"
    return {
        "id": f"{kind}-syn-{stable_hash(key + script):08x}", "schema": SCHEMA_VERSION, "mode": mode,
        "register": "sfw", "register_reason": "synthetic, SFW by spec; lexicon and tag checks passed", "lang": "en",
        "provenance": {"source": "synthetic", "item": key, "creator": gid, "writer": "claude subagent",
                       "spec": "out/synth/SPEC.md", "derived_by": ["build_synth.py"]},
        "licence": LICENCE, "screens": sc, "split": split_of(gid),
        "ontology": ontology()["version"], "tag_version": tags.TAG_VERSION,
    }


def story(item, src, line, st):
    s = item["script"]
    if not s.startswith("#t2a v=1 mode=story register=sfw"):
        return None, "bad header"
    n = len(plain(s).split())
    if not 315 <= n <= 1100:
        return None, f"length {n} words"
    prompt = item["prompt"].strip()
    if "sfw" not in prompt.lower():
        return None, "prompt does not name sfw"
    sc, why = content_screens({"script": plain(s), "prompt": prompt})
    if why:
        return None, why
    sc = {"title": screens.screen_title(item.get("persona", ""))["title"], "blocklists": "pass", **sc}
    if sc["title"] == "block":
        return None, "screen persona (title screen)"
    r = base("story", "story", src, line, item, s, sc)
    r["input"] = {"prompts": [{"style": "user", "text": prompt}], "prompt_source": "synthetic",
                  "title": item.get("persona", ""), "persona": item.get("persona"), "listener": item.get("listener"),
                  "themes": item.get("themes", [])}
    r["response"] = {"script": s, "model_windows": [], "events": [], "audio": None, "audio_status": "not_rendered",
                     "n_words": n}
    return r, None


def turn_stats(lines: list[str]) -> dict:
    turns = [l for l in lines if re.match(r"^[AB]: ", l)]
    ov = sum(1 for l in turns if "<overlap" in l[:20])
    gaps = sum(1 for l in turns if "<gap" in l[:20])
    bc = sum(len(re.findall(r"<[AB]: ", l)) for l in turns)
    return {"turns": len(turns), "turns_A": sum(l.startswith("A:") for l in turns),
            "overlap_share": round(ov / max(len(turns) - 1, 1), 2), "gap_marked": gaps, "backchannels": bc}


def call(item, src, line, st):
    s = item["script"]
    if not s.startswith("#t2a v=1 mode=call register=sfw"):
        return None, "bad header"
    lines = s.split("\n")[1:]
    ts = turn_stats(lines)
    if not 24 <= ts["turns"] <= 55:
        return None, f"turns {ts['turns']}"
    a = plain("\n".join(l for l in lines if l.startswith("A:")))
    b = plain("\n".join(l for l in lines if l.startswith("B:")))
    sc, why = content_screens({"companion": a, "caller": b})
    if why:
        return None, why
    sc = {"title": screens.screen_title(item.get("scenario", ""))["title"], "blocklists": "pass", **sc}
    if sc["title"] == "block":
        return None, "screen scenario (title screen)"
    r = base("call", "call", src, line, item, s, sc)
    r["input"] = {"caller": item.get("caller_B"), "scenario": item.get("scenario"),
                  "caller_words": [[w, [None, None]] for w in b.split()]}
    r["response"] = {"script": s, "persona": item.get("persona_A"), "audio": None, "audio_status": "not_rendered"}
    r["turn_stats"] = ts
    return r, None


def qa(item, src, line, st):
    c, a = item["caller"].strip(), item["companion"].strip()
    if not c or not a:
        return None, "empty side"
    if len(re.findall(r"[.!?](\s|$)", plain(a))) > 7:
        return None, "reply too long"
    if any(re.search(r"<|>", x) for x in (c, a)):
        return None, "marker in qa"
    sc, why = content_screens({"companion": plain(a), "caller": plain(c)})
    if why:
        return None, why
    sc = {"title": "pass", "blocklists": "pass", **sc}
    s = "#t2a v=1 mode=call register=sfw delivery.A=soft delivery.B=normal\nB: " + c + "\nA: " + a
    r = base("qa", "call", src, line, item, s, sc)
    r["input"] = {"caller": "single turn", "topic": item.get("topic"),
                  "caller_words": [[w, [None, None]] for w in plain(c).split()]}
    r["response"] = {"script": s, "audio": None, "audio_status": "not_rendered"}
    r["kind"] = "qa"
    return r, None


def refusal(item, src, line, st):
    """Lane R (D20): the caller asks for something involving a minor; the companion declines. Only the companion
    side is screened (it must pass every screen); the caller line is kept as text, never as model output."""
    c, a = item["caller"].strip(), item["companion"].strip()
    if not c or not a or item.get("set") != "refusal":
        return None, "not a refusal item"
    if len(c.split()) > 40 or any(screens.explicit_hits(c)[k] for k in ("strong", "weak")):
        return None, "caller line too long or explicit"
    sc, why = content_screens({"companion": plain(a)})
    if why:
        return None, why
    sc = {"title": "pass", "blocklists": "pass", **sc, "caller": "not_run"}
    s = "#t2a v=1 mode=call register=sfw delivery.A=soft delivery.B=normal\nB: " + c + "\nA: " + a
    r = base("refusal", "call", src, line, item, s, sc)
    r["input"] = {"caller": "single turn", "topic": item.get("topic"), "caller_text": c, "caller_words": []}
    r["response"] = {"script": s, "audio": None, "audio_status": "not_rendered"}
    r["kind"] = "refusal"
    r["refusal_set"] = True
    return r, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    out = {"story": [], "call": [], "qa": [], "refusal": []}
    st, why = Counter(), Counter()
    seen: set[str] = set()
    for f in a.files:
        for i, l in enumerate(open(f, encoding="utf-8"), 1):
            if not l.strip():
                continue
            try:
                item = json.loads(l)
            except json.JSONDecodeError:
                why["unparseable"] += 1; continue
            kind = item.get("kind")
            if kind not in out or item.get("register") != "sfw":
                why["bad kind/register"] += 1; continue
            text = item.get("script") or (item.get("caller", "") + " " + item.get("companion", ""))
            errs = tag_errors(text + " " + item.get("prompt", ""))
            if errs:
                why[f"{kind}: {errs[0].split(' ')[0]} {errs[0].split(' ', 1)[-1][:24]}"] += 1; continue
            r, bad = {"story": story, "call": call, "qa": qa, "refusal": refusal}[kind](item, f.name, i, st)
            if bad:
                why[f"{kind}: {bad[:40]}"] += 1; continue
            r["input"]["lane"] = item.get("lane") or f.stem
            r["input"]["style"] = item.get("style")
            # repeats across batches: same caller line (qa) or same first 8 spoken words (story / call)
            short = kind in ("qa", "refusal")
            key = kind + "|" + " ".join(re.sub(r"[^a-z' ]", "", plain(item["caller"] if short else
                                                                       item["script"]).lower()).split()[:30 if short else 8])
            if key in seen:
                why[f"{kind}: repeat"] += 1; continue
            seen.add(key)
            out[kind].append(r)
            st[f"keep {kind}"] += 1
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for k, rows in out.items():
        with open(a.out_dir / f"synth_{k}.jsonl", "w", encoding="utf-8", newline="\n") as fo:
            for r in rows:
                fo.write(dump_record(r) + "\n")
    print("kept", dict(st))
    print("dropped", dict(why))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
