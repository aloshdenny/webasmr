#!/usr/bin/env python3
"""Blind labelling of nvdet clips by an audio LLM: an open-weight model behind a local vLLM server (--endpoint, default
for adult audio) or OpenRouter. Output field is still called "gemini" for downstream compatibility.

Blind = Gemini gets only the audio and a fixed rubric, never the human answers or the detector's guess, so its
agreement with human labels (--html/--human rounds) is an honest measure, and pool clips are labelled the same way.

  # calibrate on human-labelled rounds (audio embedded in the page)
  python nvdet_gemini_label.py --html ~/t2a_labels/round4/label_round4.html --out ~/t2a_labels/gemini_blind/round4.jsonl
  # label a pool cut by nvdet_gemini_pool.py
  python nvdet_gemini_label.py --clips gemini_pool/clips.jsonl --out gemini_pool/gemini.jsonl

Each output row: id, gemini {sounds[], moan, moan_kind, speech_over}, answers (human-round vocabulary, for nvdet_human.py).
"""
import argparse, base64, json, os, re, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LABELS = ["moan", "groan", "whimper", "scream", "shout", "laugh", "giggle", "chuckle", "sigh", "gasp", "breath", "crying",
          "cough", "sneeze", "sniff", "throat", "burp", "lipsmack", "whisper"]
RUBRIC = """You label short clips (1-8 s) from consented adult ASMR / audio-roleplay recordings for a nonverbal-sound detector.
List every NONVERBAL vocal sound you hear, with start/end seconds within the clip and your confidence (0-1).
Use only these labels: %s.
Definitions:
- moan: a wordless voiced vocalisation (a hum-like "mmm", "ahh", "ohh") made for its own sake, pleasure or effort.
- groan: a lower, effortful or pained wordless sound. whimper: a high, small, shaky wordless sound.
- NOT a moan: words spoken in a breathy, sighing or moaning tone. That is speech, even if it sounds sensual.
- breath: audible in/out breathing without voice. sigh: a long audible exhale, may be lightly voiced.
- giggle: short, light, high laugh bursts. chuckle: soft, low, closed-mouth laugh. laugh: full open laughter.
Then answer:
- moan: true if at least one wordless moan is audible anywhere in the clip.
- moan_kind: "vocal" (a real wordless moan), "moaned_speech" (only words said in a moaning tone), or "none".
- speech_over: true if words are spoken during or over the nonverbal sounds.""" % ", ".join(LABELS)

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["sounds", "moan", "moan_kind", "speech_over"],
          "properties": {
              "sounds": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                                    "required": ["label", "start", "end", "confidence"],
                                                    "properties": {"label": {"type": "string", "enum": LABELS},
                                                                   "start": {"type": "number"}, "end": {"type": "number"},
                                                                   "confidence": {"type": "number"}}}},
              "moan": {"type": "boolean"},
              "moan_kind": {"type": "string", "enum": ["vocal", "moaned_speech", "none"]},
              "speech_over": {"type": "boolean"}}}


def answers(g, min_conf):
    """Gemini output -> the human-round answer vocabulary that nvdet_human.classes() understands."""
    out = set()
    for s in g.get("sounds", []):
        if s.get("confidence", 0) >= min_conf and s["label"] not in ("lipsmack", "whisper"):
            out.add(s["label"])
    if g.get("moan_kind") != "vocal": out.discard("moan")          # moaned speech is not a moan (the r5 failure mode)
    elif g.get("moan"): out.add("moan")
    if g.get("speech_over") or g.get("moan_kind") == "moaned_speech": out.add("speech")
    return sorted(out) or ["none"]


def load_items(a):
    if a.html:
        h = open(os.path.expanduser(a.html)).read()
        aud = {m.group(1): m.group(2) for m in re.finditer(r'data-id="([^"]+)".*?src="data:audio/mpeg;base64,([^"]+)"', h)}
        return [{"id": k, "b64": v} for k, v in aud.items()]
    base = Path(a.clips).parent; items = []
    for l in open(a.clips):
        r = json.loads(l); f = base / r["file"]
        if f.exists(): items.append({"id": r["id"], "b64": base64.b64encode(f.read_bytes()).decode(), "meta": r})
    return items


def main():
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--html"); g.add_argument("--clips")
    ap.add_argument("--out", required=True); ap.add_argument("--model", default="google/gemini-3-flash-preview")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--max-usd", type=float, default=30.0, help="stop once OpenRouter reports this much spent in this run")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--endpoint", default="https://openrouter.ai/api/v1/chat/completions",
                    help="any OpenAI-compatible chat endpoint; a local vLLM server (open audio model on our GPU) needs no key")
    a = ap.parse_args()
    local = "openrouter.ai" not in a.endpoint
    key = "local" if local else (os.environ.get("OPENROUTER_API_KEY"))
    if not key: sys.exit("no OpenRouter key in env")
    out = Path(os.path.expanduser(a.out)); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for l in open(out):
            try:
                r = json.loads(l)
                if "gemini" in r: done.add(r["id"])
            except json.JSONDecodeError: pass
    items = [it for it in load_items(a) if it["id"] not in done]
    if a.limit: items = items[: a.limit]
    print(f"{len(done)} done, {len(items)} to label with {a.model}", flush=True)
    lock = threading.Lock(); spent = [0.0]; fo = open(out, "a"); stop = [False]

    def one(it):
        if stop[0]: return
        body = {"model": a.model, "temperature": 0, **({} if local else {"usage": {"include": True}}),
                "response_format": {"type": "json_schema", "json_schema": {"name": "nv_labels", "strict": True, "schema": SCHEMA}},
                "messages": [{"role": "user", "content": [
                    {"type": "input_audio", "input_audio": {"data": it["b64"], "format": "mp3"}},
                    {"type": "text", "text": RUBRIC}]}]}
        rec = {"id": it["id"], "model": a.model}
        if "meta" in it: rec.update({k: it["meta"][k] for k in ("cls", "det_peak", "band", "path", "clip_dur") if k in it["meta"]})
        for attempt in range(4):
            try:
                req = urllib.request.Request(a.endpoint, json.dumps(body).encode(),
                                             {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
                d = json.load(urllib.request.urlopen(req, timeout=120))
                if "error" in d: raise RuntimeError(str(d["error"])[:200])
                txt = d["choices"][0]["message"]["content"]
                gj = json.loads(re.sub(r"^```(json)?|```$", "", txt.strip()).strip())
                rec.update({"gemini": gj, "answers": answers(gj, a.min_conf), "cost": d.get("usage", {}).get("cost"),
                            "finish": d["choices"][0].get("finish_reason")}); rec.pop("error", None)
                break
            except Exception as e:
                msg = getattr(e, "read", lambda: b"")().decode(errors="ignore")[:200] if hasattr(e, "read") else ""
                rec["error"] = (str(e) + " " + msg)[:300]
                if "402" in rec["error"] or "403" in rec["error"]: stop[0] = True; break   # out of credit / key limit
                time.sleep(4 * (attempt + 1))
        with lock:
            spent[0] += rec.get("cost") or 0
            if spent[0] >= a.max_usd: stop[0] = True
            fo.write(json.dumps(rec) + "\n"); fo.flush()

    with ThreadPoolExecutor(a.workers) as ex: list(ex.map(one, items))
    print(f"spent ${spent[0]:.3f} this run{' (stopped early)' if stop[0] else ''}", flush=True)


if __name__ == "__main__": main()
