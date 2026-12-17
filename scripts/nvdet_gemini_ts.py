"""Timestamp + second-opinion pass over human-labelled nvdet clips with Gemini on Vertex.

For each clip in a labelling round, send the audio plus the human answers as context
and ask Gemini where each labelled sound is (start/end seconds within the clip), or
whether it can't hear it. Output is one JSON line per clip, resumable.

Auth: application-default credentials in a separate gcloud config dir
(CLOUDSDK_CONFIG=~/.config/gcloud-t2a), no API keys.

  python scripts/nvdet_gemini_ts.py --html ~/t2a_labels/round4/label_round4.html \
      --human ~/t2a_labels/round4/human.jsonl --out ~/t2a_labels/gemini_ts/round4.jsonl
"""
import argparse, base64, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("GOOGLE_APPLICATION_CREDENTIALS",
                      os.path.expanduser("~/.config/gcloud-t2a/application_default_credentials.json"))
from google import genai
from google.genai import types

PROJECT = "project-eb04daa2-fa7a-44e0-b8f"
MENU = ["laugh", "giggle", "chuckle", "scream", "shout", "crying", "sigh", "gasp", "breath",
        "cough", "sneeze", "burp", "throat", "sniff", "lipsmack", "whisper", "moan",
        "groan", "whimper", "roar", "growl", "mouth", "speech"]

SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "labelled": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
            "label": {"type": "STRING"},
            "heard": {"type": "BOOLEAN"},
            "start": {"type": "NUMBER"},
            "end": {"type": "NUMBER"},
            "note": {"type": "STRING"}},
            "required": ["label", "heard"]}},
        "other_sounds": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
            "label": {"type": "STRING"},
            "start": {"type": "NUMBER"},
            "end": {"type": "NUMBER"}},
            "required": ["label", "start", "end"]}},
        "speech_over": {"type": "BOOLEAN"},
    },
    "required": ["labelled", "other_sounds", "speech_over"],
}


def human_labels(row):
    out = []
    for a in row.get("answers", []):
        lab = row["cls"] if a == "y" else a
        if lab not in out:
            out.append(lab)
    return out


def prompt(row, labs):
    ev0 = max(0.0, row["event_start"] - row["clip_start"])
    ev1 = max(ev0, row["event_end"] - row["clip_start"])
    named = [l for l in labs if l not in ("none", "other", "speech", "mouth")]
    if row["cls"] not in named:
        named.append(row["cls"])  # always get a verdict on the detector's class
    return (
        "This is a short clip (%.1f s) from a consented adult ASMR / audio-roleplay recording. "
        "A human listener labelled it as containing: %s. An automatic detector flagged '%s' "
        "around %.1f-%.1f s, which may be wrong.\n"
        "1) For each of these labelled sounds: %s, say whether you can hear it and give its "
        "start and end in seconds from the start of this clip (the clearest instance if "
        "several). If not heard, heard=false and a short note why.\n"
        "2) List any other nonverbal vocal sounds with times, using these names where they fit: %s.\n"
        "3) speech_over: true if words are spoken over or through the labelled sound.\n"
        "Times must be within 0-%.1f s."
        % (row["clip_dur"], ", ".join(labs) or "nothing", row["cls"], ev0, ev1,
           ", ".join(named) or "(none)", ", ".join(MENU), row["clip_dur"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", required=True)
    ap.add_argument("--human", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gemini-3-flash-preview")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-tokens-total", type=int, default=2_000_000,
                    help="hard stop once this many tokens have been used in this run")
    a = ap.parse_args()

    html = open(os.path.expanduser(a.html)).read()
    audio = {m.group(1): m.group(2) for m in re.finditer(
        r'data-id="([^"]+)".*?src="data:audio/mpeg;base64,([^"]+)"', html)}
    rows = []
    for line in open(os.path.expanduser(a.human)):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    out = os.path.expanduser(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set()
    if os.path.exists(out):
        for line in open(out):
            try:
                r = json.loads(line)
                if "gemini" in r:
                    done.add(r["id"])
            except json.JSONDecodeError:
                pass
    todo = [r for r in rows if r["id"] not in done and r["id"] in audio]
    missing = [r["id"] for r in rows if r["id"] not in audio]
    print(f"{len(rows)} labelled, {len(done)} done, {len(todo)} to do, {len(missing)} without audio",
          flush=True)

    client = genai.Client(vertexai=True, project=PROJECT, location="global")
    cfg = types.GenerateContentConfig(temperature=0, response_mime_type="application/json",
                                      response_schema=SCHEMA)
    lock = threading.Lock()
    used = [0]
    fo = open(out, "a")

    def one(row):
        with lock:
            if used[0] >= a.max_tokens_total:
                return
        labs = human_labels(row)
        part = types.Part.from_bytes(data=base64.b64decode(audio[row["id"]]), mime_type="audio/mpeg")
        rec = {"id": row["id"], "cls": row["cls"], "human": labs, "clip_dur": row["clip_dur"],
               "det_event": [round(row["event_start"] - row["clip_start"], 2),
                             round(row["event_end"] - row["clip_start"], 2)],
               "model": a.model}
        for attempt in range(5):
            try:
                r = client.models.generate_content(model=a.model, contents=[part, prompt(row, labs)],
                                                   config=cfg)
                tok = r.usage_metadata.total_token_count or 0
                rec["finish"] = str(r.candidates[0].finish_reason) if r.candidates else None
                rec["tokens"] = tok
                rec.pop("error", None)
                try:
                    rec["gemini"] = json.loads(r.text)
                except (TypeError, json.JSONDecodeError):
                    rec["raw"] = r.text
                break
            except Exception as e:  # rate limits / transient errors
                rec["error"] = str(e)[:200]
                tok = 0
                time.sleep(5 * (attempt + 1))
        with lock:
            used[0] += tok
            fo.write(json.dumps(rec) + "\n")
            fo.flush()

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    fo.close()
    print(f"tokens used this run: {used[0]}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
