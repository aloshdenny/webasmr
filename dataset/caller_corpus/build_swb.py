#!/usr/bin/env python3
"""Two-sided caller-training calls from Switchboard (ISIP word alignments, OpenSLR 5, unrestricted) and SwDA
(cgpotts/swda, CC-BY-NC-SA-3.0, research use).

Unlike the ASMR calls, every caller slot here has the caller's REAL words, so every slot trains (no teacher fills).
Each conversation gives two orientations (either side as the caller B), cut into windows of <= --max-slots caller slots.
Same slot format and system prompt as build_train_inputs.py, with header register=sfw delivery=normal.

SwDA conversations (1,155): text = SwDA utterances (punctuated, case, disfluency markup stripped), timed by aligning
their words to the ISIP word times; slot kind from the dialogue-act tag (ny/na/aa -> yes, nn/ng/ar -> no,
b^m -> echo, b/bk -> backchannel, else open). Remaining conversations: ISIP segment text, lightly cased, kind by regex.
Every window goes through screens.screen_text(register='sfw'); a failing window is dropped.

  python build_swb.py --isip src/swb_ms98_transcriptions --swda src/swda --out swb_calls.jsonl
"""
import argparse, csv, difflib, glob, hashlib, json, os, re, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, os.path.join(os.environ.get("T2A_PROJECT", str(Path(__file__).resolve().parents[2])), "dataset", "t2a_text"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from screens import passed, screen_text  # noqa: E402
import ast  # noqa: E402
SYS = next(ast.literal_eval(n.value) for n in ast.parse(open(Path(__file__).resolve().parent / "build_sft.py").read()).body
           if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "SYS" for t in n.targets))  # same prompt, no zstandard import

HEADER = "#t2a v=1 mode=call register=sfw delivery=normal"
DROP = {"[silence]", "[noise]", "[vocalized-noise]", "<b_aside>", "<e_aside>"}
YES = re.compile(r"^\W*(yes|yeah|yep|yup|uh-huh|uh huh|mhm|mm-hm|sure|right|exactly|definitely|absolutely)\b", re.I)
NO = re.compile(r"^\W*(no|nope|nah|not really|uh-uh)\b", re.I)
ACT = {"ny": "yes", "na": "yes", "aa": "yes", "nn": "no", "ng": "no", "ar": "no", "b^m": "echo", "b": "backchannel", "bk": "backchannel"}


def norm_tok(w):
    w = w.lower()
    m = re.match(r"^\[laughter-(.+)\]$", w)
    if m: w = m.group(1)
    w = re.sub(r"\[[^\]]*\]", "", w).replace("_1", "").strip("-")
    return re.sub(r"[^a-z']", "", w)


def isip_words(path):
    out = []
    for l in open(path, errors="replace"):
        p = l.split()
        if len(p) < 4 or p[3] in DROP: continue
        t = norm_tok(p[3])
        if t: out.append((float(p[1]), float(p[2]), t))
    return out


def isip_segments(path):
    segs = []
    for l in open(path, errors="replace"):
        p = l.split(maxsplit=3)
        if len(p) < 4: continue
        words = []
        for w in p[3].split():
            if w in DROP: continue
            if w == "[laughter]": words.append("[laughs]"); continue
            m = re.match(r"^\[laughter-(.+)\]$", w)
            if m: w = m.group(1)
            w = re.sub(r"\[[^\]]*\]", "", w).replace("_1", "")
            if w.strip("-"): words.append(w)
        if words: segs.append((float(p[1]), float(p[2]), case(" ".join(words)), None))
    return segs


def case(t):
    t = re.sub(r"\bi\b", "I", t); t = re.sub(r"\bi'(m|ll|d|ve)\b", r"I'\1", t)
    t = re.sub(r"[,;:\s]+$", "", t)                       # SwDA marks a cut-off utterance with a trailing comma
    t = re.sub(r"[,;:]\s*([.?!])", r"\1", t)
    t = t[0].upper() + t[1:] if t and t[0].isalpha() else t
    return t if not t or t[-1] in ".?!]" else t + "."


def clean_swda(t):
    t = re.sub(r"<<[^>]*>>", " ", t)
    t = re.sub(r"<(laughter|laugh)>", " LAUGHSMARK ", t, flags=re.I)
    t = re.sub(r"<[^>]*>", " ", t)
    t = re.sub(r"\{[DFCEA]\s", "", t).replace("}", "")
    t = re.sub(r"[\[\]+#/]", " ", t).replace("((", "").replace("))", "").replace("-/", " ")
    t = re.sub(r"\s+([,.?!])", r"\1", " ".join(t.split()))
    t = re.sub(r"^[,.\s]+", "", t).strip(" -").replace("LAUGHSMARK", "[laughs]")
    t = re.sub(r"(\[laughs\])[,.]", r"\1", t)
    return case(t) if t else ""


def swda_convs(root):
    convs = defaultdict(list)
    for f in glob.glob(os.path.join(root, "sw*utt", "*.utt.csv")):
        for r in csv.DictReader(open(f, newline="", errors="replace")):
            convs[r["conversation_no"]].append(r)
    for k in convs: convs[k].sort(key=lambda r: int(r["transcript_index"]))
    return convs


def time_swda(rows, words, side):
    """SwDA utterances of one side -> (start, end, text, kind) using ISIP word times (difflib token alignment)."""
    utts, toks, owner = [], [], []
    for r in rows:
        if r["caller"] != side: continue
        text = clean_swda(r["text"]); tag = r["act_tag"].split(",")[0].strip()
        if not text: continue
        i = len(utts); utts.append([None, None, text, ACT.get(tag, "open"), tag])
        for w in re.findall(r"[a-z']+", text.lower().replace("[laughs]", "")): toks.append(w); owner.append(i)
    iw = [w[2] for w in words]
    sm = difflib.SequenceMatcher(None, toks, iw, autojunk=False)
    for a, b, n in sm.get_matching_blocks():
        for j in range(n):
            u = utts[owner[a + j]]; s, e, _ = words[b + j]
            u[0] = s if u[0] is None else min(u[0], s); u[1] = e if u[1] is None else max(u[1], e)
    matched = sum(n for _, _, n in sm.get_matching_blocks())
    # utterances with no matched word: place them right after the previous timed one
    last = 0.0
    for u in utts:
        if u[0] is None: u[0] = u[1] = last + 0.01
        last = u[1]
    return [tuple(u[:4]) for u in utts], matched / max(1, len(toks))


def turns(utts_a, utts_b, caller):
    """Interleave both sides by start time; consecutive same-speaker utterances merge into one turn."""
    ev = sorted([(s, e, t, k, "A") for s, e, t, k in utts_a] + [(s, e, t, k, "B") for s, e, t, k in utts_b])
    out = []
    for s, e, t, k, who in ev:
        role = "B" if who == caller else "A"
        if out and out[-1]["role"] == role:
            o = out[-1]; gap = s - o["end"]
            o["text"] += (f" [pause {gap:.1f}s] " if role == "A" and gap >= 1.0 else " ") + t
            o["end"] = max(o["end"], e); o["kinds"].append(k)
        else:
            out.append({"role": role, "start": s, "end": e, "text": t, "kinds": [k]})
    return out


def kind_of(t):
    ks = [k for k in t["kinds"] if k]
    if ks:
        for want in ("no", "yes", "echo"):
            if ks[0] == want: return want
        return ks[0]
    return "yes" if YES.match(t["text"]) else "no" if NO.match(t["text"]) else "open"


def windows(ts, max_slots, min_slots):
    cur, n = [], 0
    for t in ts:
        if t["role"] == "B" and n >= max_slots:
            yield cur; cur, n = [], 0
        cur.append(t); n += t["role"] == "B"
    if n >= min_slots: yield cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--isip", required=True); ap.add_argument("--swda", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--isip-out", help="calls not in SwDA (ISIP text, lightly cased) go here")
    ap.add_argument("--max-slots", type=int, default=40); ap.add_argument("--min-slots", type=int, default=5)
    ap.add_argument("--min-align", type=float, default=0.8, help="drop a SwDA side whose words align below this")
    a = ap.parse_args()
    meta = {r["conversation_no"]: r for r in csv.DictReader(open(os.path.join(a.swda, "swda-metadata.csv")))}
    sw = swda_convs(a.swda); st = Counter(); kinds = Counter()
    fo = {"swda": open(a.out, "w"), "isip": open(a.isip_out, "w") if a.isip_out else None}
    for d in sorted(glob.glob(os.path.join(a.isip, "*", "*"))):
        conv = os.path.basename(d); fA = os.path.join(d, f"sw{conv}A-ms98-a-"); fB = os.path.join(d, f"sw{conv}B-ms98-a-")
        if not (os.path.exists(fA + "word.text") and os.path.exists(fB + "word.text")): st["missing_side"] += 1; continue
        if conv in sw:
            src = "swda"
            ua, ra = time_swda(sw[conv], isip_words(fA + "word.text"), "A")
            ub, rb = time_swda(sw[conv], isip_words(fB + "word.text"), "B")
            if min(ra, rb) < a.min_align: st["swda_low_align"] += 1; continue
        else:
            src = "isip"
            if not fo["isip"]: continue
            ua, ub = isip_segments(fA + "trans.text"), isip_segments(fB + "trans.text")
        topic = (meta.get(conv, {}).get("topic_description") or "").strip().lower()
        title = f"Phone call between two strangers: {topic}" if topic else "Phone call between two strangers"
        for caller in ("A", "B"):
            for wi, win in enumerate(windows(turns(ua, ub, caller), a.max_slots, a.min_slots)):
                lines, refs, n = [HEADER], {}, 0
                for t in win:
                    if t["role"] == "A": lines.append("A: " + t["text"])
                    else:
                        n += 1  # the prompt's convention is ~2.5 words/s; Switchboard talk is faster, so a slot is never shorter than that
                        secs = round(max(0.3, t["end"] - t["start"], len(t["text"].split()) / 2.5), 1)
                        lines.append(f"B: <slot {secs:.1f}s>"); refs[n] = {"secs": secs, "ref": t["text"], "kind": kind_of(t)}
                body = "\n".join(lines)
                sc = screen_text(body, "sfw")
                if not passed(sc): st["blocked_by_screens"] += 1; st.update("blocked_" + k for k, v in sc.items() if v == "block"); continue
                user = f"Title: {title}\nThe call has {n} caller slots.\n\n" + body
                split = "dev" if int(hashlib.md5(conv.encode()).hexdigest()[:8], 16) % 20 == 0 else "train"
                row = {"id": f"swb-{conv}-{caller}-{wi}", "creator": f"swb-{conv}", "source": src, "split": split,
                       "span_min": round((win[-1]["end"] - win[0]["start"]) / 60, 1),
                       "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": user}], "refs": refs}
                fo[src].write(json.dumps(row, ensure_ascii=False) + "\n")
                st[f"{src}_{split}_rows"] += 1; st[f"{src}_slots"] += n
                kinds.update(f"{src}:{v['kind']}" for v in refs.values())
    print(json.dumps({"stats": st, "kinds": kinds}, indent=1))


if __name__ == "__main__": main()
