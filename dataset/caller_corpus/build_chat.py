#!/usr/bin/env python3
"""Two-sided caller-training calls from open chat / roleplay / dialogue corpora (v4 mix, 25 Dec 2026).

Every source becomes the same call format as build_swb.py: A = the speaker the caller answers (character, assistant,
supporter, story partner), B = the caller, whose REAL reply is the slot ref. Only spoken words are kept: quoted speech
when a turn quotes, otherwise the turn minus *actions*, (OOC) and [brackets].

Sources (src/<org>__<name> as downloaded by snapshot_download):
  wildchat   allenai/WildChat-4.8M (ODC-BY)            English roleplay-like chats; B = user
  charcards  0xA50C1A1/DeepSeek-V4.1-Flash-Charcards-Roleplay (CC-BY-4.0); B = user
  chub       NyxKrage/chub-logs-sharegpt                B = human
  limarp     lemonilia/LimaRP (extracted to src/limarp_x) B = the side with shorter turns
  literotica detain/literotica-stories                  runs of alternating quoted paragraphs; B = shorter side
  ao3        Fu01978/ao3_chat                           same as literotica
  soda       allenai/soda (CC-BY-4.0)                   two-speaker dialogues
  esconv     thu-coai/esconv (CC-BY-NC-4.0)             B = help seeker
  expresso   nytopop/expresso-conversational (CC-BY-NC-4.0) improvised two-person talk, text only

Safety: every conversation is screened as a whole (all turns, plus the character card for chub/charcards and the story
metadata for prose); one failing screen drops the whole conversation. LimaRP's allthefallen folder and Blue Moon taboo
board are excluded outright (minor-coded / incest boards). Register (sfw/nsfw) comes from explicit_hits.

  python build_chat.py --src src --out chat_calls.jsonl --stats chat_stats.json
"""
import argparse, glob, hashlib, json, os, random, re, sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, os.path.join(os.environ.get("T2A_PROJECT", str(Path(__file__).resolve().parents[2])), "dataset", "t2a_text"))
from screens import explicit_hits, passed, screen_text  # noqa: E402
import ast  # noqa: E402
SYS = next(ast.literal_eval(n.value) for n in ast.parse(open(Path(__file__).resolve().parent / "build_sft.py").read()).body
           if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "SYS" for t in n.targets))

YES = re.compile(r"^\W*(yes|yeah|yep|yup|yea|uh-huh|uh huh|mhm|mm-hm|mmhm|sure|of course|okay|ok|please)\b", re.I)
NO = re.compile(r"^\W*(no|nope|nah|not really|uh-uh|never)\b", re.I)
QUOTE = re.compile(r"[\"“]([^\"”]{1,600})[\"”]")
REFUSAL = re.compile(r"\b(I'm sorry, but|I cannot|I can't (help|assist|continue|create)|as an AI|language model|OpenAI)\b", re.I)
MAX_SLOTS, MIN_SLOTS, MAX_A_CHARS, MAX_B_WORDS, MAX_USER_CHARS = 30, 4, 600, 30, 16000
# Extra conservative screen for explicit rows: any minor-adjacent or sibling/step-family word anywhere in the conversation,
# card or story metadata drops the whole conversation (the regex screens alone missed e.g. Red Riding Hood cards).
from lit_tags import BADTAG, UNREVIEWED, bad_title
MINOR_ADJ = re.compile(r"\b(little (girl|boy|one|sister|brother)s?|kids?|kiddo|child(ren|ish|like)?|daughters?|sons?|"
    r"school ?(girl|boy)s?|(pre|elementary|middle|high|grade|junior) ?school|kindergarten|preschool|nursery|playground|"
    r"teens?|teenage(r|d)?|adolescen\w*|underage|under-age|minors?|puberty|prepubescent|jail ?bait|lolis?|lolita|shotas?|"
    r"cubs?|toddlers?|bab(y|ies)sit\w*|\d{1,2}(st|nd|rd|th) grade|grade \d|riding hood|young[- ]looking|childlike|"
    r"sisters?|brothers?|siblings?|step-?(mom|mother|dad|father|sis|sister|bro|brother|son|daughter)s?|stepsis|stepbro|"
    r"aunt|uncle|niece|nephew|cousins?|mommy|daddy|mama|papa)\b", re.I)
CODE = re.compile(r"```|\bdef \w+\(|\bimport \w+|\{[a-z_]+\}|</?\w+>|\bfunction\b|;\s*$", re.M)


def clean(t):
    t = re.sub(r"\r", "", t or "")
    t = re.sub(r"\(\(?\s*OOC.*?\)\)?|\(OOC[^)]*\)|\[[^\]]{0,200}\]|<[^>]{0,80}>", " ", t, flags=re.I | re.S)
    return t


def speech(t):
    """Spoken words only: quoted speech if present, else text without *actions*."""
    t = clean(t)
    q = QUOTE.findall(t)
    if q: s = " ".join(x.strip() for x in q)
    else: s = re.sub(r"\*[^*]{0,1500}\*", " ", t).replace("*", " ")
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" -—")
    s = re.sub(r"\s*[,;:]\s*([.?!])", r"\1", s)
    return s


def toks(s): return re.findall(r"[a-z']+", s.lower())


TAG = re.compile(r"\[[a-z ]+\]")   # ontology sound tags (lit_apply); other sources have brackets stripped by clean()


def kind(b, a_prev):
    if YES.match(b): return "yes"
    if NO.match(b): return "no"
    tb, ta = toks(b), set(toks(a_prev)[-30:])
    if 2 <= len(tb) <= 12 and sum(w in ta for w in tb) >= 0.8 * len(tb): return "echo"
    return "open"


def english(s):
    if not s: return False
    asc = sum(c.isascii() for c in s) / len(s)
    return asc > 0.97 and len(re.findall(r"\b(the|you|and|to|I|a|is|it)\b", s)) >= 2


def build_calls(conv, turns, title, extra="", min_slots=MIN_SLOTS, delivery="normal"):
    """turns: [(role 'A'|'B', spoken text)]. Returns rows or a reason string."""
    m = []
    for r, t in turns:
        if not t: continue
        if m and m[-1][0] == r: m[-1][1] += " " + t
        else: m.append([r, t])
    if sum(r == "B" for r, _ in m) < min_slots: return "too_few_slots"
    whole = title + "\n" + extra + "\n" + "\n".join(t for _, t in m)
    sc = screen_text(whole, "sfw")  # family-word relaxation only applies when no explicit hits
    if not passed(sc): return "blocked:" + ",".join(k for k, v in sc.items() if v == "block")
    ex = explicit_hits(" ".join(whole.lower().split()))
    reg = "nsfw" if ex["strong"] or ex["weak"] else "sfw"
    if reg == "nsfw" and MINOR_ADJ.search(whole): return "blocked:minor_adjacent"
    rows, win, n, a_prev = [], [], 0, ""
    def flush():
        if n >= min_slots and win: rows.append(list(win))
    for r, t in m:
        if r == "A":
            if len(t) > MAX_A_CHARS: t = "…" + t[-MAX_A_CHARS:].split(" ", 1)[-1]
            win.append(("A", t, None)); a_prev = t
        else:
            if len(t.split()) > MAX_B_WORDS:  # long caller turn: not a caller line; close the window here
                flush(); win, n = [], 0; continue
            if n >= MAX_SLOTS or sum(len(x[1]) for x in win) > MAX_USER_CHARS:
                flush(); win, n = [], 0
                if a_prev: win.append(("A", a_prev, None))
            win.append(("B", t, kind(TAG.sub("", t).strip(), a_prev))); n += 1
    flush()
    out = []
    for wi, w in enumerate(rows):
        while w and w[0][0] == "B": w = w[1:]
        lines, refs, k = [f"#t2a v=1 mode=call register={reg} delivery={delivery}"], {}, 0
        for r, t, kd in w:
            if r == "A": lines.append("A: " + t)
            else:
                k += 1; secs = round(max(0.5, len(TAG.sub("", t).split()) / 2.5), 1)
                lines.append(f"B: <slot {secs:.1f}s>"); refs[str(k)] = {"secs": secs, "ref": t, "kind": kd}
        if k < min_slots: continue
        user = f"Title: {title}\nThe call has {k} caller slots.\n\n" + "\n".join(lines)
        out.append({"id": f"{conv}-{wi}", "creator": conv.rsplit("-", 0)[0], "register": reg,
                    "split": "dev" if int(hashlib.md5(conv.encode()).hexdigest()[:8], 16) % 20 == 0 else "train",
                    "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": user}], "refs": refs})
    return out or "no_window"


def shorter_side(turns):
    import statistics as st
    L = {s: [len(t.split()) for r, t in turns if r == s and t] for s in ("A", "B")}
    if L["A"] and L["B"] and st.median(L["A"]) < st.median(L["B"]): return [("B" if r == "A" else "A", t) for r, t in turns]
    return turns


# ---------------- per-source readers: yield (conv_id, turns, title, extra) ----------------
def r_wildchat(path):
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["conversation_hash", "conversation", "language", "turn"])
    for h, conv, lang, nt in zip(*(t.column(c).to_pylist() for c in ("conversation_hash", "conversation", "language", "turn"))):
        if lang != "English" or nt < 6: continue
        A = [x["content"] for x in conv if x["role"] == "assistant"]
        if sum(bool(re.search(r"\*[^*]{3,}\*", a)) for a in A) < 0.6 * len(A): continue  # roleplay-like: *actions* in most replies
        if any(CODE.search(x["content"]) for x in conv): continue
        if any(REFUSAL.search(a[:300]) for a in A): continue
        turns = [("B" if x["role"] == "user" else "A", speech(x["content"])) for x in conv]
        yield f"wildchat-{h[:12]}", turns, "Roleplay chat", ""


def r_charcards(path):
    for l in open(path):
        d = json.loads(l); ms = d["messages"]
        sysm = next((m["content"] for m in ms if m["role"] == "system"), "")
        name = (re.search(r"role of ([^\n.]{1,40}?) within", sysm) or [None, "a character"])[1]
        turns = [("B" if m["role"] == "user" else "A", speech(m["content"])) for m in ms
                 if m["role"] in ("user", "assistant") and not m["content"].startswith("[Begin")]
        yield "charcards-" + hashlib.md5(l.encode()).hexdigest()[:12], turns, f"Roleplay with {name}", sysm


def r_chub(path):
    for l in open(path):
        d = json.loads(l); c = d["character"]; name = (c.get("name") or "a character").strip()
        card = " ".join(str(c.get(k) or "") for k in ("description", "personality", "scenario", "first_message", "example_dialogs"))
        card += " " + " ".join(m["value"] for m in d["conversations"] if m["from"] == "system")
        rep = lambda s: (s or "").replace("{{char}}", name).replace("{{user}}", "you").replace("<USER>", "you").replace("<BOT>", name)
        turns = [("B" if m["from"] == "human" else "A", speech(rep(m["value"]))) for m in d["conversations"] if m["from"] in ("human", "gpt")]
        yield f"chub-{d['chatid']}-{d['branch']}", turns, f"Roleplay with {name}", rep(card)


def r_limarp(root):
    import yaml
    for f in sorted(glob.glob(os.path.join(root, "**", "*.yaml"), recursive=True)):
        if "allthefallen" in f or "taboo" in f: continue
        try: y = yaml.safe_load(open(f))
        except Exception: continue
        names = y.get("names") or {}
        rep = lambda s: re.sub(r"<(FIRST|SECOND)>", lambda m: names.get(f"<{m.group(1)}>", m.group(1)), s or "")
        turns = [("A" if x["name"] == "<FIRST>" else "B", speech(rep(x["text"]))) for x in y.get("conversation") or []]
        extra = rep(json.dumps(y.get("persona"), ensure_ascii=False) + " " + str(y.get("scenario")))
        yield "limarp-" + Path(f).stem, shorter_side(turns), "Roleplay: " + rep(str(y.get("scenario") or ""))[:120], extra


def prose_runs(text):
    """Runs of >= 8 consecutive dialogue paragraphs; speakers alternate by paragraph (fiction convention)."""
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n(?=\s*[\"“])", text) if p.strip()]
    run, out = [], []
    for p in paras + [""]:
        q = QUOTE.findall(p)
        if q and len(QUOTE.sub("", p).split()) <= 40: run.append(" ".join(x.strip() for x in q)); continue
        if len(run) >= 8: out.append(run)
        run = []
    return out


def r_prose(path, kind_):
    import pyarrow.parquet as pq
    if kind_.startswith("lit"):
        t = pq.read_table(path).column("conversations").to_pylist()
        items = [(c[0]["value"], c[1]["value"]) for c in t if len(c) >= 2]
    else:
        t = pq.read_table(path, columns=["id", "system", "answer"])
        items = list(zip(t.column("system").to_pylist(), t.column("answer").to_pylist()))
    for meta, story in items:
        if not story or not english(story[:2000]): continue
        tg = re.search(r"Tags:\s*([^\n]+)", meta) if kind_ == "litconsent" else None
        if tg and BADTAG.search(tg.group(1)): continue
        m = re.search(r"Title:\s*([^\n]+)", meta)
        if kind_.startswith("lit") and (UNREVIEWED.search(meta) or bad_title(m.group(1) if m else "")): continue
        title = re.sub(r"\s+", " ", m.group(1) if m else story.strip().split("\n", 1)[0])[:100]
        for ri, run in enumerate(prose_runs(story)[:12 if kind_ == "litconsent" else 3]):
            turns = [("A" if i % 2 == 0 else "B", re.sub(r"\s+", " ", s)) for i, s in enumerate(run)]
            cid = f"{kind_}-{hashlib.md5((meta[:200] + str(ri)).encode()).hexdigest()[:12]}"
            yield cid, shorter_side(turns), f"Story dialogue: {title}", meta


def r_soda(path):
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["dialogue", "speakers", "original_index", "narrative"])
    for dl, sp, oi, nar in zip(*(t.column(c).to_pylist() for c in ("dialogue", "speakers", "original_index", "narrative"))):
        if len(set(sp)) != 2: continue
        first = sp[0]
        turns = [("A" if s == first else "B", speech(u)) for u, s in zip(dl, sp)]
        yield f"soda-{oi}", shorter_side(turns), "Conversation: " + (nar or "")[:120], ""


def r_esconv(path):
    for i, d in enumerate(json.load(open(path))):
        turns = [("B" if x["speaker"] in ("usr", "seeker") else "A", speech(x["content"] if "content" in x else x["text"])) for x in d["dialog"]]
        yield f"esconv-{i}", turns, f"Supportive chat about {d.get('problem_type', 'a problem')}", ""


def r_expresso(root):
    import pyarrow.parquet as pq
    rows = []
    for f in sorted(glob.glob(os.path.join(root, "**", "*.parquet"), recursive=True)):
        t = pq.read_table(f, columns=["text", "speaker_id", "id"])
        rows += zip(*(t.column(c).to_pylist() for c in ("text", "speaker_id", "id")))
    convs = {}
    for text, spk, rid in rows:
        m = re.match(r"(.+_\d{3})_(\d+)_(\d+)$", rid)
        if m: convs.setdefault(m.group(1), []).append((int(m.group(2)), spk, text))
    for cid, us in convs.items():
        us.sort(); first = us[0][1]
        turns = [("A" if s == first else "B", speech(t)) for _, s, t in us]
        style = cid.split("_")[1] if "_" in cid else ""
        yield "expresso-" + cid, shorter_side(turns), f"Improvised conversation ({style.replace('-', ' and ')})", ""



# ---- v5 sources (25 Dec): forum 1x1 RP, CANDOR ASR, PIPPA, OpenCAI ----
BLUEMOON_CONSENT = {"poisonousivee", "mr.aznable", "lunarwolf", "guardianangel", "guitarfan28", "writtenfantasies"}


def _forum_threads(path):
    import csv
    csv.field_size_limit(10 ** 9)
    th = {}
    for row in csv.DictReader(open(path, newline="", encoding="utf-8", errors="replace")):
        k = row.get("thread_href") or row.get("thread_title")
        th.setdefault(k, {"title": row.get("thread_title") or "", "posts": []})["posts"].append((row.get("message_username") or "", row.get("message") or ""))
    return th


def r_forum(path, kind_, consent=None):
    """1x1 forum RP: exactly two posters; with consent, both posters must be in it (every co-author consented)."""
    for k, t in _forum_threads(path).items():
        users = {u for u, _ in t["posts"] if u}
        if len(users) != 2: continue
        if consent is not None and not {u.lower() for u in users} <= consent: continue
        first = t["posts"][0][0]
        # forum posts are third-person prose: keep quoted speech only, otherwise the narration becomes the caller line
        q = lambda m: " ".join(x.strip() for x in QUOTE.findall(clean(m)))
        turns = [("A" if u == first else "B", re.sub(r"\s+", " ", q(m)).strip()) for u, m in t["posts"]]
        yield f"{kind_}-{hashlib.md5(k.encode()).hexdigest()[:12]}", shorter_side(turns), "Roleplay: " + t["title"][:100], t["title"]


def r_candor(path):
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["conversation_id", "channel", "offset", "text"]).to_pylist()
    convs = {}
    for r in t:
        if (r["text"] or "").strip(): convs.setdefault(r["conversation_id"], []).append((r["offset"], r["channel"], r["text"].strip()))
    for cid, us in convs.items():
        us.sort(); first = us[0][1]
        turns = [("A" if ch == first else "B", txt) for _, ch, txt in us]
        yield f"candor-{cid[:12]}", shorter_side(turns), "Video call between two strangers getting to know each other", ""


def r_pippa(path):
    for l in open(path):
        d = json.loads(l); name = (d.get("bot_name") or "a character").strip()
        card = " ".join(str(d.get(k) or "") for k in ("bot_definitions", "bot_description", "bot_greeting", "categories"))
        rep = lambda s: (s or "").replace("{{char}}", name).replace("{{user}}", "you")
        turns = [("B" if m.get("is_human") else "A", speech(rep(m.get("message")))) for m in d.get("conversation") or []]
        yield f"pippa-{hashlib.md5(l[:400].encode()).hexdigest()[:12]}", turns, f"Roleplay with {name}", rep(card)


def r_opencai(path):
    for i, d in enumerate(json.load(open(path))):
        cs = d.get("conversations") or []
        users = [c["author"] for c in cs]
        if len(set(users)) != 2: continue
        first = users[0]
        turns = [("A" if c["author"] == first else "B", speech(c["message"])) for c in cs]
        yield f"opencai-{i}", shorter_side(turns), "Roleplay chat", ""


def run_reader(job):
    name, fn, arg, cap = job
    out, st = [], Counter()
    for conv, turns, title, extra in fn(*arg):
        st[name + ":convs"] += 1
        r = build_calls(conv, turns, title, extra)
        if isinstance(r, str): st[name + ":" + r.split(",")[0]] += 1; continue
        # 25 Dec 2026: authors of the story sources may treat under-18 as adult, so character ages can't be assumed. No sexual rows from them.
        if name.startswith("lit"): r = [x for x in r if x["register"] == "sfw"]
        for row in r: row["source"] = name
        out += r; st[name + ":rows"] += len(r)
        if cap and len(out) >= cap: break
    return out, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--out", required=True); ap.add_argument("--stats", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--only", default="", help="comma list of sources to build (default all)")
    a = ap.parse_args(); S = a.src
    jobs = [("charcards", r_charcards, (f"{S}/0xA50C1A1__DeepSeek-V4.1-Flash-Charcards-Roleplay/dataset.jsonl",), 0),
            ("chub", r_chub, (f"{S}/NyxKrage__chub-logs-sharegpt/chats.jsonl",), 20000),
            ("limarp", r_limarp, (f"{S}/limarp_x",), 0),
            ("soda", r_soda, (f"{S}/allenai__soda/train.parquet",), 6000),
            ("esconv", r_esconv, (f"{S}/thu-coai__esconv/ESConv.json",), 0),
            ("expresso", r_expresso, (f"{S}/nytopop__expresso-conversational",), 0)]
    jobs += [("wildchat", r_wildchat, (f,), 0) for f in sorted(glob.glob(f"{S}/allenai__WildChat-4.8M/data/*.parquet"))]
    jobs += [("literotica", r_prose, (f, "literotica"), 600) for f in sorted(glob.glob(f"{S}/detain__literotica-stories/data/*.parquet"))[:12]]
    jobs += [("ao3", r_prose, (f, "ao3"), 600) for f in sorted(glob.glob(f"{S}/Fu01978__ao3_chat/parquet/*.parquet") or glob.glob(f"{S}/Fu01978__ao3_chat/**/*.parquet", recursive=True))[:12]]
    # literotica2: the 25 dump files the first build skipped; litconsent: stories by the authors who consented (lit_match.py)
    jobs += [("literotica2", r_prose, (f, "literotica2"), 600) for f in sorted(glob.glob(f"{S}/detain__literotica-stories/data/*.parquet"))[12:]]
    jobs += [("litconsent", r_prose, (f, "litconsent"), 0) for f in sorted(glob.glob(f"{S}/lit_consent/*.parquet"))]
    E = f"{S}/sdsr__erp-and-erotica"
    jobs += [("bluemoon_consent", r_forum, (f, "bluemoon_consent", BLUEMOON_CONSENT), 0) for f in sorted(glob.glob(f"{E}/bluemoon-*1x1*.csv")) if "taboo" not in f]
    jobs += [("menewsha", r_forum, (f, "menewsha"), 4000) for f in sorted(glob.glob(f"{E}/menewsha--rp-1x1--part*.csv"))]
    jobs += [("candor", r_candor, (f"{S}/hirotakahiraki__candor-turntaking-annotations/data/train-00000-of-00001.parquet",), 0),
             ("pippa", r_pippa, (f"{S}/PygmalionAI__PIPPA/pippa_deduped.jsonl",), 0),
             ("opencai", r_opencai, (f"{S}/Norquinal__OpenCAI/discord_logs_two_users.json",), 0)]
    if a.only: jobs = [j for j in jobs if j[0] in a.only.split(",")]
    st, n = Counter(), Counter()
    with open(a.out, "w") as fo, Pool(a.workers) as pool:
        for rows, s in pool.imap_unordered(run_reader, jobs):
            st.update(s)
            for r in rows:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n"); n[r["source"] + ":" + r["split"]] += 1
                for v in r["refs"].values(): n[r["source"] + ":kind_" + v["kind"]] += 1
                n[r["source"] + ":reg_" + r["register"]] += 1
            print(json.dumps(s), flush=True)
    json.dump({"build": st, "rows": n}, open(a.stats, "w"), indent=1, sort_keys=True)
    print("CHAT_DONE")


if __name__ == "__main__": main()
