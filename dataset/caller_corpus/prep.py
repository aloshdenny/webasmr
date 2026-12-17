#!/usr/bin/env python3
"""Caller-line corpus, phase 1 (docs/DATASET_PLAN.md D3): public adult roleplay / erotica text -> screened ~8k-token
training windows -> gated HF repo, one file at a time (download, clean, screen, upload, verify, delete), so the research
PC's small free disk is enough.

Sources: lemonilia/Roleplay-Forums_2023-04 (all forum files except the loli/shota forum dumps), the story sites only
in sdsr/erp-and-erotica, anthracite-org/c2_logs_32k, Gryphe/Sonnet3.5-Charcard-Roleplay, Squish42/bluemoon (cleaned).
Phase 2 (2026-12-18): PygmalionAI/PIPPA (deduped), Eikovo/NSFW_roleplay_annotated (the two NSFW files of the cleaned
chub logs), lemonilia/LimaRP (curated human 1-on-1 ERP), detain/literotica-stories (Literotica: all characters 18+ by
site rule; story kind). Rejected: Maxx0/Texting_sex and Maxx0/small-sexting-test-data (child-character fan fiction in
the first rows, file named lol_converted), ASSTR-derived sets, menewsha (teen-heavy community, school sections).
NEVER downloaded: files from loli/shota forums (EXCLUDE + the name guard below). Sexual content involving minors is not
part of this corpus in any form.

Screen (dataset/t2a_text/screens.py, the project's minor-coded screens) on every window:
  - a thread / story / chat with explicit sexual vocabulary anywhere is dropped WHOLE if any window hits the screen;
  - a fully SFW thread loses only its hit windows.
Non-English windows are dropped (the screens are English-only).

  python prep.py --work D:/t2a/caller_corpus --repo aoxo/t2a-caller-corpus --relay http://127.0.0.1:18080 --procs 6
"""
from __future__ import annotations
import argparse, csv, hashlib, html, io, json, os, re, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                        # screens.py, common.py, content_filter.py, screen_transcripts.py
os.environ.setdefault("T2A_PROJECT", str(HERE))

FORUMS = "lemonilia/Roleplay-Forums_2023-04"
EROTICA = "sdsr/erp-and-erotica"
EXCLUDE = {"lo_allthefallen-roleplay.parquet", "lo_allthefallen-stories.parquet", "lolicit-1on1.parquet", "lolicit-rp.parquet"}
BAD_NAME = re.compile(r"loli|lolicit|allthefallen|shota|^ls--|^lo_|lol_converted|asstr|menewsha", re.I)
BAD_REPO = re.compile(r"^Maxx0/|asstr", re.I)       # whole source repos never fetched
STORY_ONLY = ["impregnorium--stories-archive.csv", "lushstories.csv", "mcstories--all.csv",
              "sexstories-dotcom-part1.csv", "sexstories-dotcom-part2.csv", "fantasyEroticaRP.csv"]
CHATS = [("anthracite-org/c2_logs_32k_llama3_qwen2_v1.3", "c2_deduped_32k_llama3_qwen2_tok_deanon_dsclean_1.3.jsonl"),
         ("Gryphe/Sonnet3.5-Charcard-Roleplay", "sonnet35-charcard-roleplay-sharegpt.jsonl"),
         ("Squish42/bluemoon-fandom-1-1-rp-cleaned", "data/full/bluemoon.train.json"),
         ("PygmalionAI/PIPPA", "pippa_deduped.jsonl"),
         ("Eikovo/NSFW_roleplay_annotated", "nsfw_soft.jsonl"), ("Eikovo/NSFW_roleplay_annotated", "nsfw_hard_kink.jsonl")]
LITEROTICA = "detain/literotica-stories"
WIN_CHARS = 32000                                    # ~8k tokens per window (chars / 4)


def jobs():
    from huggingface_hub import HfApi
    api = HfApi(endpoint="https://huggingface.co", token=False)
    out = []
    for f in sorted(api.list_repo_files(FORUMS, repo_type="dataset")):
        if f.endswith(".parquet") and f not in EXCLUDE and not BAD_NAME.search(f):
            out.append((FORUMS, f, "forum"))
    for f in STORY_ONLY:
        out.append((EROTICA, f, "forum" if f == "fantasyEroticaRP.csv" else "story"))
    out += [(r, f, "chat") for r, f in CHATS]
    out.append(("lemonilia/LimaRP", "LimaRP-20231109.7z", "limarp"))
    out += [(LITEROTICA, f, "litero") for f in sorted(api.list_repo_files(LITEROTICA, repo_type="dataset")) if f.endswith(".parquet")]
    for r, f, _ in out:
        assert not BAD_NAME.search(Path(f).name) and not BAD_REPO.search(r), (r, f)   # hard stop: never fetch an excluded source
    return out


TAG = re.compile(r"<[^>]+>")
QUOTE = re.compile(r"<blockquote\b.*?</blockquote>", re.S | re.I)


def clean(s: str) -> str:
    if not s: return ""
    s = QUOTE.sub(" ", s)
    s = re.sub(r"<br\s*/?>|</p>|</div>", "\n", s, flags=re.I)
    s = html.unescape(TAG.sub(" ", s))
    s = re.sub(r"[ \t\u00a0]+", " ", s)
    return re.sub(r"\n\s*\n+", "\n\n", s).strip()


def windows(turns):
    """Split [(speaker, text)] into windows of ~WIN_CHARS without splitting a turn (a giant turn becomes its own window)."""
    cur, n = [], 0
    for sp, t in turns:
        if cur and n + len(t) > WIN_CHARS:
            yield cur; cur, n = [], 0
        cur.append((sp, t)); n += len(t)
    if cur: yield cur


def screen_unit(units, title=""):
    """units: list of windows for one thread/story/chat. Returns (kept windows, reason) under the rule in the docstring."""
    import screens
    texts = [title + "\n" + "\n".join(t for _, t in w) for w in units]
    explicit = any(screens.explicit_hits(x)["strong"] > 0 for x in texts)
    reg = "nsfw" if explicit else "sfw"
    hits = [not screens.passed(screens.screen_text(x, reg)) for x in texts]
    if explicit and any(hits): return [], "blocked_unit"
    keep = [(w, x) for w, x, h in zip(units, texts, hits) if not h and screens.english_ok(x)]
    return keep, ("blocked_windows" if any(hits) else "ok"), reg


def emit(fo, st, src, file, uid, title, url, units):
    if not units: return
    res = screen_unit(units, title)
    if res[1] == "blocked_unit":
        st["units_blocked"] += 1; st["windows_blocked"] += len(units); return
    keep, why, reg = res
    st["windows_blocked"] += sum(1 for _ in units) - len(keep)
    st["units_kept"] += bool(keep)
    for k, (w, x) in enumerate(keep):
        speakers = list(dict.fromkeys(sp for sp, _ in w))
        rec = {"id": hashlib.sha1(f"{src}|{file}|{uid}|{k}".encode()).hexdigest()[:16], "src": src, "file": file, "unit": uid,
               "title": title, "url": url, "register": reg, "n_speakers": len(speakers), "speakers": speakers,
               "turns": [{"s": speakers.index(sp), "t": t} for sp, t in w], "chars": sum(len(t) for _, t in w)}
        fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
        st["windows_kept"] += 1; st["chars_kept"] += rec["chars"]


def rows(path: Path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for b in pf.iter_batches(batch_size=20000):
            yield from b.to_pylist()
    elif path.suffix == ".csv":
        csv.field_size_limit(1 << 30)
        with open(path, encoding="utf-8", newline="") as f:
            yield from csv.DictReader(f)


def do_forum(path, fo, st, src, file):
    cur, key, title = [], None, ""
    for r in rows(path):
        st["rows"] += 1
        k = r.get("thread_href") or r.get("thread_title")
        if k != key:
            emit(fo, st, src, file, key, title, key, list(windows(cur))); cur, key, title = [], k, r.get("thread_title") or ""
        t = clean(r.get("message") or "")
        if t: cur.append((r.get("message_username") or "?", t))
    emit(fo, st, src, file, key, title, key, list(windows(cur)))


def do_story(path, fo, st, src, file):
    for i, r in enumerate(rows(path)):
        st["rows"] += 1
        title = r.get("story_title") or ""
        body = "\n\n".join(clean(r.get(c) or "") for c in ("story_summary", "story_introduction", "story_preamble", "story") if r.get(c))
        paras = [("narrator", p) for p in body.split("\n\n") if p.strip()]
        emit(fo, st, src, file, r.get("story_href") or f"{i}", title, r.get("story_href") or "", list(windows(paras)))


def do_chat(path, fo, st, src, file):
    text = path.read_text(encoding="utf-8")
    if text.lstrip().startswith("["): items = json.loads(text)
    else:                                            # split on "\n" only: splitlines() also breaks on U+2028 inside strings
        items = []
        for l in text.split("\n"):
            if not l.strip(): continue
            try: items.append(json.loads(l))
            except json.JSONDecodeError: st["bad_lines"] = st.get("bad_lines", 0) + 1
    for i, it in enumerate(items):
        st["rows"] += 1
        conv = it.get("conversations") or it.get("messages") or it.get("conversation") or []
        turns = []
        for m in conv:
            if "is_human" in m:                          # PIPPA: {message, is_human}; the bot is named per chat
                sp = "user" if m["is_human"] else (it.get("bot_name") or "bot")
            else:
                sp = m.get("from") or m.get("role") or "?"
            if sp in ("system", "System"): continue        # character cards / instructions are not turns
            t = clean(m.get("value") or m.get("content") or m.get("message") or "")
            if t: turns.append((sp, t))
        emit(fo, st, src, file, str(it.get("id", i)), "", "", list(windows(turns)))


def do_limarp(path, fo, st, src, file):
    """LimaRP archive: one YAML per conversation with names {user, char} and conversation [{name, text}]."""
    import py7zr, yaml
    out_dir = path.parent / "x"; out_dir.mkdir(exist_ok=True)
    with py7zr.SevenZipFile(path, "r", password="LimaRP") as z: z.extractall(out_dir)   # password published on the dataset card
    for i, y in enumerate(sorted(out_dir.rglob("*.yaml"))):
        st["rows"] += 1
        try: d = yaml.safe_load(y.read_text(encoding="utf-8"))
        except Exception: st["bad_lines"] = st.get("bad_lines", 0) + 1; continue
        names = d.get("names") or {}
        turns = []
        for m in d.get("conversation") or []:
            sp = m.get("name") or "?"
            t = clean((m.get("text") or "").replace("<USER>", names.get("<USER>", "you")).replace("<CHAR>", names.get("<CHAR>", "me")))
            if t: turns.append((sp, t))
        emit(fo, st, src, file, y.relative_to(out_dir).as_posix(), "", "", list(windows(turns)))
    import shutil; shutil.rmtree(out_dir, ignore_errors=True)


def do_litero(path, fo, st, src, file):
    """Literotica (ShareGPT-style rows): human = 'Title: ...\nDescription: ...\nTags: ...', gpt = the story."""
    for i, r in enumerate(rows(path)):
        st["rows"] += 1
        conv = r.get("conversations") or []
        if isinstance(conv, str):
            import ast
            try: conv = ast.literal_eval(conv)
            except Exception: continue
        head = next((m.get("value") or "" for m in conv if m.get("from") == "human"), "")
        body = "\n\n".join(m.get("value") or "" for m in conv if m.get("from") == "gpt")
        title = head.split("\n")[0].removeprefix("Title:").strip()
        paras = [("narrator", clean(p)) for p in body.split("\n\n") if p.strip()]
        emit(fo, st, src, file, f"{Path(file).stem}:{i}", head[:500], "", list(windows(paras)))


def process(job, work: str, repo: str, relay: str):
    repo_src, file, kind = job
    from huggingface_hub import hf_hub_download, HfApi
    import zstandard
    w = Path(work); tmp = w / "tmp" / hashlib.md5(file.encode()).hexdigest()[:8]; tmp.mkdir(parents=True, exist_ok=True)
    name = Path(file).stem; src = repo_src.split("/")[1]
    out_rel = f"data/{src}/{name}.jsonl.zst"; out = w / "out" / out_rel; out.parent.mkdir(parents=True, exist_ok=True)
    st = {"repo": repo_src, "file": file, "kind": kind, "rows": 0, "units_kept": 0, "units_blocked": 0, "windows_kept": 0,
          "windows_blocked": 0, "chars_kept": 0, "t0": time.time()}
    p = Path(hf_hub_download(repo_src, file, repo_type="dataset", local_dir=str(tmp), endpoint="https://huggingface.co", token=False))
    with open(out, "wb") as raw:
        with zstandard.ZstdCompressor(level=10).stream_writer(raw) as z:
            fo = io.TextIOWrapper(z, encoding="utf-8")
            {"forum": do_forum, "story": do_story, "chat": do_chat, "limarp": do_limarp, "litero": do_litero}[kind](p, fo, st, src, file)
            fo.flush()
    p.unlink(missing_ok=True)
    api = HfApi(endpoint=relay, token="relay-adds-auth")
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    api.upload_file(path_or_fileobj=str(out), path_in_repo=out_rel, repo_id=repo, repo_type="dataset",
                    commit_message=f"caller corpus: {src}/{name}")
    info = api.get_paths_info(repo, [out_rel], repo_type="dataset")
    if not info or not info[0].lfs or info[0].lfs.sha256 != sha: raise RuntimeError(f"verify failed {out_rel}")
    out.unlink()
    st.update(out=out_rel, sha256=sha, secs=round(time.time() - st.pop("t0")), tokens_kept_est=st["chars_kept"] // 4)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--repo", required=True)
    ap.add_argument("--relay", required=True); ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--only", nargs="*", help="restrict to these file names (test)")
    a = ap.parse_args(); w = Path(a.work); w.mkdir(parents=True, exist_ok=True)
    stats = w / "stats.jsonl"
    done = {json.loads(l)["file"] for l in open(stats, encoding="utf-8")} if stats.exists() else set()
    todo = [j for j in jobs() if j[1] not in done and (not a.only or Path(j[1]).name in a.only)]
    print(f"{len(done)} done, {len(todo)} to do", flush=True)
    with ProcessPoolExecutor(a.procs) as ex:
        futs = {ex.submit(process, j, a.work, a.repo, a.relay): j for j in todo}
        for f in as_completed(futs):
            j = futs[f]
            try:
                st = f.result()
                with open(stats, "a", encoding="utf-8") as fo: fo.write(json.dumps(st) + "\n")
                print(f"DONE {j[1]}: kept {st['windows_kept']} windows (~{st['tokens_kept_est']/1e6:.1f}M tok), "
                      f"blocked {st['units_blocked']} units / {st['windows_blocked']} windows, {st['secs']}s", flush=True)
            except Exception:
                print(f"FAIL {j[1]}\n{traceback.format_exc()[-1500:]}", flush=True)
    print("PREP_DONE", flush=True)


if __name__ == "__main__": main()
