"""Saved consented stories -> dialogue scenes WITH narration, for agents to label (who speaks, delivery, ontology sounds).
Agents never rewrite text: lit_apply.py assembles the calls from their labels. Deterministic screens run before anything is sent.
  python lit_scenes.py lit_saved.jsonl.gz outdir --batches 8 --max 800 [--skip-slugs done.txt]"""
import argparse, gzip, hashlib, json, os, random, re, sys
from collections import Counter
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_chat import QUOTE, YES, NO, MINOR_ADJ, english
from screens import screen_text, passed, explicit_hits
from lit_tags import BADTAG, bad_title, LOWYIELD
def paras(t): return [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n|\n(?=\s*[\"“])", t) if p.strip()]
def spoken(p): return " ".join(x.strip() for x in QUOTE.findall(p))
def scenes(r):
    st = Counter()
    if bad_title(r["title"]) or BADTAG.search(", ".join(r["tags"])) or not english(r["story"][:2000]): return [], Counter(skip_story=1)
    P = paras(r["story"]); runs, cur = [], []
    for i, p in enumerate(P + [""]):
        if QUOTE.search(p) and len(QUOTE.sub("", p).split()) <= 40 and len(p.split()) <= 120: cur.append(i); continue
        if len(cur) >= 8: runs += [cur[k:k + 36] for k in range(0, len(cur), 36) if len(cur[k:k + 36]) >= 8]
        cur = []
    out = []
    for run in runs:
        ctx = [" ".join(P[i].split()[-60:]) for i in range(max(0, run[0] - 2), run[0])]
        L = [P[i] for i in run]; whole = "\n".join([r["title"], r["blurb"], ", ".join(r["tags"])] + ctx + L)
        if not passed(screen_text(whole, "sfw")): st["blocked_screen"] += 1; continue
        ex = explicit_hits(" ".join(whole.lower().split())); reg = "nsfw" if ex["strong"] or ex["weak"] else "sfw"
        if reg == "nsfw": st["blocked_nsfw_source"] += 1; continue   # story character ages can't be assumed (see build_chat)
        if MINOR_ADJ.search(whole): st["blocked_minor_adj"] += 1; continue   # stricter than the builder: sfw too
        q = [spoken(x) for x in L]; n = len(q)
        short = sum(bool(YES.match(x) or NO.match(x)) for x in q) / n; med = sorted(len(x.split()) for x in q)[n // 2]
        out.append({"id": f"litcall-{r['slug']}-{run[0]}", "author": r["author"], "slug": r["slug"], "title": r["title"], "reg": reg, "ctx": ctx, "lines": L,
                    "score": short * 2 + (0.3 if med <= 9 else 0) - (0.3 if med > 20 else 0) + (0.35 if reg == "nsfw" else 0)})
        st["ok"] += 1
    out.sort(key=lambda s: -s["score"])
    return out[:8], st
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--max", type=int, default=800); ap.add_argument("--skip-slugs", default=""); ap.add_argument("--per-author", type=int, default=130); a = ap.parse_args()
    skip = set(open(a.skip_slugs).read().split()) if a.skip_slugs else set()
    rows = [r for r in map(json.loads, gzip.open(a.inp, "rt")) if r["slug"] not in skip]
    with Pool(5) as p: res = p.map(scenes, rows, chunksize=8)
    S = sorted((s for x, _ in res for s in x), key=lambda s: -s["score"]); st = sum((c for _, c in res), Counter()); keep, na = [], Counter()
    for s in S:
        if LOWYIELD.search(s["title"]):
            if na["_low"] >= 20: continue
            na["_low"] += 1
        if len(keep) < a.max and na[s["author"]] < a.per_author: keep.append(s); na[s["author"]] += 1
    os.makedirs(a.out, exist_ok=True); random.Random(5).shuffle(keep)
    with open(f"{a.out}/scenes.jsonl", "w") as f:
        for s in keep: f.write(json.dumps(s, ensure_ascii=False) + "\n")
    open(f"{a.out}/slugs.txt", "w").write("\n".join(r["slug"] for r in rows))
    for b in range(a.batches):
        with open(f"{a.out}/batch_{b:02d}.txt", "w") as f:
            for s in keep[b::a.batches]:
                f.write(f"=== {s['id']}  ({s['reg']})  {s['title']}\n" + "".join(f"~ {c}\n" for c in s["ctx"]) + "".join(f"{i}| {l}\n" for i, l in enumerate(s["lines"], 1)) + "\n")
    print(dict(st), "stories", len(rows), "candidates", len(S), "kept", len(keep), Counter(s["reg"] for s in keep), Counter(s["author"] for s in keep).most_common(20))
