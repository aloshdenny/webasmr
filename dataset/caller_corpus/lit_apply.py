"""Agent labels + scenes -> caller calls (source litcall). Validates every label, re-runs all screens in build_calls.
  python lit_apply.py out.jsonl scenes_dir [scenes_dir ...]   (labels in <dir>/labels_NN.jsonl)"""
import glob, json, os, re, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_chat import build_calls, shorter_side
from lit_scenes import spoken
from lit_tags import AGE_EXCLUDED, _F, bad_title, title_base
O = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../ontology/ontology_v2.json")))
LEAF = {n["id"] for n in O["nodes"] if not n.get("group")} - {"other", "silence", "whispering", "soft_speech", "normal_speech"}
refs = set(); DROP_IDS = {"litcall-on-the-same-page-ch-06-464", "litcall-g-s-p-s-s-global-sex-positioning-47"}   # agent review: parent as companion; device beeps
# a possible-minor flag on any scene excludes the whole story, in every build
for d in sys.argv[2:]:
    T = {s["id"]: s["title"] for s in map(json.loads, open(f"{d}/scenes.jsonl"))}
    for f in glob.glob(f"{d}/labels_*.jsonl"):
        for l in open(f):
            try: r = json.loads(l)
            except ValueError: continue
            if r.get("why") == "minor" and r.get("id") in T: AGE_EXCLUDED.add(title_base(T[r["id"]]))
open(_F, "w").write("\n".join(sorted(AGE_EXCLUDED)) + "\n")
st, tg, dl, why, out = Counter(), Counter(), Counter(), Counter(), []
for d in sys.argv[2:]:
    S = {s["id"]: s for s in map(json.loads, open(f"{d}/scenes.jsonl"))}; seen = set()
    for f in sorted(glob.glob(f"{d}/labels_*.jsonl")):
        for l in open(f):
            if not l.strip(): continue
            try: r = json.loads(l)
            except ValueError: st["bad_json"] += 1; continue
            s = S.get(r.get("id"))
            if not s or r["id"] in seen: st["unknown_or_dup_id"] += 1; continue
            seen.add(r["id"])
            if bad_title(s["title"]): st["bad_title"] += 1; continue
            if r["id"] in DROP_IDS: continue
            if not r.get("keep"): st["dropped"] += 1; why[r.get("why", "?")] += 1; continue
            who = r.get("who", "")
            if len(who) != len(s["lines"]) or set(who) - set("ABX"): st["bad_who"] += 1; continue
            de = r.get("delivery") if r.get("delivery") in ("whisper", "soft", "normal") else "normal"
            segs, cur = [], []
            for i, (w, p) in enumerate(zip(who, s["lines"]), 1):
                if w == "X": segs.append(cur); cur = []; continue
                t = re.sub(r"[\[\]\ufffd]|â€.?|Ã.", "", spoken(p)); pre, post = [], []
                for x in (r.get("tags") or {}).get(str(i), [])[:2]:
                    end = x.startswith("end:"); x = x[4:] if end else x
                    if x not in LEAF: st["bad_tag:" + x] += 1; continue
                    (post if end else pre).append(f"[{x.replace('_', ' ')}]"); tg[x] += 1
                cur.append((w, " ".join(pre + [t] + post)))
            segs.append(cur); got = 0
            for k, g in enumerate(segs):
                if len(g) < 4: continue
                c = build_calls(f"{s['id']}-{k}", g, f"Story dialogue: {s['title']}", delivery=de)
                if c == "no_window":   # caller turns too long for a window: evenly matched talk often works with the roles swapped
                    c = build_calls(f"{s['id']}-{k}", [("B" if w == "A" else "A", x) for w, x in g], f"Story dialogue: {s['title']}", delivery="normal")
                    if not isinstance(c, str): st["swapped"] += 1
                if isinstance(c, str): st["build:" + c.split(",")[0]] += 1; continue
                c = [x for x in c if not (dup := tuple(sorted(v["ref"] for v in x["refs"].values()))) in refs and not refs.add(dup)]
                c = [x for x in c if x["register"] == "sfw"]   # story character ages can't be assumed (see build_chat)
                for x in c: x["source"] = "litcall"
                out += c; got += len(c)
            dl[de] += 1; st["scenes_used" if got else "scenes_no_call"] += 1
    st["unlabelled"] += len(S) - len(seen)
with open(sys.argv[1], "w") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("calls", len(out), dict(st)); print("why", dict(why)); print("delivery", dict(dl), "tags", tg.most_common(30))
print("register", Counter(r["register"] for r in out), "kinds", Counter(v["kind"] for r in out for v in r["refs"].values()))
