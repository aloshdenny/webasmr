#!/usr/bin/env python3
"""Labelling page v2: detector events from CONSENTED creators only (t2a-expressive / t2a-accents), so the answers can
be training labels. Each clip: any mix of 'Yes, <cls>' and what else is in it (moan, growl, roar ...), or 'just speech / nothing'.
Writes the page plus clips.jsonl (id -> repo, path, start, end, detector class, confidence) and the mp3s, so every
answer maps back to a span in a recording.

  python nvdet_label_page.py --rows vm_pool/vocal_map.0of1.jsonl --out labels/listen_v2
  python nvdet_label_page.py --round 3 --rows vm_pool3/vocal_map.0of1.jsonl --out labels/listen_v3 \
      --carry labels/listen_v2/carry_to_round3.jsonl --exclude labels/listen_v2/clips.jsonl
Round 3+ uses PLAN3 (moan first: r3's moan head still fires on half the non-moan clips) and stores answers under a new
key, so earlier rounds' answers never leak into the code. Results can be copied or downloaded as a .txt.
"""
from __future__ import annotations
import argparse, base64, html, json, random, subprocess, tempfile, time
from collections import defaultdict
from pathlib import Path

PLAN = {"crying": 15, "laugh": 10, "giggle": 10, "chuckle": 10, "scream": 10, "shout": 10, "sigh": 10, "gasp": 10,
        "sneeze": 10, "cough": 10, "burp": 10, "throat": 10, "sniff": 10}
PLAN3 = {"moan": 24, "burp": 10, "cough": 10, "sneeze": 10, "sniff": 10, "crying": 8, "gasp": 8, "throat": 8, "sigh": 8,
         "scream": 8, "laugh": 6, "giggle": 6, "chuckle": 6, "shout": 6}
ALT = [("moan", "moan"), ("groan", "groan / grunt"), ("growl", "growl"), ("roar", "roar / yell"), ("scream", "scream"),
       ("laugh", "laugh"), ("giggle", "giggle"), ("chuckle", "chuckle"), ("sigh", "sigh"), ("gasp", "gasp"),
       ("breath", "breath"), ("whimper", "whimper / cry"), ("cough", "cough / throat"), ("mouth", "mouth sound / kiss / lips"),
       ("speech", "just speech / whisper"), ("none", "nothing / noise"), ("other", "other")]
CONSENTED = ("aoxo/t2a-expressive", "aoxo/t2a-accents")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rows"); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--thr", type=float, default=0.5); ap.add_argument("--max-thr", type=float, default=1.01); ap.add_argument("--plan", help='JSON {"class": n}: overrides the built-in plan'); ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--round", default="2"); ap.add_argument("--carry", help="clips.jsonl rows from an earlier round to ask again")
    ap.add_argument("--exclude", nargs="*", default=[], help="earlier clips.jsonl: skip events already asked about")
    ap.add_argument("--eval-repos", nargs="*", default=[], help="EVAL-ONLY rounds: extra repos whose clips may be asked about (answers never become training labels)")
    ap.add_argument("--reask", help="clips.jsonl of clips whose answers were lost: page with exactly these, ids kept")
    ap.add_argument("--seed-key", help="localStorage key of the earlier round: its answers for these ids are pre-filled")
    a = ap.parse_args(); random.seed(a.seed); RN = str(a.round); P = f"v{RN.split('.')[0]}_"
    plan = PLAN if float(RN) <= 2 else PLAN3
    if a.plan: plan = json.loads(a.plan)
    if a.reask: plan = {}
    asked = {(x["path"], round(x["event_start"], 1)) for f in a.exclude for x in map(json.loads, open(f))}; (a.out / "clips").mkdir(parents=True, exist_ok=True)
    ev = defaultdict(list)
    for l in (open(a.rows) if a.rows else []):
        try: d = json.loads(l)
        except json.JSONDecodeError: continue          # a row cut short by a power loss
        if d.get("error") or d["repo"] not in CONSENTED + tuple(a.eval_repos): continue
        for e in d.get("events", []):
            if (d["path"], round(e["start"], 1)) in asked: continue
            if a.thr <= e["peak"] < a.max_thr and e["cls"] in plan: ev[e["cls"]].append({**e, "repo": d["repo"], "path": d["path"]})
    picks = []
    for c, n in plan.items():
        xs = ev.get(c, []); seen = set(); chosen = []
        def take(pool, k):
            for e in pool:
                who = e["path"].split("/")[0]
                if len(chosen) >= k: break
                if who in seen: continue
                seen.add(who); chosen.append(e)
        take(sorted(xs, key=lambda e: -e["peak"]), n // 2)
        rest = xs[:]; random.shuffle(rest); take(rest, n)
        picks += [(c, e, j < n // 2) for j, e in enumerate(chosen)]
        print(c, len(xs), "events ->", len(chosen), flush=True)
    from huggingface_hub import hf_hub_download
    tmp = Path(tempfile.mkdtemp()); items = []; meta = open(a.out / "clips.jsonl", "w")
    for i, (c, e, top) in enumerate(picks):
        cid = f"{P}{c}{i}"
        for k in range(8):                      # the box's Hub relay can drop for a minute; retry instead of losing the round
            try: f = hf_hub_download(e["repo"], e["path"], repo_type="dataset", local_dir=str(tmp)); break
            except Exception as ex:
                if k == 7: raise
                print("download retry", k + 1, e["path"], type(ex).__name__, flush=True); time.sleep(30)
        st = max(0.0, e["start"] - 1.0); du = min(e["end"] + 1.0 - st, 8.0)
        mp3 = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{st:.2f}", "-t", f"{du:.2f}", "-i", f, "-ac", "1", "-ar", "24000",
                              "-b:a", "64k", "-af", "loudnorm=I=-20:TP=-2", "-f", "mp3", "-"], capture_output=True).stdout
        (a.out / "clips" / f"{cid}.mp3").write_bytes(mp3)
        meta.write(json.dumps({"id": cid, "cls": c, "top": top, "det_peak": e["peak"], "repo": e["repo"], "path": e["path"],
                               "clip_start": round(st, 2), "clip_dur": round(du, 2), "event_start": e["start"], "event_end": e["end"],
                               "file": f"clips/{cid}.mp3"}) + "\n")
        items.append({"id": cid, "cls": c, "b64": base64.b64encode(mp3).decode()})
        Path(f).unlink(missing_ok=True)
    if a.carry:                     # unanswered clips from an earlier round: same audio, new id, origin kept
        src = Path(a.carry).parent
        for j, x in enumerate(map(json.loads, open(a.carry))):
            cid = f"{P}{x['cls']}{len(picks) + j}"; mp3 = (src / x["file"]).read_bytes()
            (a.out / "clips" / f"{cid}.mp3").write_bytes(mp3)
            meta.write(json.dumps({**x, "id": cid, "file": f"clips/{cid}.mp3", "carried_from": x["id"]}) + "\n")
            items.append({"id": cid, "cls": x["cls"], "b64": base64.b64encode(mp3).decode()})
    if a.reask:                     # same clips, same ids, so the answers join the earlier round's clips.jsonl
        src = Path(a.reask).parent
        for x in map(json.loads, open(a.reask)):
            mp3 = (src / x["file"]).read_bytes(); (a.out / "clips" / f"{x['id']}.mp3").write_bytes(mp3)
            meta.write(json.dumps(x) + "\n"); items.append({"id": x["id"], "cls": x["cls"], "b64": base64.b64encode(mp3).decode()})
    meta.close()
    random.shuffle(items)          # mixed order: no anchoring on the detector's class within a section
    def card(it):
        alts = "".join(f'<button data-v="{k}">{html.escape(t)}</button>' for k, t in ALT if k != it["cls"])
        return (f'<div class="clip" data-id="{it["id"]}"><div class="top"><span class="i"></span><audio controls preload="none" '
                f'src="data:audio/mpeg;base64,{it["b64"]}"></audio><button class="yes" data-v="y">Yes, {html.escape(it["cls"])}</button></div>'
                f'<div class="alts"><span>No, it is:</span>{alts}</div></div>')
    page = f'''<!DOCTYPE html><html><head><meta charset="utf-8"><title>Sound labelling — round {RN}</title><style>
body{{font:15px -apple-system,Helvetica,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#222;counter-reset:c}}
.clip{{padding:10px 0;border-bottom:1px solid #eee;counter-increment:c}} .top{{display:flex;gap:10px;align-items:center}}
.i::before{{content:counter(c);color:#999;display:inline-block;width:28px;text-align:right}} audio{{height:32px;width:330px}}
.alts{{margin:6px 0 0 38px;display:flex;flex-wrap:wrap;gap:5px;align-items:center}} .alts span{{color:#888;font-size:13px;margin-right:4px}}
button{{padding:3px 9px;border:1px solid #bbb;background:#fff;border-radius:6px;cursor:pointer;font-size:13px}}
button.yes{{font-size:14px;padding:4px 12px}} button.on{{background:#fff2c6;border-color:#c90}} button.yes.on{{background:#d6f5d6;border-color:#4a4}}
#bar{{position:sticky;top:0;background:#fff;padding:10px 0;border-bottom:2px solid #222;display:flex;gap:12px;align-items:center;z-index:2}}
</style></head><body><div id="bar"><b>Round {RN}</b><span id="n">0 / {len(items)} answered</span><button id="copy">Copy results</button><button id="dl">Download results</button><span id="msg"></span></div>
<p>Each clip is the detector's guess with about a second either side. <b>Pick every sound you hear</b>: clips can be a blend,
so press as many buttons as apply (press again to undo). If the guess is right, press <b>Yes</b>, plus anything else in the clip
(e.g. <b>Yes, laugh</b> + <b>just speech</b>). If the guess is wrong, press what it actually is: <b>moan</b>, <b>growl</b>,
<b>roar / yell</b> and the rest are the sounds we are short of. <b>nothing / noise</b> clears the others.
Answers are saved in this browser as you go. When done, press <b>Copy results</b> and paste the code into the chat.</p>{"".join(card(it) for it in items)}
<script>
const K="nvdet_label_v{RN}",R=JSON.parse(localStorage.getItem(K)||"{{}}"),S={{}},N={len(items)};
const IDS=new Set([...document.querySelectorAll(".clip")].map(d=>d.dataset.id)),SK={json.dumps(a.seed_key or "")};
let R0=R; if(SK&&!Object.keys(R).length) R0=JSON.parse(localStorage.getItem(SK)||"{{}}");   // answers given on the earlier page
for(const [k,v] of Object.entries(R0)) if(IDS.has(k)) S[k]=Array.isArray(v)?v:[v];   // earlier single answers carry over
function save(){{localStorage.setItem(K,JSON.stringify(S));}}
function paint(){{document.querySelectorAll(".clip").forEach(d=>d.querySelectorAll("button").forEach(b=>b.classList.toggle("on",(S[d.dataset.id]||[]).includes(b.dataset.v))));
document.getElementById("n").textContent=Object.keys(S).length+" / "+N+" answered";}}
document.querySelectorAll(".clip button").forEach(b=>b.onclick=()=>{{const id=b.closest(".clip").dataset.id,v=b.dataset.v;let a=S[id]||[];
if(a.includes(v)) a=a.filter(x=>x!==v); else if(v==="none") a=["none"]; else a=a.filter(x=>x!=="none").concat(v);
if(a.length) S[id]=a; else delete S[id]; save(); paint();}});
document.getElementById("copy").onclick=()=>{{const t="NVDET{RN}:"+Object.entries(S).map(([k,v])=>k.slice({len(P)})+"="+v.join("+")).join(",");
navigator.clipboard.writeText(t).then(()=>document.getElementById("msg").textContent="Copied — paste it in the chat.",()=>prompt("Copy this:",t));}};
document.getElementById("dl").onclick=()=>{{const t="NVDET{RN}:"+Object.entries(S).map(([k,v])=>k.slice({len(P)})+"="+v.join("+")).join(",");
const u=URL.createObjectURL(new Blob([t],{{type:"text/plain"}})),l=document.createElement("a");l.href=u;l.download="nvdet_round{RN}_answers.txt";l.click();
document.getElementById("msg").textContent="Saved nvdet_round{RN}_answers.txt — attach the file in the chat.";}};
paint();</script></body></html>'''
    (a.out / f"label_round{RN}.html").write_text(page); print("wrote", a.out / f"label_round{RN}.html", len(items), "clips")


if __name__ == "__main__": main()
