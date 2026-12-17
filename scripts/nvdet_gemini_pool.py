#!/usr/bin/env python3
"""Clip pool for Gemini labelling, cut from a full vocal-map pass (e.g. vm_r5 with the r5 detector).

Only training-side creators: creators held back for human eval (nvdet_human.held) and held-out recordings
(heldout.json) are skipped, so Gemini labels never touch the eval set. Events already asked about in a human
round are skipped. Each class is sampled evenly across detector-score bands (so the model sees easy and hard
cases), with a cap per creator per band. Recordings are downloaded once and every chosen event cut from them.

  python nvdet_gemini_pool.py --rows vm_r5/vocal_map.0of1.jsonl --out gemini_pool \
      --plan '{"moan": 1600, "giggle": 200, "chuckle": 200}' --heldout heldout.json \
      --exclude labels/listen_v2/clips.jsonl labels/listen_v3/clips.jsonl labels/listen_v4/clips.jsonl
"""
import argparse, hashlib, json, random, subprocess, tempfile
from collections import defaultdict
from pathlib import Path
from nvdet_human import held
from nvdet_label_page import CONSENTED

BANDS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--plan", required=True, help='JSON {"class": n}'); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--heldout"); ap.add_argument("--exclude", nargs="*", default=[]); ap.add_argument("--val-frac", type=float, default=0.35)
    ap.add_argument("--per-creator-band", type=int, default=12)
    a = ap.parse_args(); random.seed(a.seed); plan = json.loads(a.plan)
    held_recs = {r.lower() for r in json.load(open(a.heldout)).get("recordings", [])} if a.heldout else set()
    asked = {(x["path"], round(x["event_start"], 1)) for f in a.exclude for x in map(json.loads, open(f))}
    ev = defaultdict(lambda: defaultdict(list))                       # cls -> band -> events
    skipped = defaultdict(int)
    for l in open(a.rows):
        try: d = json.loads(l)
        except json.JSONDecodeError: continue
        if d.get("error") or d["repo"] not in CONSENTED: continue
        creator = d["path"].split("/")[0]
        if held(creator, a.val_frac): skipped["held_back_creator"] += 1; continue
        if d["path"].lower() in held_recs: skipped["held_out_recording"] += 1; continue
        for e in d.get("events", []):
            if e["cls"] not in plan or (d["path"], round(e["start"], 1)) in asked: continue
            b = next(i for i in range(len(BANDS) - 1) if e["peak"] < BANDS[i + 1]) if e["peak"] >= BANDS[0] else None
            if b is not None: ev[e["cls"]][b].append({**e, "repo": d["repo"], "path": d["path"]})
    print("skipped recordings:", dict(skipped), flush=True)
    picks = []
    for c, n in plan.items():
        nb = len(BANDS) - 1; want = n // nb; got = []
        for b in range(nb):
            xs = ev[c][b][:]; random.shuffle(xs); per = defaultdict(int); k = 0
            for e in xs:
                who = e["path"].split("/")[0]
                if k >= want: break
                if per[who] >= a.per_creator_band: continue
                per[who] += 1; got.append((c, b, e)); k += 1
            print(f"{c} band {BANDS[b]:.1f}-{min(BANDS[b + 1], 1.0):.1f}: {len(ev[c][b])} events -> {k}", flush=True)
        picks += got
    by_rec = defaultdict(list)
    for p in picks: by_rec[(p[2]["repo"], p[2]["path"])].append(p)
    (a.out / "clips").mkdir(parents=True, exist_ok=True)
    meta_p = a.out / "clips.jsonl"
    done = {json.loads(l)["key"] for l in open(meta_p)} if meta_p.exists() else set()   # resumable after a power loss
    meta = open(meta_p, "a")
    from huggingface_hub import hf_hub_download
    tmp = Path(tempfile.mkdtemp()); n_done = 0
    for (repo, path), ps in sorted(by_rec.items()):
        todo = [p for p in ps if f"{path}@{p[2]['start']:.2f}:{p[0]}" not in done]
        if not todo: continue
        try: f = hf_hub_download(repo, path, repo_type="dataset", local_dir=str(tmp))
        except Exception as ex: print("download failed", path, str(ex)[:120], flush=True); continue
        for c, b, e in todo:
            key = f"{path}@{e['start']:.2f}:{c}"
            cid = "g_" + c + "_" + hashlib.md5(key.encode()).hexdigest()[:10]   # stable across reruns
            st = max(0.0, e["start"] - 1.0); du = min(e["end"] + 1.0 - st, 8.0)
            mp3 = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{st:.2f}", "-t", f"{du:.2f}", "-i", f, "-ac", "1", "-ar", "24000",
                                  "-b:a", "64k", "-af", "loudnorm=I=-20:TP=-2", "-f", "mp3", "-"], capture_output=True).stdout
            if not mp3: continue
            (a.out / "clips" / f"{cid}.mp3").write_bytes(mp3)
            meta.write(json.dumps({"id": cid, "key": key, "cls": c, "band": BANDS[b], "det_peak": e["peak"], "repo": repo, "path": path,
                                   "clip_start": round(st, 2), "clip_dur": round(du, 2), "event_start": e["start"],
                                   "event_end": e["end"], "file": f"clips/{cid}.mp3"}) + "\n"); meta.flush(); n_done += 1
        Path(f).unlink(missing_ok=True)
    print(f"POOL_DONE {n_done} new clips, {len(picks)} planned", flush=True)


if __name__ == "__main__": main()
