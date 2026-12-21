#!/usr/bin/env python3
"""Combine scores/asr.jsonl + scores/nvdet.jsonl (+ framewise npz) into results/results.json and results/tables.md.
(A) per tag: detector hit rate (clip max >= 0.5) for the requested class on tagged takes vs the untagged control takes of
the same lines/voices/seeds, on the finished file, on the raw model take, and locally in the gap where the tag sits;
WER of the words. (B) per story x voice x window: WER, speaker similarity, detector event rates, monotone-trend check."""
import json, re
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, spearmanr
ROOT = Path.home() / "alosh/gen_eval"; THR = 0.5
import sys; sys.argv = [sys.argv[0]]
from importlib import util as _u
_FILL = re.compile(r"^(m{2,}h*|h+m+|m+h+m+|a+h+|o+h+|u+h+|u+m+|huh|(?:ha){2,}h?|(?:he){2,}h?|hah+|heh+)$")
_norm = lambda s: re.findall(r"[a-z']+", s.lower())
def _wer(r, h):
    d = list(range(len(h) + 1))
    for i, x in enumerate(r, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(h, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[len(h)] / max(1, len(r))
asr = {}
for r in map(json.loads, open(ROOT / "scores/asr.jsonl")):     # wer_content recomputed with the final filler list
    ref, hyp = _norm(re.sub(r"\[[^\]]*\]", " ", r["text"])), _norm(r["hyp"])
    r["wer_content"] = round(_wer(ref, [w for w in hyp if not _FILL.match(w)]), 4); r["n_fillers"] = sum(bool(_FILL.match(w)) for w in hyp)
    asr[r["key"]] = r
nv = {r["key"]: r for r in map(json.loads, open(ROOT / "scores/nvdet.jsonl"))}
C = json.load(open(ROOT / "scores/nvdet_classes.json"))
EVENTS = [c for c in C if c != "whisper"]
def frames(key):
    z = np.load(ROOT / "scores/nvdet" / (key.replace("/", "__") + ".npz")); p = z["p"].astype(np.float32)
    return p, float(z["seconds"]) / max(1, p.shape[0])
CLS = {"breathing": "breath", "moaning": "moan", "oral": "lipsmack"}
res = {"threshold": THR, "detector": "~/alosh/t2a/nvdet_runs/r5/best.pt", "classes": C, "A": {}, "B": {}}
A = [r for r in asr.values() if r["part"] == "A"]
ctrl = [r for r in A if r["cond"] == "none"]
def rate(rows, cls, mode):
    hits = n = 0
    for r in rows:
        if mode == "final": p = nv[r["key"]]["max"][cls]
        elif mode == "raw": p = nv[r["key"] + "/raw"]["max"][cls]
        else:
            if not r.get("gap"): continue
            fp, dt = frames(r["key"]); i0, i1 = int((r["gap"][0] - 0.15) / dt), int((r["gap"][1] + 0.15) / dt) + 1
            p = float(fp[max(0, i0):max(i0 + 1, i1), C.index(cls)].max())
        hits += p >= THR; n += 1
    return hits, n
md = ["## (A) requested-sound fidelity: detector hit rate for the requested class (clip max >= 0.5)", "",
      "| tag (class) | tagged, finished file | control, finished file | Fisher p | tagged, raw take | control, raw take | tagged, at tag gap | control, same gap | WER tagged (content / raw) | WER control (content / raw) | mean clip-max p, tagged / control | Whisper filler tokens, tagged / control |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for tag, cls in CLS.items():
    tg = [r for r in A if r["cond"] == tag]; d = {}
    for mode in ("final", "raw", "gap"):
        d[mode] = {"tagged": rate(tg, cls, mode), "control": rate(ctrl, cls, mode)}
    (a, n1), (b, n2) = d["final"]["tagged"], d["final"]["control"]
    pval = fisher_exact([[a, n1 - a], [b, n2 - b]], alternative="greater")[1]
    per_voice = {v: {m: {"tagged": rate([r for r in tg if r["voice"] == v], cls, m), "control": rate([r for r in ctrl if r["voice"] == v], cls, m)}
                     for m in ("final", "raw", "gap")} for v in ("f", "m")}
    other = {c: {"tagged": rate(tg, c, "final"), "control": rate(ctrl, c, "final")} for c in EVENTS}
    w = lambda rs, k: round(float(np.mean([r[k] for r in rs])), 4)
    mp = lambda rs, c: round(float(np.mean([nv[x["key"]]["max"][c] for x in rs])), 4)
    res["A"][tag] = {"mean_clip_max_prob": {"tagged": mp(tg, cls), "control": mp(ctrl, cls)},
                     "whisper_filler_tokens": {"tagged": sum(x["n_fillers"] for x in tg), "control": sum(x["n_fillers"] for x in ctrl)},
                     "class": cls, "rates": d, "fisher_p_greater": round(float(pval), 4), "per_voice": per_voice,
                     "all_classes_final": other, "wer_content": {"tagged": w(tg, "wer_content"), "control": w(ctrl, "wer_content")},
                     "wer": {"tagged": w(tg, "wer"), "control": w(ctrl, "wer")},
                     "n_tagged_takes_with_errors": sum(r["wer_content"] > 0 for r in tg), "n": len(tg)}
    f = lambda x: f"{x[0]}/{x[1]} ({x[0] / max(1, x[1]):.0%})"
    md.append(f"| [{tag if tag != 'oral' else 'oral sounds'}] ({cls}) | {f(d['final']['tagged'])} | {f(d['final']['control'])} | {pval:.3f} | "
              f"{f(d['raw']['tagged'])} | {f(d['raw']['control'])} | {f(d['gap']['tagged'])} | {f(d['gap']['control'])} | "
              f"{w(tg, 'wer_content'):.3f} / {w(tg, 'wer'):.3f} | {w(ctrl, 'wer_content'):.3f} / {w(ctrl, 'wer'):.3f} | "
              f"{mp(tg, cls):.3f} / {mp(ctrl, cls):.3f} | {sum(x['n_fillers'] for x in tg)} / {sum(x['n_fillers'] for x in ctrl)} |")
md += ["", "## (B) long-form drift, per window", "",
       "| story / voice | window | seconds | tags asked | WER (content) | WER | spk sim | event rate | breath | moan | lipsmack |", "|---|---|---|---|---|---|---|---|---|---|---|"]
B = [r for r in asr.values() if r["part"] == "B"]
for sv in sorted({r["key"].split("/")[1] for r in B}):
    wins = sorted([r for r in B if r["key"].split("/")[1] == sv and r["window"] > 0], key=lambda r: r["window"])
    full = next(r for r in B if r["key"] == f"B/{sv}/full")
    rows = []
    for r in wins:
        p, dt = frames(r["key"])
        ev = p[:, [C.index(c) for c in EVENTS]].max(1) >= THR
        row = {"window": r["window"], "seconds": r["seconds"], "tags": re.findall(r"\[([a-z ]+)\]", r["text"]),
               "wer": r["wer"], "wer_content": r["wer_content"], "spk_sim": r["spk_sim"], "spk_sim_clean_ref": r["spk_sim_clean_ref"],
               "event_rate": round(float(ev.mean()), 4),
               **{f"{c}_rate": round(float((p[:, C.index(c)] >= THR).mean()), 4) for c in EVENTS},
               "fires": [c for c in EVENTS if nv[r["key"]]["max"][c] >= THR], "hyp": r["hyp"]}
        rows.append(row)
        md.append(f"| {sv} | {row['window']} | {row['seconds']:.1f} | {', '.join(row['tags']) or '-'} | {row['wer_content']:.3f} | {row['wer']:.3f} | "
                  f"{row['spk_sim']:.3f} | {row['event_rate']:.3f} | {row['breath_rate']:.3f} | {row['moan_rate']:.3f} | {row['lipsmack_rate']:.3f} |")
    idx = [r["window"] for r in rows]
    trend = {}
    for k, worse in (("wer_content", 1), ("wer", 1), ("spk_sim", -1), ("event_rate", 0)):
        x = [r[k] for r in rows]; rho = spearmanr(idx, x)[0] if len(set(x)) > 1 else 0.0
        steps = np.diff(x)
        mono_up = bool(np.all(steps >= 0) and x[-1] > x[0]); mono_down = bool(np.all(steps <= 0) and x[-1] < x[0])
        trend[k] = {"spearman_rho": None if rho != rho else round(float(rho), 3), "first": x[0], "last": x[-1],
                    "monotone_up": mono_up, "monotone_down": mono_down,
                    "monotone_degradation": (mono_up if worse == 1 else mono_down if worse == -1 else None)}
    gate_fail = any(trend[k]["monotone_degradation"] for k in ("wer_content", "spk_sim"))
    res["B"][sv] = {"windows": rows, "trend": trend, "gate_no_monotone_degradation": not gate_fail,
                    "full": {"seconds": full["seconds"], "wer": full["wer"], "wer_content": full["wer_content"], "spk_sim": full["spk_sim"]}}
    md.append(f"| {sv} | trend | full {full['seconds']:.0f} s | | rho {trend['wer_content']['spearman_rho']} | rho {trend['wer']['spearman_rho']} | "
              f"rho {trend['spk_sim']['spearman_rho']} | rho {trend['event_rate']['spearman_rho']} | | | gate {'PASS' if not gate_fail else 'FAIL'} |")
(ROOT / "results").mkdir(exist_ok=True)
json.dump(res, open(ROOT / "results/results.json", "w"), indent=1)
(ROOT / "results/tables.md").write_text("\n".join(md) + "\n")
print("\n".join(md)); print("REPORT_DONE")
