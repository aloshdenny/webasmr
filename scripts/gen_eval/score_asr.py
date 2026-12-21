#!/usr/bin/env python3
"""WER (faster-whisper large-v3, GPU fp16) and speaker similarity (Chatterbox's VoiceEncoder, as score_story_v2.py)
for every finished (A) take and every (B) window. WER = ab_decoder_v2.wer (tags removed, [a-z']+ tokens); wer_content
also drops filler/vocalisation tokens Whisper writes for a moan or breath ("mm", "ah", "hmm"...), so it counts only
damage to the scripted words. Resumable: rows already in scores/asr.jsonl are skipped."""
import difflib, json, re, sys
from pathlib import Path
import numpy as np, soundfile as sf, librosa
ROOT = Path.home() / "alosh/gen_eval"
sys.path.insert(0, str(ROOT / "scripts"))
from faster_whisper import WhisperModel
from chatterbox.models.voice_encoder import VoiceEncoder
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
TAGRX = re.compile(r"\[[^\]]*\]")
norm = lambda s: re.findall(r"[a-z']+", s.lower())
# vocalisation tokens only (generator FILLERS forms + laughs); never a real word such as "a", "he", "oh" is not in any script
FILL = re.compile(r"^(m{2,}h*|h+m+|m+h+m+|a+h+|o+h+|u+h+|u+m+|huh|(?:ha){2,}h?|(?:he){2,}h?|hah+|heh+)$")
def wer(ref, hyp):
    r, h = ref, hyp; d = list(range(len(h) + 1))
    for i, x in enumerate(r, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(h, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[len(h)] / max(1, len(r))
out_f = ROOT / "scores/asr.jsonl"; out_f.parent.mkdir(exist_ok=True)
done = {json.loads(l)["key"] for l in open(out_f)} if out_f.exists() else set()
asr = WhisperModel("large-v3", device="cuda", compute_type="float16")
ve = VoiceEncoder(); ve.load_state_dict(load_file(hf_hub_download("ResembleAI/chatterbox", "ve.safetensors"))); ve.eval()
emb = lambda y: (lambda e: e / np.linalg.norm(e))(np.asarray(ve.embeds_from_wavs([y], sample_rate=16000))[0])
refs = {v: {k: emb(librosa.load(ROOT / f"refs/{v}{s}.wav", sr=16000)[0]) for k, s in (("raw", ""), ("clean", "_clean"))} for v in ("f", "m")}
def score(key, wav, text, voice, extra):
    if key in done: return
    y16 = librosa.load(wav, sr=16000)[0]
    segs = list(asr.transcribe(y16, language="en", beam_size=5, word_timestamps=True, condition_on_previous_text=False, vad_filter=False)[0])
    words = [(w.word.strip(), round(w.start, 2), round(w.end, 2)) for s in segs for w in (s.words or [])]
    hyp = " ".join(s.text.strip() for s in segs)
    ref_w, hyp_w = norm(TAGRX.sub(" ", text)), norm(hyp)
    e = emb(y16)
    row = {"key": key, "wav": str(wav), "voice": voice, "seconds": round(len(y16) / 16000, 2), "text": text, "hyp": hyp,
           "wer": round(wer(ref_w, hyp_w), 4), "wer_content": round(wer(ref_w, [w for w in hyp_w if not FILL.match(w)]), 4),
           "n_ref_words": len(ref_w), "n_fillers": sum(bool(FILL.match(w)) for w in hyp_w),
           "spk_sim": round(float(e @ refs[voice]["raw"]), 4), "spk_sim_clean_ref": round(float(e @ refs[voice]["clean"]), 4),
           "words": words, **extra}
    # where the tag sits: the gap between the script word before it and the word after it, as heard
    if "tag_index" in extra:
        k = extra["tag_index"]; hw = [(re.sub(r"[^a-z']", "", w[0].lower()), w[1], w[2]) for w in words]
        hw = [w for w in hw if w[0]]
        m = {}
        for b in difflib.SequenceMatcher(a=ref_w, b=[w[0] for w in hw], autojunk=False).get_matching_blocks():
            for t in range(b.size): m[b.a + t] = b.b + t
        row["gap"] = [hw[m[k - 1]][2], hw[m[k]][1]] if (k - 1) in m and k in m else None
    with open(out_f, "a") as f: f.write(json.dumps(row) + "\n")
    done.add(key)
n = 0
for wav in sorted((ROOT / "out/A").glob("*/*.wav")):
    v = wav.parent.name; li, c, s = wav.stem.split("_")
    text = (ROOT / f"scripts_txt/A_{li}_{c}.txt").read_text()
    line = json.load(open(ROOT / "scripts/scripts_text.json"))["lines"][int(li[1:])]
    tag_index = len(norm(line.split("{TAG}")[0]))
    score(f"A/{v}/{wav.stem}", wav, text, v, {"part": "A", "line": int(li[1:]), "cond": c, "seed": int(s[1:]), "tag_index": tag_index}); n += 1
for wav in sorted((ROOT / "out/B").glob("*.wav")):
    name, v = wav.stem.split("_")
    takes = json.loads((wav.with_suffix(".takes") / "takes.json").read_text())
    for i, ch in enumerate(takes["chunks"]):
        w = wav.with_suffix(".takes") / f"win{i:02d}.wav"
        score(f"B/{wav.stem}/win{i:02d}", w, ch["text"], v, {"part": "B", "story": name, "window": i + 1, "n_windows": len(takes["chunks"])}); n += 1
    score(f"B/{wav.stem}/full", wav, takes["script"], v, {"part": "B", "story": name, "window": 0}); n += 1
print(f"ASR_DONE {n} items, {len(done)} rows")
