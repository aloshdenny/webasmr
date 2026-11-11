# Brief: plan the T2A conversation + story dataset

You are the lead agent on a planning task. You have no prior context on this project; everything you need to start
is below. **Your deliverable is a written plan, not a built dataset.** Use subagents to research in parallel, then
write one plan document. Do not run long or costly jobs, change live systems or delete anything (rules in §7).

---

## 1. What the project is (T2A = text-to-ASMR)

T2A generates intimate, close-mic voice audio in the style of ASMR creators: whispered and soft-spoken speech with
the non-verbal sounds that make it feel real (breaths, mouth sounds, sighs, laughter), plus physical "trigger"
sounds (tapping, brushing, crinkling...). The owner is Alosh (GitHub `aloshdenny`, Hugging Face `aoxo`). There is a
community labelling site, the **ASMR Board** (https://asmrboard.vercel.app, Supabase backend), with an 18+ gate and
per-user SFW/NSFW preferences.

The generator today is **Chatterbox TTS** (Resemble AI): **T3** (a Llama-style autoregressive transformer, text ->
speech tokens at 25 Hz) + **S3Gen** (flow-matching decoder, tokens -> 24 kHz audio). We fine-tune T3 with LoRA on
cleaned ASMR speech. The text carries **inline tags** for every non-speech event, so the model never invents a sound
it wasn't asked for:

    Hey... [pause 1.8s] you look tired. [breathing] Come here, [oral sounds] let me take care of you.

Tags come from an **ontology** of sound classes (§3) and are produced by labelling the real gaps between words
in the training audio (Gemini via Vertex AI + our own CLAP audio classifier, fused, with human votes on the Board).

## 2. The goal this dataset serves

Alosh wants one model family that can do **both** of these, with life-like delivery, in **SFW and NSFW** modes:

1. **Story / scene mode.** Input: a prompt for a story or scene (e.g. "a cozy rainy-night story, sfw" or an NSFW
   scenario between adults). Output: a long-form, Wattpad-like or life-like script performed as ASMR audio, with
   ontology tags for every pause, breath, mouth sound and trigger.
2. **Duplex call mode.** Input: a live phone-style call from a human (their speech, interruptions, silences).
   Output: the companion's spoken responses in real time, like a realistic call with a close friend or partner:
   backchannels ("mm", "yeah"), laughter, sighs, overlap and turn-taking, in the requested SFW/NSFW register.

**We already have plenty of the receiving end** (performed ASMR monologue audio + transcripts + tags). **What we
lack is the sending end** (realistic human requests, prompts and call-side speech) **and paired data** (input ->
correct response) for both modes. The plan must cover both ends and the pairing.

Inspiration for mode 2: Block's "Dessa" (https://block.xyz/dessa), a full-duplex speech-only conversation model
(no architecture published). The open analogue is **Kyutai Moshi**: full-duplex, Mimi codec at 24 kHz, two audio
streams + an "inner monologue" text stream; LoRA fine-tuning via https://github.com/kyutai-labs/moshi-finetune
(stereo wav, left = model, right = user; a sibling `.json` with `{"alignments": [[word, [start, end],
"SPEAKER_MAIN"], ...]}` for the left channel; weights CC-BY 4.0; the example run is ~40 GB VRAM on one H100).

## 3. The ontology (the label vocabulary every output must use)

- **File:** `ontology/ontology_v2.json` (version **2.1**, 53 leaves in 8 groups: vocal, mouth, touch, materials,
  grooming, liquid, mic, ambient, plus `other`). Each leaf has `id`, `name`, `parent`, `legacy_label` (one of the
  20 coarse labels the Board and older models use), `nsfw_hint`, and AudioSet / FSD50K mappings.
- Vocal leaves include `whispering`, `soft_speech`, `normal_speech`, `humming`, `singing_soft`, `laughing`,
  `breathing`, `sighing`, `heavy_breathing` (nsfw hint), `moaning` (nsfw hint). Mouth leaves: `kissing`,
  `lip_smacking`, `tongue_clicking`, `wet_mouth`, `licking_sucking` (nsfw hint), `chewing`, `drinking`,
  `crunching_food`.
- `ontology/leaf_signatures.json`: a one-line acoustic description of each leaf ("textual spectrogram").
- New-sound candidates found by Gemini's free-text answers (not yet in the ontology): throat clearing, footsteps,
  coughing, clinking, clapping, cat purring. The plan should say how the ontology grows (a review step, not
  silent additions).
- Known weakness (measured 2026-11-11): on short clicky mouth sounds between whispers, Gemini says
  nail_tapping / clicking while CLAP says kissing / popping. Board batch `2026-11-ytwg-a` (298 gaps, 3 votes each)
  is collecting human votes to settle it; score with `scripts/score_gap_votes.py`.

## 4. Where things are

Repository: https://github.com/aloshdenny/text2asmr (private). Local checkouts on the Mac:
- `/Users/aoxo/vscode/text2asmr`: main checkout (branch `clap-v8.4`). Has `README.md` (project history),
  `docs/` (`DATA_NOTES.md`, `GENERATOR_V2.md`, `DATA_BALANCE_PIPELINE.md`, `T2A_V1_MODEL_CARD.md`, the original
  T2A paper `T2A_NSCTC2024.pdf`), `backend/` (ASMR Board: `backend/README.md`, `sync/push_clips.py`,
  `sync/pull_labels.py`).
- `/Users/aoxo/vscode/text2asmr-t2a-v2`: worktree, branch `t2a-v2` (local only, **not pushed**). Has the newest
  code: `ontology/`, `scripts/content_filter.py` + `scripts/screen_transcripts.py` (the content screens),
  `scripts/build_speech_windows_v2.py`, `scripts/clean_speech_v2.py`, `scripts/train_t3_v2.py`,
  `scripts/generate_t2a_v1.py` (story renderer, phrase mode + real breaths), the gap-tagging pipeline
  (`tag_yt_whisper_gaps.py`, `clap_gap_leaves.py`, `fuse_gap_tags.py`, `verify_gap_words.py`), and the call pilot
  (`call_build_pilot.py`, `call_align.py`).

Data (read; never re-upload or redistribute anything without asking):
- **Hugging Face (account `aoxo`):**
  - `aoxo/t2a-mommy` (female voices, ~64k recordings) and `aoxo/t2a-daddy` (male, ~56k): creator-attributed
    ASMR / audio-roleplay corpora with word-aligned transcripts, mostly **NSFW** adult audio scripts (scraped from
    community audio sites). Together ~29k h of audio, ~14k h of speech. Labels for every gap
    (whispering, breathing, oral sounds, moaning...). These are the richest source of **life-like NSFW and SFW
    response scripts** (what a performer actually says), but they are monologues, not dialogues.
  - `aoxo/t2a-base-ds`: `events/` = 34,301 human-labelled AudioSet + FSD50K clips mapped to ontology v2 leaves
    (`events/manifest.jsonl`); `speech/` = DeepASMR speech.
  - `aoxo/clap-ft-data`: CLAP checkpoints (`v9_base_ckpt/best`, `v9_speech_ckpt/best`, each with `leaf_head.pt`).
  - T3 adapters (private): `aoxo/text2asmr-t2a-v2-edges` (current best soft-spoken voice), `-t2a-v2`, `-t2a-v2-full`.
  - `aoxo/t2a-eval-external`: external eval clips.
- **Google Cloud, project `superfloat-t2a`** (gcloud configuration `superfloat`, account alosh@superfloat.si,
  billed to SuperFloat credits). Bucket `gs://superfloat-t2a-whisper`:
  - `audio/`, `align/`: ~600 YouTube whisper-ASMR videos (mostly **SFW**) with faster-whisper word transcripts.
  - `gap_labels_v2.jsonl` (Gemini ontology-v2 tags per gap, with extra sounds and free-text "other"),
    `gap_clap.jsonl` (CLAP leaf scores), `fused/` (`gap_tags.jsonl` strong/medium tiers, `review.jsonl`,
    `new_sounds.json`).
  - `call/seamless/`: 110 real two-person conversations (friends 52, romantic partners 55) from Meta's
    **Seamless Interaction** dataset (https://huggingface.co/datasets/facebook/seamless-interaction, **CC-BY-NC
    4.0**, ~4,000 h total, one 48 kHz wav + word-timed transcript per participant; `relationships.csv` tags
    friends / partners / strangers). `call/pilot/`: a pilot that keeps one side as the caller and re-voices the
    other side's real words in one synthetic companion voice, as Moshi training data (in progress).
  - VMs: `t2a-tagger` (always on, CPU) and spot L4 GPUs `t2a-l4e` (asia-south1-a) / `t2a-l4` (us-central1-b), one
    GPU at a time (project quota). Gemini runs through Vertex AI on this project (no daily cap); Gemini 3 Flash with
    high thinking was the best labeller in our benchmarks (Pro and newer Flash versions were not better).
- **Mac local:** `~/t2a_local/` (`whisper/` = YouTube work dir, `leafbench/` = model-vs-human benchmark,
  `call/` = conversation pilot, `story_any/` = rendered stories).
- **Research server** (Windows, PowerShell over SSH via Tailscale `research@100.86.165.70`): creator recordings,
  cleaned speech spans, fused labels and content blocklists under `D:\t2a` (`D:\t2a\fused\`, `D:\t2a\t2av2\`).
  Work only under `D:\t2a`; never touch WSL, `C:` or other people's jobs; the GPU is often busy.
- **Laptop** (Windows, RTX 3050 4 GB, SSH `alosh@100.107.175.57`): downloads and transcribes YouTube candidates
  in `C:\Users\alosh\t2a_whisper`.
- Shared notes from earlier sessions (context, read-only for you):
  `/Users/aoxo/Library/Application Support/Claude/side-session-notes/local_9a4b36dc-d9b4-4770-ac76-9d54629450f0/`.
- Claude memory notes with measured findings: `/Users/aoxo/.claude/projects/-Users-aoxo-vscode-text2asmr/memory/`
  (`t2a-v2-findings.md`, `t2a-clap-v9.md`, `t2a-whisper-gcp.md`).

Credentials live in `~/.t2a_env`, `~/.t2a/asmrboard.env` and `~/.cache/huggingface/token`. **Never print, copy
or commit them.**

## 5. What the plan must answer

Spin up subagents (suggested split below; adjust if you see a better one). Each reports facts with file paths /
URLs; you synthesize.

1. **Internal inventory.** What we have per mode and per end: hours, speakers, SFW/NSFW share, transcript and tag
   quality, licences/provenance, where it sits. Read the docs and memory notes above; sample manifests (small reads
   only). Note what the receiving end already covers (monologue performance) and what is missing.
2. **Ontology + tag grammar.** One output format for both modes: how ontology v2.1 leaves, pauses, delivery
   (whisper / soft / normal), SFW/NSFW register and speaker turns are written in text, and how they map to the
   20 legacy labels. How new sounds enter the ontology. Check it against `GENERATOR_V2.md` (tag rules, window
   sizes) and the T3 text limits.
3. **Sending end, story mode.** Sources of realistic story/scene prompts (SFW and NSFW) and of Wattpad-like long
   form text. Licensing is the constraint: **do not plan to scrape Wattpad or other copyrighted fiction**; consider
   permissively licensed corpora, prompts derived from our own corpora's titles/tags (the creator recordings have
   titles that describe the scenario), and LLM generation with human review. Note that frontier LLMs (Claude,
   Gemini) may decline explicit sexual text; say how NSFW responses are sourced instead (e.g. the real
   human-performed scripts in `t2a-mommy` / `t2a-daddy`, re-used as targets, with prompts written to fit them).
4. **Sending end, call mode.** Real two-sided conversation audio (Seamless Interaction, CANDOR, Fisher/LDC,
   DailyTalk, others): hours, two-channel or not, licence, intimacy of relationships, phone vs face-to-face.
   How to get caller speech for NSFW calls (actors? consented volunteers via the Board? synthetic callers?).
   Include turn-taking realism: overlaps, backchannels, silences, latency.
5. **Pairing + response generation.** For each mode: how an input is paired with the correct response (re-voicing
   real dialogue, LLM-written responses grounded in our corpora's style, retrieval of real performed lines, human
   preference votes on the Board). Which voice(s) the companion uses and how it stays consistent. Then how
   responses get audio and tags: T3 rendering, real breaths, the gap-tag pipeline.
6. **Safety and content policy** (must be built into the pipeline, not bolted on):
   - Adults only. The owner's rule: **block minor-coded content**. Reuse `scripts/content_filter.py`
     (`blocked_title`) and `scripts/screen_transcripts.py` (`TERMS`, `AGES`, `PARENT_INCEST`) and the
     blocklists on the research server; every generated or sourced text passes them.
   - SFW/NSFW is a label on every example, matching the Board's per-user preference (`clips.nsfw`).
   - No cloning of a real, identifiable person's voice for the companion without their consent; the call pilot
     uses Chatterbox's built-in synthetic voice for this reason.
   - Respect dataset licences (Seamless is non-commercial; LDC corpora need a licence). Flag anything that blocks
     a commercial release.
7. **Evaluation.** How we will know responses are "correct" and life-like: WER, tag precision against human
   votes, turn-taking metrics (Full-Duplex-Bench), human A/B listening on the Board, SFW/NSFW adherence, and a
   held-out set of creators/speakers.
8. **Build plan.** Stages, pilot sizes before scale-up, compute (which machine/GPU), cost estimates (Vertex
   Gemini, GPU hours), risks, and the decisions Alosh must make (list them explicitly; do not decide them).

## 6. Output

Write `docs/DATASET_PLAN.md` in `/Users/aoxo/vscode/text2asmr-t2a-v2` with:
- a one-page summary (what we build, for which mode, in which order);
- the data schema for both modes: one JSON record per example (input, response text with ontology tags, audio
  paths, register sfw/nsfw, speakers, provenance, licence, screens passed);
- a source table (dataset, hours, ends covered, licence, SFW/NSFW, status: have / can get / blocked);
- the staged build plan with pilot sizes, compute and cost;
- open decisions for Alosh.
Cite every number with where it came from. Mark estimates as estimates. Keep it under ~8 pages.

## 7. Rules

- Planning only: small reads and samples are fine; no training, bulk downloads, bulk Gemini calls or GPU jobs.
- Do not modify the ASMR Board (adding clips, changing batches or votes), Hugging Face repos or the GCS bucket.
  Do not delete or overwrite data. Do not push to git; commit locally on branch `t2a-v2` only if you add files,
  with no attribution lines.
- Never print or copy credentials. Never start or kill processes on the research server, laptop or VMs.
- Ask Alosh before anything outward-facing or costly.
