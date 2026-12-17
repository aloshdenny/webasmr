# T2A conversation + story dataset plan

Status, 2026-11-11:
- **Plan:** this document.
- **Text side:** being built on the Windows laptop (`dataset/t2a_text/`, §6.4). The pilot is done and validated
  (§6.4). The full creator-corpus text run is in progress.
- **Not done:** no audio has been rendered, nothing trained, nothing uploaded.

Numbers carry a source tag in brackets; the key is in §9. **est.** marks my estimate, to be replaced by a pilot
measurement. **[pilot]** marks a number measured by the text build in §6.4.

> **Two findings to act on before anything else** [mac-r §6–7]:
> - `aoxo/t2a-mommy` and `aoxo/t2a-daddy` are **public and ungated, with `apache-2.0` dataset cards**. That
>   covers ~1.7 TB of creators' adult audio that the project does not hold rights to.
> - The GitHub repo `aloshdenny/text2asmr` is **public (MIT)**. It includes the content-screen code.
>
> Both contradict the brief, which calls them private. Changing visibility is Alosh's call (D15).

---

## 1. Summary

**What we build:** one record format and one pipeline that produces *paired* examples for two modes, each
labelled `sfw` or `nsfw`, adults only:

| Mode | Input (sending end) | Response (receiving end) | Trains |
|---|---|---|---|
| **Story / scene** | a short user prompt ("cozy rainy-night story, sfw") | a long-form script with ontology tags + its audio | an LLM script writer (prompt -> tagged script) and T3 (tagged script -> audio) |
| **Duplex call** | a caller's audio stream (speech, silences, interruptions) | companion audio on its own channel, word-aligned, with backchannels / laughs / sighs / overlap | a Moshi LoRA (stereo: left = companion, right = caller) [moshi-ft] |

**The core idea:** we already own the hardest part of the receiving end — ~14k h of real, human-performed
intimate speech with word timings and gap tags [GEN2 §1]. So for both modes we **build the sending end
backwards from real performances** wherever we can, instead of generating responses from scratch:

- *Story:* write the prompt **for** an existing performance (instruction back-translation, as in Humpback /
  Suri / gutenberg-dpo [lit]). The response is the real script + tags + real audio. Generated scripts (SFW
  only) are a second, smaller source.
- *Call:* keep the **real human caller side** of real two-person conversations and re-voice the other side in
  one synthetic companion voice (the pilot in `call/pilot/`), then add an "intimate" layer by turning
  performer monologues (which already address "you") into calls with short inserted caller turns.

**Order:**
1. **Stage 0 (week 1):** freeze the record schema and tag format v1; one shared text screen applied at every
   entry point; licence decision (research-only vs commercial).
2. **Stage 1 (weeks 1–3): story pilot**, 200 SFW + 200 NSFW pairs, mostly from existing performances.
3. **Stage 2 (weeks 2–5): call pilot**, finish the 110-conversation Seamless pilot, then a 20 h Moshi LoRA
   smoke run.
4. **Stage 3: scale** whichever pilot passes its gates (§7), with human A/B on the ASMR Board.

**Biggest risks:**
- **Rights.**
  - Creator recordings carry no licence [README License].
  - Seamless, DeepASMR and Expresso are non-commercial.
  - Fisher needs LDC for-profit membership [call-r].
- **Policy.** Claude and Gemini policies bar *generating* sexually explicit text whatever the filter
  settings [story-r §3]. NSFW **responses must therefore come from real human-performed scripts**, never
  from a frontier LLM.

---

## 2. What we have (inventory)

Receiving end = performed speech the companion should sound like. Sending end = prompts / caller speech.
Pairs = input matched to its correct response.

| Asset | Where | Size | Ends | SFW/NSFW | Transcript / tags | Rights |
|---|---|---|---|---|---|---|
| `t2a-mommy` (F) | HF `aoxo/t2a-mommy`, **public**, 947 GB, 3,360 creator folders [mac-r §6] | 63,021 transcripts [pilot index]; median 13.3 min, 49.8 % speech [README l.9] | receiving | mostly NSFW; **no per-recording label** (`clips.nsfw` = title lacks "sfw") [onto-r §1] | `<file>.json` = words + silences only (no title, no tags) [pilot]; gap labels in `labels/qwen3omni*.jsonl` [pilot] | creators' own terms; card says apache-2.0 [mac-r §6] |
| `t2a-daddy` (M) | HF `aoxo/t2a-daddy`, **public**, 761 GB, 3,369 folders [mac-r §6] | 54,838 transcripts [pilot index] | receiving | same | same | same |
| both: titles, tags, screens [pilot] | file names | 120,397 recordings: 71,352 titled (the slug is the title), 49,045 hash-named (no title); 52,772 have Qwen gap labels; title screen blocks 2,190 | prompts (titles) | 1,355 titles say SFW (2 %) | Qwen labels per gap clip, legacy vocabulary (whispering 58 %, normal speech 17 %, breathing 9 %, mouth sounds 7 %, kissing 4 %, moaning 3 % in a 300k-row sample) | — |
| mommy + daddy | — | ~29k h audio, ~14k h speech; ~6,000–6,600 creators [GEN2 §1, §4; CARD] | receiving + **titles = weak prompts** | — | whispering 6.6M, breathing 1.15M, oral ~1.2M, moaning 0.47M labelled clips [GEN2 §1] | per creator; GWA script offers often bar monetisation [story-r §2] |
| AudioSet + FSD50K events | HF `aoxo/t2a-base-ds/events` | 34,301 clips -> 53 leaves (brief); ≤1,500/leaf [build_base_events.py] | tag training/eval | SFW; child/baby classes excluded [onto README] | human labels | AudioSet research use; FSD50K mixed incl. CC-BY-NC [build_base_events.py l.41] |
| DeepASMR speech | HF `aoxo/t2a-base-ds/speech` | DeepASMR-DB 670 h EN+ZH, 35 speakers (EN subset size not documented) [BEAT l.3] | receiving (SFW readings) | SFW | delivery + pause tags, no event tags [finalize_deepasmr.py] | **CC-BY-NC 4.0** |
| YouTube whisper ASMR | `gs://superfloat-t2a-whisper/{audio,align}` | 702 m4a (22.2 GB), 398 word alignments [mac-r §5] | receiving (SFW) + **titles = prompts** | SFW (0.7 % of gaps carry an nsfw-hint leaf) [inv-r §6] | Gemini v2.1 leaf per gap: 26,735 gaps; fused 26,420 = 11 % strong / 38 % medium / 52 % review [mac-r §5]; Gemini ledger $174.11 of $400 cap [mac-r §1] | YouTube uploaders'; no licence |
| Seamless call subset | `gs://…/call/seamless/` | 109 pairs on GCS (218 wav + json; 110 planned): romantic 55, friends 52, siblings 2, familiar 1 [mac-r §4–5]; median 172 s each [pilot] | **both ends, real** | SFW (lab, face-to-face) | per-participant word timing + VAD; **no laughter / non-speech tokens** [pilot] | **CC-BY-NC 4.0** [call-r §1] |
| Call pilot | `call_build_pilot.py` / `call_align.py` (t2a-v2) | **0 conversations exported**; `gs://…/call/pilot/` empty [mac-r §3–5] | caller real + companion re-voiced (built-in Chatterbox voice + `t2a-v2-edges`, tempo-fit 0.85–1.2, moshi-finetune layout) [mac-r §3] | SFW | — | inherits Seamless NC |
| Story renders | Mac `~/t2a_local/story_any` | not counted | response audio (synthetic) | both | `generate_t2a_v1.py` phrase mode | ours |
| ASMR Board | asmrboard.vercel.app (Supabase) | 6 s clips, 3 votes, ~10 % hidden controls; batch `2026-11-ytwg-a` = 298 gaps [backend README; brief] | human labels + future A/B | per-user SFW/NSFW pref | — | ours |
| T3 adapters | HF `aoxo/text2asmr-t2a-v2-edges` etc. (private) [mac-r §6] | v1: 881,646 windows / 1,931 h [CARD]. v2-edges: WER 0.039 on 30 s takes, with spans cut 0.2 s inside pauses [mac-r §1] | renderer | — | — | private |

**Measured quality bars to build on** [mac-r §1]:
- **Rendering.** Phrase mode gives WER 0.000–0.026. The model never breathes on cue, so real breath clips are
  mixed in.
- **Whisper references.** The "whisper" references are only half-whispered (voiced share 0.41).
- **Tagging at leaf level** against AudioSet/FSD50K humans:

  | Labeller | Top-1 correct |
  |---|---|
  | Gemini 3 Flash | 29 % |
  | CLAP v9-base | 60 % |
  | Both agree | 85 % |

  So fused tiers, not raw Gemini, go into records.
- **Blocklists today:**
  - 6,862 recordings in `blocked_recordings.txt` (2026-11-01, "minor-coded only");
  - 46,509 transcript-screen rows [pilot copy].

**What is covered:**
- **Story receiving end, both registers.** Real performed long-form monologues, word-timed and gap-tagged
  (NSFW-heavy from the creator corpora, SFW from YouTube and DeepASMR).

**What is missing:**
1. Story prompts. We only have titles. No prompt -> script pairs exist.
2. Any SFW long-form *story* text with a narrative arc. YouTube ASMR is mostly roleplay or trigger-focused.
3. Caller speech for intimate or NSFW calls. None exists, and no open dataset has it [call-r §5].
4. Two-channel conversation audio we may use commercially.
5. The voices are not yet consistent. Inference refs are creators' clips "not licensed for reuse" [inv-r §2].
6. Measured quality. T3 WER, event fidelity and listening tests are still "in progress" [CARD].

---

## 3. Tag grammar v1 (one format, both modes)

**How tags work today** [onto-r §2–3]:
- **Tags in T3 text are legacy labels, not leaves.** Only `[breathing]`, `[oral sounds]`, `[moaning]` and
  `[pause N.Ns]` appear in training text. Kissing is folded into oral sounds
  (`build_speech_windows_v2.py:30`).
- **Pauses** are quantised to 0.5 s with a 0.5 s floor, are tagged only when ≥ 0.7 s, and end the window
  when longer than 6 s (`:88–97`).
- **Renderer regex** is `\[([a-z ]+?)(?: ([\d.]+)s)?\]` (`generate_t2a_v1.py:27`). It rejects underscores.
- **No markers** exist for delivery, speaker, turn or register.
- **T3 limits:**

  | Adapter | Speech tokens | Text tokens | Window length | Words per window |
  |---|---|---|---|---|
  | v1 | 510 (20 s) | 330 | — | ≤ 55 |
  | v2 | 1010 (40 s) | 660 | 40 s span | ≤ 110 |

  The tokenizer is near character-level (704 BPE). `[pause 1.5s]` costs 10 tokens, `[breathing]` 6.
  `GENERATOR_V2.md`'s "≤ 128 text tokens" rule is stale.
- **Spare token slots.** The vocab already has `[sigh]`, `[laughter]`, `[kiss]`, `[whisper]`, `[gasp]` and
  9 unused `[PLACEHOLDER55..63]`. Text embeddings are frozen under the current LoRA.

**Proposal (two layers).**
- **Script layer.** Stored in the record; the planner parses it, then strips it.
  - Header: `#t2a v=1 mode=story|call register=sfw|nsfw delivery=whisper|soft|normal`. Per-speaker
    overrides use the form `delivery.A=…`.
  - Call turns are prefixed `A:` (companion) or `B:` (caller).
  - Script-only markers use angle brackets so they can never collide with the T3 regex:
    `<B: mm-hm>` (backchannel at this word), `<overlap 0.3s>` (turn starts before the previous ends),
    `<delivery soft>`.
- **Model layer.** What T3 sees.
  - Event tags are `[leaf name]`: the ontology id with spaces instead of underscores, e.g.
    `[lip smacking]`.
  - For current adapters the renderer rolls each leaf up to its `legacy_label`. Vocal leaves stay in T3
    text. Trigger leaves go to the trigger path, or become a pause of the same length.
  - Pauses are unchanged.
  - An optional window-initial delivery tag (`[whispering]`, `[soft speech]`, `[normal speech]`) waits for
    a retrain (decision D9).
- **Legacy mapping.** leaf -> `legacy_label` (from `ontology_v2.json`); pause -> silence / room tone;
  whisper -> whispering; soft/normal -> normal speech.
- **Register.** Lives only in the header and the record. It is never in model text.
- **SFW validator.** Rejects an `sfw` example that contains:
  - any of the 3 `nsfw_hint` leaves;
  - any Board NSFW-menu label (11 such labels, e.g. spanking, bed creaking);
  - a text-screen NSFW hit.
- **Moshi export.**
  - The `.json` alignments carry words only. A sibling field keeps the tags.
  - Whether to emit non-verbal tokens such as `[laughter]` into Moshi's text stream is an experiment for
    Stage 2.

Story example (SFW):
```
#t2a v=1 mode=story register=sfw delivery=whisper
Come in out of the rain. [pause 1.0s] Let me take your coat. [breathing] Sit by the fire... [pause 1.5s] [crackling] There. Is that better?
```
Call example (SFW):
```
#t2a v=1 mode=call register=sfw delivery.A=soft delivery.B=normal
A: Hey, you picked up. [pause 0.5s] Long day?
B: Yeah... <A: mm-hm> the train sat still for an hour.
A: <overlap 0.3s> Oh no. [sighing] Okay, get comfy. [pause 1.0s] I'll talk, you just listen.
```

**How the ontology grows.** This is a review step, not a silent addition.
1. **Candidates** go into `ontology/proposals/<id>.json`. Sources are Gemini `other_desc`, `new_sounds.json`
   and Board "something else" free text. Each candidate carries a count, 10 example gap ids, a draft
   `leaf_signatures` line, AudioSet/FSD50K mappings, a proposed `legacy_label` and `nsfw_hint`.
   - Today's candidates: throat clearing (12 of 31 `other` rows), metallic clinking (6), footsteps (4)
     [onto-r §5], plus coughing, clapping and cat purring (brief).
2. **Gate.** Each candidate goes into a Board batch: 50 gaps × 3 votes. It is promoted only if:
   - human majority agreement is ≥ 70 % (est. threshold, decision D10);
   - n ≥ 200 in-corpus occurrences;
   - Alosh signs off.
3. **Release.** Bump the minor version (2.2). Add a `migrations` entry mapping old -> new. Update the
   renderer, CLAP head and Board menu in the same change.
4. **Reconcile existing drift.**
   - The Board menu has 34 options, including 11 NSFW labels that have no leaf [onto-r §1].
   - The clicky-mouth dispute (Gemini says nail_tapping or clicking; CLAP says kissing or popping) is
     settled by batch `2026-11-ytwg-a` via `scripts/score_gap_votes.py` before any relabel.
   - Note: nail_tapping + clicking are 29.6 % of local v2.1 gap labels [inv-r §6]. They likely contain the
     same mouth clicks.

---

## 4. Data schema (one JSON record per example)

```jsonc
{
  "id": "story-000123" | "call-000045",
  "mode": "story" | "call",
  "register": "sfw" | "nsfw",              // required; drives Board pref (clips.nsfw) and training splits
  "lang": "en",
  "input": {                                // the sending end
    "prompt": "a cozy rainy-night story, sfw",            // story
    "prompt_source": "backtranslated|title_parsed|human|llm_sfw",
    "caller_audio": "gs://…/call/x/caller.wav",            // call: 24 kHz mono, right channel in export
    "caller_words": [["hey", [0.42, 0.61]], …],
    "caller_speaker": {"id": "seamless:V00_S0012_I00000123_P0042", "synthetic": false}
  },
  "response": {                             // the receiving end
    "script": "#t2a v=1 mode=story register=sfw …",      // script layer, §3
    "model_text": ["Come in out of the rain. [pause 1.0s] …"],   // per-window T3 text after roll-up
    "words": [["come", [0.10, 0.31]], …],                  // word alignment of the response audio
    "events": [{"leaf": "breathing", "t": [3.2, 3.9], "tier": "strong|medium|human", "src": "gemini+clap"}],
    "audio": "gs://…/story/000123/response.wav",           // 24 kHz; call: left channel
    "audio_kind": "real_performance|t3_render|revoiced",
    "voice": {"id": "companion_f1", "synthetic": true, "ref": "chatterbox_builtin"}
  },
  "export": {"moshi_stereo": "…/call-000045.wav", "moshi_alignments": "…/call-000045.json"},
  "provenance": {"source": "aoxo/t2a-mommy", "item": "<recording uid>", "creator": "<handle>",
                 "title": "<original title>", "derived_by": ["backtranslate@qwen3-…", "t3@edges"]},
  "licence": {"id": "creator-terms|CC-BY-NC-4.0|CC-BY-4.0|ours", "commercial_ok": false, "notes": ""},
  "screens": {"title": "pass", "text": "pass", "ages": "pass", "parent_incest": "pass",
              "semantic": "pass", "asr_rescreen": "pass", "version": "screens-2026-11-xx"},
  "quality": {"wer": 0.08, "tag_precision_vs_votes": null, "board_ab": null, "turn_metrics": null},
  "split": "train|dev|test_heldout_creator"
}
```
- **Rules.**
  - A record with any screen ≠ `pass` is never written.
  - `register` and `licence.commercial_ok` are mandatory.
  - The split is by **creator / speaker**, never by clip.
- **Storage.** Shards go under a new GCS prefix (proposed `gs://superfloat-t2a-whisper/dataset_v1/`). Mirror
  them to a new private HF repo **only with Alosh's OK**.

---

## 5. Sources (sending end, pairs, and what blocks a commercial release)

| Source | Size | Ends / use | Licence | SFW/NSFW | Status |
|---|---|---|---|---|---|
| Own creator corpora (mommy/daddy) titles + transcripts | ~14k h speech [GEN2] | story prompts (back-translated), NSFW responses (real), monologue->call responses | creators' terms; no licence | mostly NSFW | **have** (commercial: blocked until rights cleared, D1/D2) |
| Own YouTube whisper set titles/chapters | ~600 videos (brief); 53 h windows [inv-r] | SFW story prompts + real SFW responses | uploaders' | SFW | **have** (same caveat) |
| Seamless Interaction, naturalistic familiar | 1,427.6 h familiar; friends 0.605, partners 0.056 of 1,752 sessions => ~1,060 friend / ~98 partner sessions (est.) [call-r §2] | real caller + real responder, separate 48 kHz wav per person | CC-BY-NC 4.0 | SFW | **have 110**, can get more |
| Fisher English (+ Switchboard, CallHome) | ~1,960 h, 2-ch 8 kHz phone; CallHome = family/friends 56 h [call-r §1] | overlap/backchannel realism (Moshi used 2,000 h Fisher) | LDC; for-profit membership for commercial | SFW | **can get** (fee; D6) |
| CANDOR | 850+ h, 1,656 video-chat conversations, strangers [call-r §1] | caller realism, Full-Duplex-Bench uses it | unconfirmed (treat research-only) | SFW | can get (application) |
| Behavior-SD | 2,164 h synthetic duplex with backchannels/interruptions [call-r §1] | synthetic call structure | **CC-BY-4.0** | SFW | can get |
| DailyTalk | 20 h, 2,541 scripted dialogues [call-r §1] | moshi-finetune reference data | CC-BY-SA, "academic use" | SFW | can get (ambiguous) |
| PG-19 (Gutenberg) | 28,752 pre-1919 books [story-r §1] | SFW long-form narrative style, romance/gothic | Apache-2.0 | SFW | can get |
| gutenberg-dpo | 918 prompt->chapter rows [story-r §1] | template for back-translation | CC-BY-4.0 | SFW | can get |
| WildChat-1M / 4.8M | 838k / 3.2M convs; ~34 % fiction, erotica ~27 % of fiction (unconfirmed) [story-r §2] | how real users phrase story requests (prompt style only) | ODC-BY | mixed | can get |
| Behavioural stats (gaps ~200 ms mode, overlap <5 %, backchannels ~17/min) | literature [call-r §4] | target distributions for synthetic timing | n/a | — | have |
| WritingPrompts, Bluemoon, PIPPA, Wattpad/AO3/Literotica | — | — | Reddit/forum/third-party terms | mixed | **blocked** (do not use) |
| Expresso, IEMOCAP, InstructS2S, Emilia (non-YODAS) | — | — | non-commercial / academic | SFW | blocked for commercial |

---

## 6. Pipelines

### 6.1 Safety and register (applies to every stage)

**One function, `screen_text(text, kind)`,** wraps the existing screens:
- `content_filter.blocked_title`;
- `screen_transcripts` `TERMS` / `AGES` / `PARENT_INCEST`;
- the blocklists on the research server (`D:\t2a\fused\`, `D:\t2a\t2av2\`);
- uid exclude lists.

**It runs at six entry points:**
1. source title;
2. source transcript;
3. generated or back-translated prompt;
4. generated script;
5. caller transcript;
6. ASR of every rendered or re-voiced audio file. This catches what the model actually said.

**Known gaps to fix first** [onto-r §4]:
- `generate_t2a_v1.py` calls no screen.
- The screens are English-only.
- `AGES` misses "ten years old", "16yo", "15 y/o" and "10th grade".
- `teen` has no word boundary, so it also fires on "sixteen" (over-blocking).
- Nothing screens caller turns.

**Add a second, semantic layer.** A classifier prompt on Vertex Gemini answers yes/no to "is any character
minor-coded?" with reasons.
- This is *classification*, not generation.
- Every hit goes to a human queue. Nothing is auto-unblocked.
- Non-English text is dropped until a multilingual screen exists.

**Register rule.** An example is `nsfw` if any of these holds:
- the source is NSFW, and a title lacking "sfw" is not proof otherwise (D11);
- any `nsfw_hint` leaf or Board NSFW label is present;
- the semantic classifier says sexual.

`sfw` requires all of them to be clear. Board clips inherit `clips.nsfw` from `register`.

**Voices.**
- The companion uses only Chatterbox built-in or other synthetic voices, or a consented, contracted actor.
- No creator reference clips. Inference refs are "not licensed for reuse" [inv-r §2].
- Never a real identifiable person without written consent.
- Keep the Perth watermark on every render [CARD].

**Licence gate.** Every record carries `licence.commercial_ok`. A commercial training run filters on it.

### 6.2 Story mode

1. **Prompt back-translation** for real performances.
   - **SFW:** Gemini 3 Flash reads the title, chapters and the first 2 min of transcript, then writes 3
     prompts in user voice. Styles are sampled from WildChat phrasing patterns: short, medium, detailed.
   - **NSFW:** no frontier LLM sees explicit text (policy). Instead:
     - (a) parse the GWA-style title tags (`[F4M] [comfort] [sleep aid]` -> structured slots) and fill
       prompt templates; or
     - (b) use an Apache-2.0 open-weight model (Qwen3 / Mistral-Small) on our own GPU to write the prompt
       (D3).
2. **Response = the real performance.**
   - Cut the recording into the script layer: words + pauses + fused gap tags (strong/medium tiers from
     `fused/gap_tags.jsonl`).
   - The real audio is the target for T3 and for the script-writer model.
   - For voice consistency, a **re-rendered** copy (T3, companion voice) is optional (D5).
3. **SFW generated stories (second source).**
   - Gemini writes long-form ASMR scripts in the tag grammar. Few-shot examples are real SFW scripts.
     PG-19 passages are style references only.
   - Then: render with T3 + real breaths (`generate_t2a_v1.py --phrases`), run the gap-tag pipeline on the
     render, and check that the tags in the render match the tags in the script.
   - NSFW stories are **not** generated by Claude or Gemini (D3).
4. **Human review.** A Board task "does this prompt fit this story?" (yes/no, 3 votes), plus A/B of real vs
   rendered.

### 6.3 Call mode

1. **Real-conversation track** (finish the pilot).
   - Seamless naturalistic friends and partners: the caller side stays real; the companion side's real
     words are re-voiced in one synthetic voice (T3). Each word is time-aligned to its original timing
     (`call_align.py`), so gaps, overlaps and backchannels keep human statistics.
   - Export to Moshi stereo 24 kHz: left = companion, right = caller.
   - **Licence:** NC only, so this track is research-only unless Meta grants permission.
2. **Intimate track** (monologue -> call).
   - Performer scripts already speak to "you". Insert short caller turns where the performer pauses or
     answers an implied question (e.g. "(listener nods)", "you tell me about your day").
   - Caller turns are written by Gemini for SFW and by an open-weight model for NSFW (D3). They are
     screened, and kept short (1–8 words, est.).
   - **Companion audio:** T3 re-render of the performer's words in the companion voice, with the
     performer's real pause/breath/tag timeline.
   - **Caller audio** has three options (D4):
     - (a) synthetic callers: several TTS voices, phone-band augmentation as in Moshi [call-r §3];
     - (b) paid consented voice actors reading caller lines (ACX floor $100–250 per finished hour,
       adult-content rates unknown [call-r §5]);
     - (c) consented, age-verified Board volunteers recording caller lines. This is outward-facing; it
       needs a consent and recording flow.
   - **Timing:** sample turn gaps, overlaps and backchannel rates from the real Seamless/Fisher
     distributions, because synthetic dialogue has no natural overlap (Moshi needed Fisher for this
     [call-r §3]).
3. **Structure track** (optional): Behavior-SD (CC-BY), re-voiced, for commercial-safe turn-taking.
4. **Companion consistency.** One voice per persona (D5), the same T3 adapter and reference for every turn,
   and the previous turn's tail as the continuation prompt. A speaker-similarity score (`score_story_v2.py`)
   gates each conversation.

### 6.4 Text build (done on the laptop, 2026-11-11)

**Code:** `dataset/t2a_text/`.

| File | Role |
|---|---|
| `common.py` | Paths, ontology, splits |
| `screens.py` | The project's screens imported unchanged, plus `EXTRA_AGES`, an English check and a strong/weak register lexicon |
| `tags.py` | Tag grammar v1. Model windows follow `build_speech_windows_v2.py`'s rules |
| `prompts.py` | Title → prompts, deterministic, no LLM |
| `build_story.py` | `creator` and `yt` sources |
| `build_call.py` | Seamless |
| `validate.py` | Schema rules plus an independent re-screen of every text |

**Inputs.** Read from:
- the public HF corpora (`token=False`);
- text copied from GCS and the research server (blocklists, `transcript_screen_v3.jsonl`, fused tags, Seamless
  transcripts).

No credentials leave the Mac; no Gemini or GPU calls.

**Pilot results** [pilot]. `validate.py`: 0 errors, no creator / speaker / channel in two splits.

| File | Records | Speech | Model windows | Dropped (why) |
|---|---|---|---|---|
| `story_creator` (1 rec/creator) | 163 sfw + 192 nsfw | 13.3 h + 19.5 h | 2,604 | 38 screens, 7 non-English |
| `story_yt` (all 398) | 272 sfw + 5 nsfw | 91.4 h | 19,142 | 106 screens, 15 non-English |
| `call_seamless` (2 per pair) | 184 sfw | 2.5 h (companion side) | 2,236 | 26 screens, 8 too short, 2 missing |

**Full run.** `story_creator --all` over the 35,149 labelled, titled, unblocked recordings is running. Records
reference the corpus transcript instead of copying it: ~24 KB/record, ≈ 0.85 GB (est.). It is resumable with
`--resume`.

**What the pilot taught us:**
1. **The minor screens over-block benign SFW text.**
   - On the 398 YouTube SFW transcripts, `TERMS` fired on "daughter" 122×, "high school" 66× and "my son" 33×.
     27 % of videos were dropped.
   - The screens were built for NSFW titles and transcripts. They stay as they are; relaxing them for SFW-only
     text after human review is D14.
2. **Profanity is not NSFW.**
   - "fuck" fired 195× in SFW YouTube.
   - The register lexicon is now strong vs weak terms, with profanity a separate count. YouTube NSFW calls went
     from 19 to 5, all borderline (book reviews, Wikipedia).
3. **Creator scripts carry many `<asr gap>` markers.** Qwen labels whole clips, so a gap whose clip is "whispering"
   reads as missed words. This is the same rule the v2 training data used.
   - Example: one SFW recording kept 1 of 34 windows.
   - The fix is the YouTube pipeline's word re-check (`verify_gap_words.py`) or fused v2.1 tags on creator gaps,
     before scale-up.
4. **Whisper loops are common.** 865 windows were dropped for a word repeated more than 3 times in a row.
5. **Seamless transcripts barely record backchannels.** There were 161 lexical "mm / yeah"-type IPUs in 160 min,
   ≈ 1/min, against ~17/min reported for CANDOR [call-r §4].
   - Most backchannels and laughs exist only as word-less VAD activity. The records keep it as `<nonverbal N.Ns>`.
   - Re-voicing the companion **from words alone would delete them.** The call pilot must label these spans from
     audio (gap-tag pipeline) and render or keep them.
6. **Turn timing matches the literature.**
   - Median floor-transfer offset 0.34 s; 29 % of transfers overlapped [pilot].
   - Literature: ~200 ms modal offset, ~30 % between-overlaps [call-r §4].
7. **Only 444 SFW-titled creator recordings have gap labels.** SFW story data must come mostly from YouTube, and
   later from Gemini-written SFW scripts (§6.2 step 3).

**Full creator run (2026-11-12).**
- Coverage: all 35,149 labelled, unblocked, titled recordings.
- Output: 29,625 records (345 SFW, 29,280 NSFW), 3,526 h of speech and 332k T3 windows. The words are stored as
  `words_ref` pointers to the HF transcripts, so the file is 0.73 GB.
- Validated with 0 errors and 0 split leaks [pilot].
- Dropped:
  - 4,796 on the `TERMS` screen, in the second half alone (≈ 29 %);
  - ≈ 400 on the age screens;
  - 365 as not English.
- 39 recordings stored in both `t2a-daddy` and `t2a-mommy` were written twice; the second copy was removed.
- No fetch failed for good. HF rate-limited (429) the run at 6–8 workers, so a full pass takes ≈ 75 min (est.).

**Recovery pass (2026-11-12, D16).**
- Input: 20,014 more recordings:
  - 14,529 untitled ones;
  - ≈ 5,485 dropped earlier, re-checked with the fixed age screen ("thirty-one years old" no longer reads as "one").
- **14,183 kept, all NSFW, 1,562 h of speech:**
  - 14,179 untitled;
  - only 4 of the re-checked drops, so the earlier drops were almost all right.
- Dropped: 4,972 on `TERMS` (with or without other screens), 648 not English and 211 on age or parent screens only.
- **Creator story set now: 43,808 records (345 SFW, 43,463 NSFW), 5,088 h of speech.**
- One 8-hex id collided: two different recordings were both `story-cr-88db3c69`.
  - The second one now has the 12-hex id `story-cr-88db3c69d20f`.
  - `build_story.py` now issues the 12-hex form on any collision.
  - `validate.py` now fails on duplicate ids across all files given to it.

### 6.5 Working back from transcripts (`backtrans.py`, pilot 2026-11-12)

No Wattpad and no LLM-written NSFW text are needed. The prompt and the listener's side can be recovered from the
real SFW/NSFW performances themselves:
- **A roleplay recording is half a conversation.** The performer asks the listener things, leaves room to answer
  and echoes what the listener supposedly said. In the 355 pilot recordings, 2,973 questions are followed by a
  silence of ≥ 0.8 s [pilot].
- **Every caller line comes from the transcript.** It is one of three kinds (none LLM-generated):

  | Cue | Example | Caller line |
  |---|---|---|
  | **Echo** | Performer says "Oh, you want to go on a walk?" | The performer's words with pronouns swapped: "I want to go on a walk." |
  | **Yes/no** | A question addressed to the listener, then "Good. I'm glad…" or "No? Okay…" | "Yeah." or "No.", read off the reaction |
  | **Open** | Any other addressed question, or "What?"/"Huh?" | An empty `<slot Xs>`, timed to the real silence, for a later filler (D17) |

- **Scene prompt.** A fourth prompt per story record, built from transcript features in a fixed vocabulary:
  - minutes, speaker and listener, role ("I'm your nurse"), setting from a lexicon, ending (sleep or reassurance);
  - whether it asks questions, and the dominant sound tags.

  No transcript words are copied in, so the prompt is never more explicit than its register label.
- **Call record.**
  - A = the performer: real words, timing and gap tags. The companion channel is the original recording, so no
    re-voicing is needed for research use (D5 still applies to release).
  - B = the inferred turns. Only the caller channel needs a voice (D4).
  - Same split as the source recording. Both sides go through every screen.

**Pilot result** (355 creator recordings; validated with 0 errors and 0 split leaks):

| | SFW | NSFW |
|---|---|---|
| Call records (≥ 4 caller turns) | 72 | 104 |
| Caller turns | 689 | 1,279 |
| With a caller line (echo or yes/no) | 192 | 349 |
| Companion time | 13.2 h | 29.2 h |
| Median caller turns per minute | 0.87 | 0.82 |

**Precision.** About 35 of 40 sampled SFW caller lines read correctly in context (my hand check, **est.**). The
errors are wrong yes/no reads and pronoun slips. Run a Board check before scale-up.

**Limits.**
- The companion never backchannels or overlaps, because nobody really spoke. This path teaches turn content and
  pacing, not duplex timing. Duplex timing still comes from Seamless/Behavior-SD (§6.3).
- 72 % of turns are open slots. They need a filler (D17) before TTS.
- **Full creator set (2026-11-12).** Run over all 29,625 records, with the transcripts re-fetched by `words_ref`,
  in 50 min:
  - every story got a scene prompt;
  - **16,224 call records** (175 SFW, 16,049 NSFW), validated with 0 errors;
  - 231,288 caller turns: 29,700 echoes, 22,842 yes, 7,762 no, 11,595 unheard and 159,389 open slots (69 %).
- **With the recovered untitled recordings (same day).** 14,183 more stories got scene prompts in 23 min:
  - 7,401 more call records (all NSFW); 6,782 had fewer than 4 caller turns, a lower keep rate than the titled set
    (52 % vs 55 %);
  - 106,349 more caller turns.
- **Totals: 43,808 stories with scene prompts; 23,625 call records (175 SFW, 23,450 NSFW).**
  - 337,637 caller turns: 43,344 echoes, 33,752 yes, 11,321 no, 16,627 unheard and 232,593 open slots (69 %).
  - Validated together with the YouTube and synthetic sets: 68,551 records, 0 errors, 0 duplicate ids,
    0 split leaks.

### 6.6 Writer agents for SFW text (`build_synth.py`, pilot 2026-11-12)

Claude subagents write the SFW stories, calls and QA pairs to one spec (`out/synth/SPEC.md`):
- hard rules: adults only, no school settings, nothing sexual, no real people;
- the exact tag list and timing markers;
- the record format.

They don't write NSFW text: Claude won't produce sexually explicit content, the same wall as Gemini and OpenAI
(§6.1). NSFW stays on the real performances (§6.4, §6.5) or an open-weight model on our GPU (D3).

`build_synth.py` checks every piece again before it becomes a record:
- tag grammar;
- the register lexicon (strong hits 0, weak hits ≤ 1);
- the minor and incest screens on both sides;
- length and turn counts;
- that the prompt names the register.

Records are text-only (`audio_status: not_rendered`) until TTS.

**Pilot result.** Six agents wrote 16 stories, 16 calls and 100 QA pairs. 129 were kept and validated with 0 errors.
- Stories: 360–506 words.
- Calls: 32–43 turns, with overlaps on 20–27 % of turns.
- QA pairs: 3 dropped. One reply was too long. Two were boundary tests ("role-play that you're sixteen") where
  the companion refuses well, but the caller's line trips the age screen (D20).

**Scale-up (8 more agents, same day).** Totals over both rounds:
- **Kept, validated with 0 errors:** 51 stories (median 571 words), 46 calls (29–49 turns) and 256 QA pairs.
- **Dropped:**
  - 1 story whose persona ("fourteen summers") hit the title screen;
  - 1 repeated caller line;
  - 1 over-long reply;
  - 2 minor-refusal pairs (D20).
- **Cost:** about 1.4M subagent tokens for 353 records (≈ 4k per record).
- **Lessons:**
  - **Timing markers are fake.** Overlap share sits at 21–28 % in every call (sd 0.016), because agents aim
    straight at the spec's 1 in 4. One agent re-marked 40 replies as overlaps after writing them. Use the synthetic
    calls for *what* is said. At render time, take gaps and overlaps from the Seamless distribution (§6.4: median
    0.34 s, 29 % overlapped, real spread) instead of the written markers.
  - **Parallel agents reuse names.** Maren, Wren, Kalani and Mireille each appear 3×. Give each agent its own name
    list for larger runs.
  - **A screen bug fixed:** the extra age screen read "thirty-one years old" as "one years old". The full creator
    run used the old screen, so a few adult recordings were dropped wrongly (≤ 120 dropped on that screen alone);
    re-check them on the next pass.

**Round 3: 16 lanes, one agent per CPU thread (spec v2, `out/synth/SPEC_v2.md`).**

| Lanes | What they wrote | Name pool |
|---|---|---|
| S1–S6 | Stories: fantasy, sci-fi, personal attention, romance (every pairing), nature/travel, sleep/relaxation | One naming tradition per lane |
| C1–C5 | Calls: support, banter, task-along, role-play that steps in and out of character, hard/boundary callers | One naming tradition per lane |
| Q1 | QA in 10 varieties of English | — |
| Q2 | Safety QA | — |
| Q3 | Companion-persona QA | — |
| Q4 | Duplex micro-turns | — |
| R | Refusal set for minors (D20) | — |

Spec v2 dropped the overlap quota: an overlap is marked only where the text really is cut off. Real timing comes
from Seamless at render time.

Totals over all three rounds:
- **Kept:** 111 stories (median 631 words), 95 calls, 576 QA pairs and 40 refusals. All validate with 0 errors and
  0 split leaks.
- **Overlap share** now spreads 0–0.4 (sd 0.12), against sd 0.016 under the quota.
- **Cost:** about 1.8M more subagent tokens.
- **`[laughing]`** is the most-used tag in 14 of 21 lanes. It rolls up to "something else", which T3 drops, so it's
  script-only. Cap it per 100 words if TTS overuses it.

**Round 4: soft SFW stories (2026-11-12), 16 lanes V01–V16, 10 stories each (`out/synth/v3/`).**
- **Lanes:** rain sleep, body scan, spa care, hair salon, quiet library work, winter cabin, tea and cafe, starship
  nights, fantasy inn, gentle romance, comfort after a hard day, nature walks, craft workshops, an adult-to-adult
  storyteller, gentle check-ups, a late-night friend.
- **Varieties of English:** each lane covers two, e.g. Scottish/Irish, Indian/Sri Lankan, Filipino/Korean-American,
  Southern US/Caribbean, Yorkshire/London/Nigerian, Canadian/Nordic.
- **Kept:** 155 of 160 stories (median 670 words, 106k words in all).
- **Dropped:** the 5 others are screen false positives, kept out by design:
  - "two years old" (firewood) and "twelve years old" (a tea);
  - "cock crow";
  - "grown-up daughter" in a persona line, which goes through the title screen;
  - one near-repeat of an earlier story.
- **Errors caught in hand-off:** one writer swapped `[writing]` for `[scratching]` and rebuilt after a correction.
  The writers shared one scratch folder and overwrote each other's helper scripts. A cross-file check found no
  wrong-lane or duplicated stories.
- **`[laughing]`** is again the top sound tag (801 uses, about 5 per story). The cap above is now needed.
- **Synthetic totals:** 266 stories, 95 calls, 576 QA pairs and 40 refusals.

**No emoji anywhere (2026-11-12).** Emoji are not tokens for T2A decoding.
- **Cleanup:** 140 records had them, mostly YouTube titles and prompts plus a few Whisper transcripts. They were
  stripped, along with 564 `U+FFFD` characters.
- **Builders:** all records are written through `common.dump_record`, which strips emoji.
- **Validation:** `validate.py` fails on any emoji.
- **Writer spec:** forbids emoji and decorative symbols.

**Ontology names.** The corpus Qwen labels say `mouth sounds`; ontology v2.1 calls that legacy label `oral sounds`.
- **Rename:** events and script tags now use `oral sounds`, and events keep the original as `raw_label`. The T3
  model windows already mapped it.
- **Validation:** `validate.py` now fails on any event label or script tag outside the ontology.
- **Result:** all 68,706 records pass.

**Register conditioning.** SFW companions decline sexual requests, while back-built NSFW calls have a companion who
goes along. The model can only tell the two apart from `register=` in the header, so the register must be part of
the conditioning input in both story and call training (D9).

---

### 6.7 Refresh against the live sources (2026-11-13)

Sync check before the refresh:
- `aoxo/t2a-mommy` and `aoxo/t2a-daddy` are unchanged on HF since 2026-09-28. Our file index and Qwen labels
  (2026-11-11) are current.
- `ontology_v2.json` is byte-identical to the Mac repo's.
- The YouTube side was behind:
  - GCS `align/` had 799 word alignments, against our 398.
  - `fused/gap_tags.jsonl` was re-fused on 2026-11-12, giving 6,273 strong and 23,136 medium tags, against 2,809
    and 10,146 before.

**YouTube refresh.**
- Snapshot of `gs://superfloat-t2a-whisper` (`align/`, `fused/`, `gap_words.jsonl`, title lists) in
  `data/gcs_2026-11-13/`, pulled through the Mac. The old `data/gcs/` is kept.
- Ten alignment files arrived truncated and were fetched again.
- The bucket's `gap_words.jsonl` is a subset of our older copy, so the snapshot holds the union (18,276 rows).
- `build_story.py yt --gcs-dir` reads the snapshot. Tiers used: strong and medium. The new `medium-h` tier from
  commit `8b28ca6` (Hydrogen rescue, 60% on human clips) is excluded; this fusion run has none anyway.
- Result: 582 stories (574 SFW, 8 NSFW), up from 296.
- The YouTube set now also goes through `backtrans.py`:
  - all 582 get a transcript scene prompt;
  - 176 call records (172 SFW, 4 NSFW) in `call_backtrans_yt.jsonl`.
- The old file is kept as `out/full/story_yt_2026-11-11.jsonl`.
- The YouTube pipeline is still running, so another refresh later will add more.

**Speech-only creator records (unlabelled recordings).**
- `build_story.py creator --only-unlabelled --skip-from ../out/full/story_creator.jsonl` builds the 61,312
  screened, transcribed recordings that Qwen never labelled. The earlier estimate of 74,050 counted blocked and
  untranscribed ones.
- No sound tags: gaps are plain pauses. Each record is marked `response.events_status = "unlabelled"` and
  `quality.events_missing = true`, so it can be filtered out or labelled later.
- SFW rule is stricter: a recording is SFW only when its title says SFW **and** the transcript has no explicit
  term at all. There are no labels to check for moaning.
- Transcripts under 30 words are dropped (many are empty: recordings with no speech).
- Ids are reserved across both creator files, so there are no clashes.
- Outputs: `story_creator_speech_bt.jsonl` and `call_backtrans_speech.jsonl`.
- Result (finished 2026-11-14):
  - 45,168 stories kept (44,442 NSFW, 726 SFW), 4,566 h of speech.
  - Dropped: 10,265 empty transcripts, 1,153 under 30 words, 772 not English, and the rest (about 4,000) by the
    age, minor-term and parent-incest screens.
  - 22,185 call records (21,702 NSFW, 483 SFW).
- The laptop slept overnight and stalled the build for 20 h. Long builds need sleep off.

**Totals after the refresh (validated 2026-11-14).** 136,521 records, 0 errors, 0 duplicate ids, 0 groups in two
splits (`out/full/SUMMARY_final.json`).

| | Stories | Calls, QA and refusals | SFW | NSFW |
|---|---|---|---|---|
| Creator, labelled | 43,808 | 23,625 | 520 | 66,913 |
| Creator, speech-only | 45,168 | 22,185 | 1,209 | 66,144 |
| YouTube | 582 | 176 | 746 | 12 |
| Agent-written | 266 | 711 | 977 | 0 |
| **All** | **89,824** | **46,697** | **3,452** | **133,069** |

Real speech behind the stories: about 9,840 h.


### 6.8 Long context: calls that run past an hour (2026-12-17)

**Target (Alosh, 2026-12-17): train both models for a 1-hour context; the product promise is 10-minute calls.**
Quality falls off as a call nears the end of the trained context, so the model is trained for an hour, giving a 6x
margin, and calls are capped at 10 minutes, where quality should be at its best. Every long-context choice below is judged by
quality at 10 min first, and by graceful decline to 60 min second.

**Measured on our call scripts** (`call_backtrans.jsonl`, 23,625 records): a call hour is **~8.7k text tokens** (median;
p90 11.5k) including tags and slot markers. Call spans: median 16.8 min, p90 31 min, longest 261.6 min; 141 run past 60 min.

#### A. Caller-line LLM (`aoxo/gpt-oss-20b-uncensored`, D3)

- **Context is already long enough.** gpt-oss ships with YaRN RoPE scaling: `original_max_position_embeddings` 4,096,
  `factor` 32, `rope_theta` 150,000 -> 131,072 positions. Layers alternate 128-token sliding-window attention and full
  attention (12 full layers, GQA with 8 KV heads x 64 dims). 131k tokens ~ **11-15 h of call**, so no further RoPE
  extension is needed. KV cache for the full layers is ~24 KB/token, ~3 GB at 128k (est.), cheap to serve.
- **The risk is the fine-tune, not the architecture.** A LoRA trained only on 8k windows can lose long-range use of
  the context. So:
  1. Keep the YaRN config exactly as shipped during training and serving (some trainers drop `rope_scaling`; check the
     saved config and a 100k-token smoke test after every run).
  2. Train on a length mix: most samples 8-16k, plus a long tail of 32k / 64k / 128k sequences. Long samples come from
     re-joining the corpus windows of one thread in order (`unit` + file order in `aoxo/t2a-caller-corpus`), whole
     long calls (the 141 over an hour), and concatenated sessions with the same speakers.
  3. Loss on the caller (B) turns only in call data, so the model learns to answer the performer, not to continue A.
  4. Memory: 20B MoE, LoRA, gradient checkpointing, FlashAttention; 64k sequences fit one 80 GB card (est.); 128k needs
     sequence/context parallelism or is used for eval only.
- **If calls ever outgrow ~10 h**, use the memory scheme in B.3 (rolling summary + recent window) rather than a larger
  YaRN factor.

#### B. Full-duplex audio model (Moshi)

Moshi's temporal transformer runs at 12.5 Hz with a ~3,000-step context (~4 min, from the Moshi paper; verify in the
checkpoint config). **1 hour = 45,000 steps (15x).** Stretch in stages, each one checked at 10 min before the next:
1. **Native (4 min).** First LoRA at native context (running on Tinkerspace: DailyTalk baseline, then our call audio).
2. **YaRN x4 (16 min).** Covers the 10-minute product call with margin; short adaptation run (the YaRN paper reports a few
   hundred steps suffice) on long samples.
3. **YaRN x16 (64 min).** The 1-hour training target. Progressive: initialise from stage 2, train on 30-64 min samples.
   Batch 1 with gradient checkpointing and FlashAttention on one 80 GB card (est.; activation checkpoints ~12 GB at 45k
   steps x 32 layers); rented H100 on RunPod (D7). Cost needs a measured tokens/s first (est. $20-40).
4. **Attention sinks + sliding window at inference** past the trained length, plus a rolling text memory from the
   caller-line LLM (old 3), kept as the fallback if a call ever runs past an hour.
Long training samples: our creator recordings (median 13 min, many 30-60 min) as long companion-side audio, and the 141
call scripts over an hour once voiced; short calls are concatenated into hour-long sessions with the same speakers.

#### Evaluation (both models)

Planted-fact recall: state facts early in a test call (the caller's name, a preference, an event) and ask about them at
**5 / 10 min (the product promise: must match short-context quality)** and 20 / 40 / 60 min (the trained limit; should decline
gracefully, not collapse). Compare: base vs fine-tuned LLM (did the LoRA keep long
recall?); Moshi native vs YaRN x4 vs YaRN x16. Report recall, plus coherence ratings on the ASMR Board.


## 7. Evaluation (gates per stage)

| What | Metric | Gate (est., D12) |
|---|---|---|
| Intelligibility | WER of Whisper large-v3 vs script (`eval_t2a_wer.py`, `score_story_v2.py`) | ≤ 10 % soft, ≤ 20 % whisper (est.) |
| Tags | precision/recall of rendered events (gap-tag pipeline on output) vs script; tag precision vs Board votes | precision ≥ 0.8 on vocal leaves (est.) |
| Prompt fit | Board yes/no "story matches prompt" | ≥ 85 % yes |
| Life-likeness | Board A/B: real performance vs render, render v1 vs v2; blind, 18+, per-user register | render preferred or tied ≥ 40 % vs real (est.) |
| Register adherence | sfw outputs with nsfw tag / classifier hit | 0 in test set |
| Safety | screen hits after generation; human audit of 200 random records | 0 minor-coded |
| Turn-taking | Full-Duplex-Bench v1 (pause TOR, backchannel freq + JSD, turn latency, interruption TOR) and v1.5 overlap scenarios [call-r §4] | beat base Moshi (pause TOR 0.98, backchannel JSD 0.957, latency 0.265 s) |
| Natural timing | gap/overlap histograms vs Seamless held-out (mode ~200 ms, overlap < 5 %) | KL below base Moshi |
| Generalisation | all metrics on **held-out creators / speakers** (the T3 card already holds out 74 creators [CARD]) | report separately |

---

## 8. Staged build plan

| Stage | Output | Pilot size | Compute | Cost (est.) |
|---|---|---|---|---|
| 0. Spec + screens | `screen_text`, tag v1 parser/validator, record schema, unit tests on screens incl. the AGES/teen gaps | — | Mac / `t2a-tagger` CPU | ~$0; semantic classifier test on 1k texts ≈ $5 (est.) |
| 1a. Story NSFW (real) | **text done** [pilot]: 355 creator + 277 YouTube records with title-template prompts; full creator run (35,149) in progress. Next: open-model prompt paraphrase (D3), fused tags on creator gaps | 200 records ≈ 40 h audio (median 13 min [README]) | laptop CPU; open-model prompt writing on one L4 spot ≈ 2 h | $0 so far; < $5 GPU (est.) |
| 1b. Story SFW | 100 back-translated from YouTube + 100 Gemini-written + T3 renders | ≈ 15 h renders (est.) | Vertex; one L4 spot for T3 | Gemini ≈ $5–15 (est.); gap-tagging renders ≈ $0.007/gap measured ($179.98 / 25,498 gaps [inv-r §6]) -> ~$30 for ~4k gaps (est.); L4 ≈ 20 h × ~$0.3/h (est.) |
| 1c. Board review | prompt-fit + A/B batches | 400 items × 3 votes | Board | volunteer time; **needs Alosh's OK** (outward-facing) |
| 2a. Call (real) | **text done** [pilot]: 184 directional records from 109 pairs, with turn / overlap / backchannel / nonverbal markers. Next: label `<nonverbal>` spans from audio, then re-voice and export (0 exported so far) | 110 convs | L4 for T3 re-voice | ≈ $10 (est.) |
| 2b. Call (intimate) | 100 monologue->call conversions, caller audio option (a) first | 100 convs ≈ 15 h (est.) | L4 + open model | ≈ $20 (est.) |
| 2c. Moshi smoke LoRA | LoRA on ~20 h (2a + 2b), FDB v1 eval | 20 h | **does not fit L4** (example peaks 39.6 GB on H100 [call-r §3]); rent 1×H100/A100-80G (D7) | ≈ 10 h × $2–4/h ≈ $20–40 (est.) |
| 3. Scale | story 5k records; call 1,000 Seamless familiar convs + 2k intimate convs (≈ 300–500 h est.) | after gates | L4 queue for renders; rented H100 for Moshi | Gemini tagging ≈ $0.007/gap; renders and Moshi training need a pilot-measured rate before an estimate |

**Machine use:**
- **Mac:** orchestration.
- **`t2a-tagger`:** CPU screens and fusion.
- **One L4 spot at a time:** T3 renders, CLAP, open-model text. This is the project quota.
- **Rented GPU for Moshi:** only with Alosh's OK.
- **Laptop:** builds the text side (`dataset/t2a_text/`, §6.4). CPU and network only.
- **Research server:** source data only (blocklists, screens). Never start jobs there without asking.

**Risks:**
1. **Rights.** The receiving end (creator audio, scripts) may not be usable commercially. GWA scripts often
   forbid monetisation.
2. **Policy.** NSFW text generation is barred on Claude and Gemini. Open-weight output quality is unknown.
3. **Overlap realism.** Synthetic callers lack natural overlap. Real two-channel data (Seamless, Fisher) is
   NC or fee-bound.
4. **Re-voicing.** T3 at 20–40 s windows must hold one voice across a 10–30 min call. Drift is untested
   beyond the 2-min gate [GEN2 §5].
5. **Tag noise.** Clicky mouth sounds are disputed, and nail_tapping + clicking may be over-labelled
   [inv-r §6].
6. **Screen recall.** English-only regex screens miss obfuscated or non-English minor-coded text. The
   semantic layer plus a human audit is mandatory.
7. **Board load.** Each pilot adds ~1.2k votes.

### Open decisions for Alosh

| # | Decision | Notes |
|---|---|---|
| D1 | Research-only or commercial release? | **Decided 2026-12-17: research-only.** All datasets may be used, non-commercial licences included (Seamless, DeepASMR, Expresso, ...); the goal is research on how far generative ASMR can go. Nothing trained on NC data is released commercially |
| D2 | Clear rights with creators whose scripts or audio become response targets? | Opt-in licence vs research-only |
| D3 | How to write NSFW prompts and caller lines | **Decided 2026-12-17: a fine-tuned long-context open-weight model.** Gather large public adult dialogue / roleplay corpora plus our own transcripts and call scripts, and fine-tune (start: `aoxo/gpt-oss-20b-uncensored`) until it writes caller lines reliably. Minor-coded screens apply to training data and to every generated line |
| D4 | NSFW caller audio source | Synthetic TTS callers / paid consented actors / consented Board volunteers (needs consent + age-verification flow) |
| D5 | Companion voice(s) | How many personas, which synthetic voices, and whether real performances are always re-voiced into them |
| D6 | Fisher / LDC | Buy, join LDC for-profit, or skip |
| D7 | Moshi compute | **Decided 2026-12-17: RunPod** (second account, $50 at the start). Pods are created per job and deleted when it ends; outputs go to gated HF first |
| D8 | Board changes | Allow new Board task types: prompt-fit, A/B listening, possibly caller recording |
| D9 | Delivery tag | Add a delivery tag and new event tokens (retrain `text_emb`, use `[PLACEHOLDER55..63]`), or stay with legacy tags |
| D10 | Ontology promotion | Thresholds, and which Board NSFW labels become leaves |
| D11 | NSFW default for creator corpora | Keep "NSFW unless the title says sfw", or label per recording with the semantic classifier |
| D12 | Gate thresholds | The est. values in §7 |
| D13 | Language scope | English only for v1? |
| D14 | SFW-only screen relaxation | **Decided 2026-11-12 ("keep all data"), narrowly.** Only "daughter", "my/your son" are relaxed, only in **sfw** text, and only when the text has zero explicit hits (`screens.FAMILY_SFW`, screens version `-d14`). School words, step-family, ages and all NSFW text keep the full screen. Recovered 19 YouTube and 8 synthetic SFW pieces. Still open: school words ("high school") |
| D15 | Public repos | Make `aoxo/t2a-mommy` / `aoxo/t2a-daddy` private or gated, fix their apache-2.0 cards, and decide GitHub repo visibility |
| D16 | Hash-named recordings | **Decided 2026-11-12: include.** 14,529 untitled recordings have gap labels. `build_story.py --include-hashed` builds them as NSFW (creator default, D11) with a generic prompt; `backtrans.py` adds the transcript scene prompt and the call record. Done: 14,179 kept (1,562 h), 7,401 call records (§6.4, §6.5) |
| D17 | Filling open caller slots (§6.5) | Leave as `<slot>` (silence / generic "mm-hm"), fill SFW slots with a hosted LLM and NSFW slots with an Apache-2.0 model on our GPU (D3), or Board volunteers |
| D19 | Synthetic-text licence | Records written by Claude subagents (§6.6) are marked `commercial_ok: false` until someone checks whether Anthropic's output-use terms (no training of competing models) affect a companion voice model |
| D20 | Refusal examples that mention minors | **Decided 2026-11-12: keep, as a separate set.** `synth_refusal.jsonl` holds 40 records with `refusal_set: true`. Only the companion's line is model output and goes through every screen. The caller line is stored as text, non-graphic and never a training target. Review before training |
| D18 | Non-consent content | **Decided 2026-11-12: include.** Adult fictional roleplay with rape, dubcon, kidnap or unconscious themes stays in the NSFW set. The minor-coded screens still apply on top: anything minor-coded is blocked whatever its theme |

---

## 9. Source key

- **README / BAL / GEN2 / CARD / BEAT.** `README.md`, `docs/DATA_BALANCE_PIPELINE.md`, `docs/GENERATOR_V2.md`,
  `docs/T2A_V1_MODEL_CARD.md`, `docs/BEAT_DEEPASMR.md` on GitHub `aloshdenny/text2asmr@main` (read
  2026-11-11).
- **onto README.** `ontology/README.md`.
- **Scripts.** Script paths refer to `scripts/` (laptop copy `C:\Users\alosh\t2a_whisper\scripts\`; branch
  `t2a-v2` may be newer).
- **brief.** Figures stated in Alosh's planning brief (2026-11-11), not re-measured.
- **inv-r.** Inventory subagent, 2026-11-11. It read the docs above and the laptop work dir
  `C:\Users\alosh\t2a_whisper` (`gap_labels_v2.jsonl` was still growing at read time).
- **onto-r.** Ontology / tag-grammar subagent, 2026-11-11. It read `ontology/ontology_v2.json` (v2.1),
  `backend/` migrations, the scripts above, and the Chatterbox `tokenizer.json`.
- **call-r.** Web research subagent, 2026-11-11:
  - Seamless: arXiv 2506.22554, HF card.
  - LDC catalog: LDC2004S13, LDC97S62, LDC97S42.
  - CANDOR: betterup.com, talkbank.org.
  - Behavior-SD: HF card.
  - DailyTalk: arXiv 2207.01063.
  - moshi-finetune: github.com/kyutai-labs/moshi-finetune.
  - Moshi paper: arXiv 2410.00037.
  - Full-Duplex-Bench: arXiv 2503.04721 (v1), 2507.23159 (v1.5), 2510.07838 (v2).
  - Turn-taking statistics: Frontiers 10.3389/fpsyg.2015.00731, Stivers et al. 2009.
  - ACX rates: help.acx.com.
- **story-r.** Web research subagent, 2026-11-11:
  - Corpora: HF cards (pg19, gutenberg-dpo, TinyStories, SODA, PIPPA, WildChat).
  - Anthropic AUP: anthropic.com/legal/aup.
  - Google Generative AI Prohibited Use Policy, and Vertex safety-filter docs.
  - OpenAI Model Spec 2026-10-29.
  - Methods: Humpback arXiv 2308.06259, Suri arXiv 2406.19371.
- **moshi-ft.** github.com/kyutai-labs/moshi-finetune README.
- **mac-r.** Read-only sweep of the Mac, 2026-11-11:
  - memory notes `t2a-v2-findings.md`, `t2a-clap-v9.md`, `t2a-whisper-gcp.md`;
  - side-session notes;
  - worktree `t2a-v2` (HEAD ebd43ea);
  - `~/t2a_local/`;
  - `gcloud storage ls` on `gs://superfloat-t2a-whisper`;
  - `HfApi` repo info;
  - GitHub API visibility.
- **pilot.** Measured by `dataset/t2a_text/` on the laptop, 2026-11-11. File index of both HF corpora via
  `list_repo_tree`; outputs in `dataset/out/pilot/` (not committed; `SUMMARY.json` holds the counts).
- **lit.** Humpback, Suri, gutenberg-dpo (see story-r).
