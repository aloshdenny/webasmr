# dataset/ - text side of the T2A story + call dataset

Builds the records described in `docs/DATASET_PLAN.md` §4 from sources that already exist. It needs no credentials,
makes no Gemini or GPU calls, and uploads nothing.

| Script | Builds |
|---|---|
| `t2a_text/build_story.py creator` | Story records from `aoxo/t2a-mommy` + `aoxo/t2a-daddy`: titled recordings with Qwen gap labels. The prompts come from the title, the response is the real performance |
| `t2a_text/build_story.py yt` | Story records from the YouTube whisper set, using fused v2.1 leaf tags |
| `t2a_text/build_call.py` | Call records from the Seamless pairs. There are two per pair, one per direction (A = companion, B = caller) |
| `t2a_text/backtrans.py` | Works back from story records with embedded words. It adds a transcript-derived scene prompt and builds call records: A = the performer, B = the listener turns inferred from echoes, yes/no reactions and open slots (no LLM) |
| `t2a_text/validate.py` | Schema rules and an independent re-screen of every text |

## Inputs

All inputs go under `dataset/data/`, which is not committed:

| Path | Contents | Source |
|---|---|---|
| `index/t2a-{mommy,daddy}_files.jsonl` | File lists | `HfApi().list_repo_tree(..., recursive=True)` |
| `labels/t2a-*/labels/qwen3omni*.jsonl` | Qwen gap labels | The HF corpora |
| `screens/` | `blocked_recordings.txt`, `transcript_screen_v3.jsonl` | `D:\t2a\fused\` on the research server |
| `gcs/` | `align/`, `fused/`, `seamless/`, `pilot_pairs.json`, `gap_words.jsonl`, title jsonls | `gs://superfloat-t2a-whisper` |
| `ontology/` | `ontology_v2.json`, `leaf_signatures.json` | `ontology/` |

The screens are reused, not copied: `common.py` imports `scripts/content_filter.py` and
`scripts/screen_transcripts.py` from the repo root, or from `T2A_PROJECT`.

## Run

```
cd dataset/t2a_text
python build_story.py yt --out ../out/pilot/story_yt.jsonl
# full YouTube set from a dated GCS snapshot (data/gcs_<date>: align/, fused/, gap_words.jsonl, title lists)
python build_story.py yt --gcs-dir ../data/gcs_2026-11-13 --out ../out/full/story_yt.jsonl
python backtrans.py ../out/full/story_yt.jsonl --stories-out ../out/full/story_yt_bt.jsonl --calls-out ../out/full/call_backtrans_yt.jsonl
python build_story.py creator --sfw 200 --nsfw 200 --out ../out/pilot/story_creator.jsonl
python build_story.py creator --all --include-hashed --no-embed-words --no-keep-json --resume --workers 6 --out ../out/full/story_creator.jsonl
python build_call.py --out ../out/pilot/call_seamless.jsonl
python backtrans.py ../out/pilot/story_creator.jsonl --stories-out ../out/pilot/story_creator_bt.jsonl --calls-out ../out/pilot/call_backtrans.jsonl
python backtrans.py ../out/full/story_creator.jsonl --stories-out ../out/full/story_creator_bt.jsonl --calls-out ../out/full/call_backtrans.jsonl --workers 6 --resume
# speech-only: recordings Qwen never labelled (no sound tags; gaps are plain pauses; events_status=unlabelled)
python build_story.py creator --all --only-unlabelled --include-hashed --no-embed-words --no-keep-json --resume --workers 6 --skip-from ../out/full/story_creator.jsonl --out ../out/full/story_creator_speech.jsonl
python backtrans.py ../out/full/story_creator_speech.jsonl --stories-out ../out/full/story_creator_speech_bt.jsonl --calls-out ../out/full/call_backtrans_speech.jsonl --workers 6 --resume
python build_synth.py ../out/synth/*.jsonl ../out/synth/v2/*.jsonl ../out/synth/v3/*.jsonl --out-dir ../out/synth/records
python validate.py ../out/full/story_creator_bt.jsonl ../out/full/call_backtrans.jsonl ../out/full/story_creator_speech_bt.jsonl ../out/full/call_backtrans_speech.jsonl ../out/full/story_yt_bt.jsonl ../out/full/call_backtrans_yt.jsonl ../out/synth/records/synth_*.jsonl --summary ../out/full/SUMMARY_final.json
```
