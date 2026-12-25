# WebASMR

A framework for **two-person conversational ASMR**: a companion and a caller, talking and whispering to each other, with
real pauses, overlaps, breaths and mouth sounds. It builds on the text-to-ASMR (T2A) models trained in this project.

Formerly `text2asmr`. The full history of the data, labelling and model work is in
[docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md).

> **Preview.** The call format, timing, mixing and voice-control parsing are tested. Turns are rendered one at a time
> from a written script; live, full-duplex calls are still research.

## Models

[`text2asmr-uncensored`](https://huggingface.co/datasets/aoxo/text2asmr-uncensored) → [`asmr-m0`](https://huggingface.co/aoxo/asmr-m0) → **[`asmr-m1-preview`](https://huggingface.co/aoxo/asmr-m1-preview)**

| repo | what it is |
|---|---|
| `aoxo/text2asmr-uncensored` | The first dataset, from the original paper |
| `aoxo/asmr-m0` | First generation of voice models |
| **`aoxo/asmr-m1-preview`** | **Latest.** Script with inline tags to ASMR speech, in the voice of a short reference clip |
| [`aoxo/t2a-clap`](https://huggingface.co/aoxo/t2a-clap) | The tagger: hears ASMR sounds (whispering, breathing, tapping...), labels data and checks output. Updated in place |

Access is gated and approved by hand.

What changed from asmr-m0 (6 short lines, 3 takes each; [Chatterbox](https://huggingface.co/ResembleAI/chatterbox)'s own decoder):

| | asmr-m0 | asmr-m1-preview |
|---|---|---|
| last word spoken in full | 10/18 | **18/18** |
| stray sound before the first word | 9/18 | **1/18** |
| word error rate, short lines | 0.092 | **0.039** |
| word error rate, ~30 s passages (20 takes) | 0.050 | **0.015** |

On a 60-second story the two are about level (word error rate 0.035 and 0.017 before, 0.035 and 0.026 now).

## Write a call

```text
A: Hey... [pause 1.0s] you made it. How was your day?
B: <gap 0.6s> Long. I'm so tired.
A: <overlap 0.3s> Mm, I know. [breathing] Close your eyes for me...
B: <slot 2.0s>
```

- `A` is the companion, `B` the caller.
- `<gap Xs>` waits before a turn, and `<overlap Xs>` starts it before the other person has finished.
- `<slot Xs>` leaves silence for a live caller.
- `[pause 1.0s]`, `[breathing]`, `[oral sounds]` and `[moaning]` are performed by the voice model.

## Render it

```bash
pip install chatterbox-tts peft huggingface_hub soundfile scipy librosa faster-whisper noisereduce deepfilternet   # and ffmpeg
hf auth login                                          # after your access request is approved
python -m webasmr examples/goodnight.txt --check      # list the turns, no model needed
python -m webasmr examples/goodnight.txt --voice-a companion.wav --voice-b caller.wav --out call.wav
```

Reference clips are 6-12 s of clean speech. A GPU is strongly recommended.

From Python, a voice is any function from text to 24 kHz audio, so other engines plug in:

```python
from webasmr.call import render
audio, turns = render(script, {"A": my_voice, "B": other_voice})   # audio: [samples, 2]
```

## Repository

```
webasmr/                call format, timing, stereo mix, voice control, voice model
examples/               call scripts
scripts/                training, labelling, evaluation and long-form generation (generate_t2a_v1.py)
dataset/                builders for call and story text
ontology/, text2asmr/   the ASMR sound ontology and the original T2A package
frontend/, backend/     the ASMR Board, where people label clips
docs/                   research log, generator design, voice-control format, paper
```

## Responsible use

- **Adults only.** Parts of the training audio are intimate. Minor-coded material is screened out of training data and generated lines.
- **Voices need consent.** Only use a reference clip of a voice you have permission to use. Do not imitate real people.
- **Generated audio is watermarked** (Chatterbox's Perth watermark). Say that it is AI-generated when you share it.

## Paper

The original T2A framework (BERT text encoder, FiLM-conditioned U-Net, DDPM) is described in
[docs/T2A_NSCTC2024.pdf](docs/T2A_NSCTC2024.pdf):

> Alosh Denny, Anish S, M. Sudheep Elayidom. *T2A: A Novel Text2ASMR Framework for Generating Autonomous Sensory
> Meridian Response Audio.* Proceedings of the National Student Conference on Trends in Computing (NSCTC 2024),
> Edition 1, ISBN 978-81-955934-2-2. School of Engineering, Cochin University of Science and Technology.

---

## License

The code in this repository is released under the [MIT License](LICENSE). That covers the code and documentation
written for this project, not these:

- **`docs/T2A_NSCTC2024.pdf`**: the paper. Copyright stays with its authors and the proceedings.
- **`inference/refs/*.flac`**: short reference voice clips from creators' recordings, included only so the inference
  scripts run. They are not licensed for reuse.
- **Audio corpora, labels and model weights**: they live on Hugging Face, not here, and each carries its own terms.
  The source audio belongs to its creators, and some sources are non-commercial (for example the Expresso voices used
  in "Real or AI?" are CC BY-NC 4.0).
