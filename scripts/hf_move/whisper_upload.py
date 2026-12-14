import os
from huggingface_hub import HfApi
api = HfApi(); R = "aoxo/t2a-whisper-yt"
api.create_repo(R, repo_type="dataset", private=False, exist_ok=True)
api.update_repo_settings(R, repo_type="dataset", gated="manual")
card = """---
license: other
extra_gated_prompt: "Research access only. Access is granted manually by the Text2ASMR team."
---
# t2a-whisper-yt

Whispered-ASMR audio collected from public YouTube videos (799 videos, 341 channels; picked by whisper-related search
queries, see `candidates.jsonl` for each video's id, title and channel) and everything derived from it for Text2ASMR research:

- `audio/` original audio as downloaded (m4a, named by YouTube video id)
- `screened*.jsonl`, `voiced*.jsonl` voicing screen (kept videos with <= 25% voiced speech)
- `align/`, `align_vm/` word-level transcripts and alignments (mlx-whisper / faster-whisper)
- `gap_*` labels for the non-speech gaps between words (Gemini, CLAP, word check), `fused/` fused tiers
- `data/`, `data_laptop/` training windows (tensor shards), `windows.jsonl`
- `fin/` merged final lists, `board_batch/` clips sent to the ASMR Board labelling site

The audio belongs to its creators; this copy is kept as the single source for our own research machines and is not
licensed for redistribution. Creators who want their videos removed can open a discussion on this repo.
"""
api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=R, repo_type="dataset", commit_message="README")
api.upload_large_folder(repo_id=R, repo_type="dataset", folder_path=os.path.expanduser("~/t2a_local/whisper"),
                        ignore_patterns=["fw_turbo/**", "pod.json", ".cache/**"], num_workers=6)
print("WHISPER_UPLOAD_DONE", flush=True)
