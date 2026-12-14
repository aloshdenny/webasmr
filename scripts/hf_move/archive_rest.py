import os
from huggingface_hub import HfApi
api = HfApi(); R = "aoxo/t2a-mac-local"
api.create_repo(R, repo_type="dataset", private=False, exist_ok=True)
api.update_repo_settings(R, repo_type="dataset", gated="manual")
card = """---
license: other
extra_gated_prompt: "Research access only. Access is granted manually by the Text2ASMR team."
---
# t2a-mac-local

Everything Text2ASMR kept on the Mac's `~/t2a_local` (except the whisper set, which is in `aoxo/t2a-whisper-yt`, and live
acquisition folders), moved here so every machine pulls from one place: vocal-map outputs, ChapterBench test/train clips
(`chapter_test/`; chapterbench.jsonl is a held-out test set and must never be used for training), whisper batches,
call pilot, adapters, LeafBench checkpoints, Freesound/Kaggle pulls, listening checks and evaluation outputs.
Third-party audio in here belongs to its creators and is not licensed for redistribution; ask for removal via a discussion.
"""
api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=R, repo_type="dataset", commit_message="README")
api.upload_large_folder(repo_id=R, repo_type="dataset", folder_path=os.path.expanduser("~/t2a_local"),
                        ignore_patterns=os.environ["IGNORE"].split(","), num_workers=6)
print("ARCHIVE_UPLOAD_DONE", flush=True)
