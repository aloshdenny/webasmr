"""Delete local files only after the Hub copy is proven identical (sha256 for LFS/xet files, git blob sha1 otherwise)."""
import hashlib, os, sys, fnmatch
from huggingface_hub import HfApi
repo, folder, prefix = sys.argv[1], os.path.expanduser(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else ""
ignore = [p for p in os.environ.get("IGNORE", "").split(",") if p]
api = HfApi(); hub = {}
for f in api.list_repo_tree(repo, repo_type="dataset", recursive=True):
    if hasattr(f, "size"): hub[f.path] = f
ok = bad = missing = 0; freed = 0
for root, dirs, files in os.walk(folder):
    if "/.cache" in root + "/" or root.endswith("/.cache"): continue
    for n in files:
        p = os.path.join(root, n); rel = os.path.relpath(p, folder)
        if n == ".DS_Store" or any(fnmatch.fnmatch(rel, g) for g in ignore): continue
        h = hub.get(prefix + rel)
        if h is None: missing += 1; print("MISSING", rel); continue
        data_ok = False
        if h.lfs:
            s = hashlib.sha256()
            with open(p, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 20), b""): s.update(b)
            data_ok = s.hexdigest() == h.lfs.sha256
        else:
            d = open(p, "rb").read(); data_ok = hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest() == h.blob_id
        if data_ok and os.path.getsize(p) == h.size:
            freed += h.size; os.remove(p); ok += 1
        else: bad += 1; print("MISMATCH", rel)
for root, dirs, files in os.walk(folder, topdown=False):
    if not os.listdir(root) and root != folder: os.rmdir(root)
print(f"VERIFIED_DELETED {ok} files {freed/1e9:.1f} GB; mismatched {bad}; not on hub {missing}", flush=True)
