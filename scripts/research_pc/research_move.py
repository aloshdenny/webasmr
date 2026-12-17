"""Research PC -> aoxo/t2a-research-pc, then free D:.
Folders with <= PACK_MIN files upload file by file (hardlink staging); folders with thousands of small clips go up as ~1 GB
tar shards plus an index, one folder at a time (D: has little free space). Every shard / file is hash-checked against the
Hub before its originals are deleted; KEEP paths stay on disk. Credentials, venvs/caches and content-screened files are
never staged or deleted."""
import hashlib, json, os, shutil, sys, tarfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from upload_screen import excluded
os.environ.setdefault("HF_ENDPOINT", "http://127.0.0.1:18080"); os.environ.setdefault("HF_TOKEN", "relay-adds-auth")
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
from huggingface_hub import HfApi
SRC, STAGE, PACK, R = r"D:\t2a", r"D:\t2a_stage", r"D:\t2a_pack", "aoxo/t2a-research-pc"
SKIP_DIRS = {"venv", "venv-vox", "cache", "hf", "python", "tmp", "gkey", "hf_move", ".cache", "caller_corpus"}  # caller_corpus: live job, own HF repo
SKIP_FILES = {"sa_key.json"}
KEEP = ("exp_fp/gold/", "chapterbench/", "code/", "bin/", "text2asmr/", "vox-profile-release/")
PACK_MIN, SHARD = 0, 1 << 30   # every folder as ~1 GB tar shards: 1 commit/shard (file-by-file hit HF's 128 commits/h)
log = open(os.path.join(SRC, "hf_move", "move.log"), "a", buffering=1)
def say(*a): print(time.strftime("%F %T"), *a, file=log, flush=True)
def L(p): return p if p.startswith("\\\\?\\") else "\\\\?\\" + os.path.abspath(p)
api = HfApi()

def files_of(top):
    out = []
    for r, ds, fs in os.walk(L(os.path.join(SRC, top))):
        for f in fs:
            rel = os.path.relpath(os.path.join(r, f), L(SRC)).replace("\\", "/")
            if f in SKIP_FILES or rel.endswith(".pyc") or excluded(rel): continue
            out.append(rel)
    return sorted(out)

def hub_index():
    return {f.path: f for f in api.list_repo_tree(R, repo_type="dataset", recursive=True) if hasattr(f, "size")}

def same(path, h):
    if os.path.getsize(path) != h.size: return False
    if h.lfs:
        s = hashlib.sha256()
        with open(path, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 20), b""): s.update(b)
        return s.hexdigest() == h.lfs.sha256
    d = open(path, "rb").read(); return hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest() == h.blob_id

def drop_originals(rels):
    freed = 0
    for rel in rels:
        if rel.startswith(KEEP): continue
        p = L(os.path.join(SRC, *rel.split("/")))
        try: freed += os.path.getsize(p); os.remove(p)
        except FileNotFoundError: pass
    return freed

tops = sorted(d for d in os.listdir(SRC) if os.path.isdir(os.path.join(SRC, d)) and d not in SKIP_DIRS)
plan = {t: files_of(t) for t in tops}
root_files = [f for f in os.listdir(SRC) if os.path.isfile(os.path.join(SRC, f)) and f not in SKIP_FILES and not excluded(f)]
packed = [t for t in tops if len(plan[t]) > PACK_MIN]; loose = [t for t in tops if t not in packed]
say("PLAN loose", len(loose), "folders", sum(len(plan[t]) for t in loose), "files; packed", packed)
total_freed = 0

# A. loose folders + root files, file by file
if not os.path.exists(os.path.join(SRC, "hf_move", "A_done")):
    longmap = {}
    def staged_rel(rel):
        if len(os.path.join(STAGE, rel)) < 230: return rel
        d, f = rel.rsplit("/", 1) if "/" in rel else ("", rel)
        short = "_long/" + hashlib.sha1(rel.encode()).hexdigest()[:20] + os.path.splitext(f)[1]
        return (d + "/" + short) if d and len(os.path.join(STAGE, d, short)) < 230 else short
    shutil.rmtree(STAGE, ignore_errors=True)
    rels = root_files + [r for t in loose for r in plan[t]]
    for rel in rels:
        srel = staged_rel(rel)
        if srel != rel: longmap[srel] = rel
        dst = os.path.join(STAGE, *srel.split("/")); os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.link(L(os.path.join(SRC, *rel.split("/"))), dst)
    with open(os.path.join(STAGE, "_long_names.jsonl"), "w", encoding="utf-8") as fh:
        for k, v in sorted(longmap.items()): fh.write(json.dumps({"hub_path": k, "original_path": v}, ensure_ascii=False) + "\n")
    say("A STAGED", len(rels), "files; long names", len(longmap))
    api.upload_large_folder(repo_id=R, repo_type="dataset", folder_path=STAGE, num_workers=4)
    hub = hub_index(); good, bad = [], 0
    for r, ds, fs in os.walk(STAGE):
        if ".cache" in r: continue
        for f in fs:
            p = os.path.join(r, f); srel = os.path.relpath(p, STAGE).replace("\\", "/")
            h = hub.get(srel)
            if h is not None and same(p, h): good.append(longmap.get(srel, srel))
            else: bad += 1; say("A NOT VERIFIED", srel)
    if bad == 0:
        fr = drop_originals([g for g in good if g != "_long_names.jsonl"]); total_freed += fr
        shutil.rmtree(STAGE, ignore_errors=True); open(os.path.join(SRC, "hf_move", "A_done"), "w").close()
        say(f"A DONE verified {len(good)} files, freed {fr/1e9:.1f} GB")
    else: say("A STOPPED: unverified files, nothing deleted from loose folders", bad)

# B. packed folders: one ~1 GB shard at a time (pack, upload, verify, delete its originals, delete the shard)
for t in packed:
    mark = os.path.join(SRC, "hf_move", f"B_done_{t}")
    if os.path.exists(mark): continue
    shards, cur, size = [], [], 0
    for rel in plan[t]:
        sz = os.path.getsize(L(os.path.join(SRC, *rel.split("/"))))
        if cur and size + sz > SHARD: shards.append(cur); cur, size = [], 0
        cur.append(rel); size += sz
    if cur: shards.append(cur)
    os.makedirs(PACK, exist_ok=True); all_ok = True; fr_t = 0
    idx = [{"file": rel, "shard": f"{t}_{i:03d}.tar"} for i, m in enumerate(shards) for rel in m]
    ip = os.path.join(PACK, "index.jsonl")
    with open(ip, "w", encoding="utf-8") as fh:
        for x in idx: fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    api.upload_file(path_or_fileobj=ip, path_in_repo=f"packed/{t}/index.jsonl", repo_id=R, repo_type="dataset", commit_message=f"{t} index")
    for i, members in enumerate(shards):
        name = f"{t}_{i:03d}.tar"; hp = f"packed/{t}/{name}"; sp = os.path.join(PACK, name)
        with tarfile.open(sp, "w") as tf:
            for rel in members: tf.add(L(os.path.join(SRC, *rel.split("/"))), arcname=rel)
        for attempt in range(4):
            try:
                api.upload_file(path_or_fileobj=sp, path_in_repo=hp, repo_id=R, repo_type="dataset", commit_message=f"{t} shard {i}"); break
            except Exception as e: say("B upload retry", hp, str(e)[:150]); time.sleep(60)
        h = next(iter(api.get_paths_info(R, [hp], repo_type="dataset")), None)
        if h is not None and same(sp, h): fr_t += drop_originals(members)
        else: all_ok = False; say("B NOT VERIFIED", hp, "- its originals kept")
        os.remove(sp)
    total_freed += fr_t
    if all_ok: open(mark, "w").close()
    say(f"B DONE {t}: {len(shards)} shards, freed {fr_t/1e9:.1f} GB", "" if all_ok else "(some shards unverified)")

for r, ds, fs in os.walk(L(SRC), topdown=False):
    if os.path.normcase(r) != os.path.normcase(L(SRC)) and not os.listdir(r): os.rmdir(r)
say(f"MOVE_DONE freed {total_freed/1e9:.1f} GB this run")
