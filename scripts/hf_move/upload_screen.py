"""Which files under a folder must never be uploaded: minor-coded titles (content_filter.blocked_title on every path part)
or audio cut from a blocked recording (blocked_recordings.txt / blocked_uids.txt / blocked_speech_uids.txt, "yt:<id>")."""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from content_filter import blocked_title
H = os.path.dirname(os.path.abspath(__file__))
def _lines(n):
    p = os.path.join(H, n)
    return [l.strip() for l in open(p, encoding="utf-8", errors="ignore") if l.strip()] if os.path.exists(p) else []
REC = set(); YT = set()
for l in _lines("blocked_recordings.txt"):
    (YT.add(l[3:]) if l.startswith("yt:") else REC.add(l.lower()))
for l in _lines("blocked_uids.txt") + _lines("blocked_speech_uids.txt"):
    if l.startswith("yt:"): YT.add(l.split(":")[1])
    else: REC.add(re.sub(r"_\d+$", "", l).lower())
YTID = re.compile(r"(?<![A-Za-z0-9_-])[A-Za-z0-9_-]{11}(?![A-Za-z0-9_-])")
def excluded(rel: str) -> str | None:
    rel = rel.replace("\\", "/"); parts = rel.split("/")
    for p in parts:
        if blocked_title(p): return "title"
    low = rel.lower()
    for i in range(1, len(parts)):                       # creator/file.m4a anywhere in the path
        if "/".join(parts[i - 1:i + 1]).split(".m4a")[0] + ".m4a" in REC: return "recording"
    name = parts[-1].lower()
    if ".m4a" in name:                                   # pool clip names: creator_title.m4a_<offset>.mp3
        stem = name.split(".m4a")[0] + ".m4a"
        for k in [m.start() for m in re.finditer("_", stem)]:
            if stem[:k] + "/" + stem[k + 1:] in REC: return "recording"
    for y in YTID.findall(parts[-1]):
        if y in YT: return "youtube"
    return None
if __name__ == "__main__":
    root = sys.argv[1]; skip = tuple(sys.argv[2:]); n = 0
    for r, ds, fs in os.walk(root):
        relr = os.path.relpath(r, root).replace("\\", "/")
        if relr.startswith(skip): ds[:] = []; continue
        for f in fs:
            rel = (f if relr == "." else relr + "/" + f); why = excluded(rel)
            if why: print(why + "\t" + rel); n += 1
    print("EXCLUDED", n, file=sys.stderr)
