import sys, re, glob, json
from multiprocessing import Pool
import pyarrow as pa, pyarrow.parquet as pq
BASES = sys.argv[1]; SRC = sys.argv[2]; OUT = sys.argv[3]
FAMILY = re.compile(r"\b(daughter|son|sister|brother|mom|mother|dad|daddy|father|sis|bro|aunt|uncle|niece|nephew|cousin|family|grows up|boy scout|scout|teen|girl next door|boy next door|puppy|nanny|step)", re.I)
def norm(s): return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
entries = []
for line in open(BASES):
    for e in line.strip().split("§"):
        if not e: continue
        a, c, b, n = e.split("|"); entries.append((a, c, b, int(n)))
by = {}
for a, c, b, n in entries:
    if FAMILY.search(b): continue
    k = norm(b); by.setdefault(k, {"author": a, "cats": set(), "n": 0, "base": b}); by[k]["cats"].add(c); by[k]["n"] = max(by[k]["n"], n)
SUFFIX = re.compile(r"^(.*?)(?:\s*[-:]?\s*(?:ch\.?|chapter|pt\.?|part)\s*\d+.*)?$", re.I)
def scan(f):
    t = pq.read_table(f).column("conversations").to_pylist(); hits = []
    for conv in t:
        if len(conv) < 2: continue
        meta = conv[0]["value"]
        mt = re.search(r"Title:\s*([^\n]+)", meta); mc = re.search(r"Category:\s*([^\n]+)", meta)
        if not mt: continue
        title = mt.group(1).strip(); cat = mc.group(1).strip() if mc else ""
        base = norm(SUFFIX.match(title).group(1))
        e = by.get(base) or by.get(norm(title))
        if e and cat in e["cats"] and not FAMILY.search(title):
            hits.append({"key": norm(e["base"]), "author": e["author"], "title": title, "cat": cat, "conv": conv})
    return hits
if __name__ == "__main__":
    files = sorted(glob.glob(f"{SRC}/data/*.parquet"))
    with Pool(12) as p: res = [h for r in p.imap_unordered(scan, files) for h in r]
    from collections import defaultdict
    g = defaultdict(list)
    for h in res: g[h["key"]].append(h)
    keep, amb = [], []
    for k, hs in g.items():
        ttl = {h["title"] for h in hs}
        if len(hs) > max(by[k]["n"], 1) + 1 or (by[k]["n"] == 1 and len(ttl) > 1): amb.append((k, len(hs))); continue
        keep += hs
    conv = [h["conv"] for h in keep]
    pq.write_table(pa.table({"conversations": conv, "author": [h["author"] for h in keep]}), OUT)
    from collections import Counter
    print("BASES", len(by), "HIT_KEYS", len(g), "AMBIG", len(amb), "KEPT", len(keep))
    print("BY_AUTHOR", json.dumps(Counter(h["author"] for h in keep)))
    print("AMBIG_SAMPLE", amb[:15])
