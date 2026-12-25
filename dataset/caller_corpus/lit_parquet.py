"""Consented stories -> src/lit_consent/*.parquet for build_chat's litconsent source.
saved: lit_html.py rows (tags go into the meta block, so the builder's screens read them). dump: exact slugs of consented authors found in the dump."""
import sys, re, csv, glob, gzip, json
from multiprocessing import Pool
import pyarrow as pa, pyarrow.parquet as pq
def slug(t): return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", re.sub(r"['’.]", "", t.lower()))).strip("-")
def scan(a):
    f, want = a; o = []
    for c in pq.read_table(f).column("conversations").to_pylist():
        if len(c) < 2: continue
        m = re.search(r"Title:\s*([^\n]+)", c[0]["value"]); k = re.search(r"Category:\s*([^\n]+)", c[0]["value"])
        w = want.get(slug(m.group(1))) if m else None
        if w and k and k.group(1).strip() == w[1]: o.append((c, w[0]))
    return o
def write(rows, out):
    n = max(1, len(rows) // 300 + 1)  # several files so the builder runs them in parallel
    for i in range(n):
        r = rows[i::n]
        if r: pq.write_table(pa.table({"conversations": [x[0] for x in r], "author": [x[1] for x in r]}), f"{out}-{i:02d}.parquet")
    print(out, len(rows), "files", n)
if __name__ == "__main__":
    mode, inp, out = sys.argv[1:4]
    if mode == "saved":
        rows = [json.loads(l) for l in gzip.open(inp, "rt")]
        write([([{"from": "human", "value": f"Title: {r['title']}\nCategory: {r['cat']}\nTags: {', '.join(r['tags'])}\nDescription: {r['blurb']}"}, {"from": "gpt", "value": r["story"]}], r["author"]) for r in rows], out)
    else:
        want = {r["url"].split("/s/")[1]: (r["author"], r["category"]) for r in csv.DictReader(open(inp)) if r["in_dump"] == "1"}
        with Pool(16) as p: write([x for o in p.imap_unordered(scan, [(f, want) for f in sorted(glob.glob(sys.argv[4] + "/data/*.parquet"))]) for x in o], out)
