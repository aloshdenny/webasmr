"""Saved Literotica pages (<slug>__page-NN.html, from consent/save_literotica_pages.py) -> one jsonl.gz row per story.
Drops stories whose own tags fail the family/minor/non-consent screen, and stories with missing pages."""
import sys, re, os, glob, gzip, json, html as H
from collections import defaultdict, Counter
from multiprocessing import Pool
import lxml.html
SRC, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lit_tags import BADTAG
def text(el):
    for br in el.iter("br"): br.tail = "\n" + (br.tail or "")
    for p in el.iter("p", "div", "blockquote", "li"): p.tail = "\n\n" + (p.tail or "")
    for bad in el.xpath(".//a[contains(@class,'_report_block')]|.//script|.//style"): bad.drop_tree()
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t\xa0]+", " ", el.text_content())).strip()
def story(item):
    slug, files = item
    try:
        files = sorted(files); T = [lxml.html.fromstring(open(f, encoding="utf-8").read()) for f in files]
        nums = [int(re.search(r"page-(\d+)", f).group(1)) for f in files]
        pages = max([1] + [int(m) for m in re.findall(r"[?&]page=(\d+)", " ".join(T[0].xpath("//a/@href")))])
        if nums != list(range(1, pages + 1)): return ("missing_pages", slug, f"{len(nums)}/{pages}")
        art = {}
        for s in T[0].xpath("//script[@type='application/ld+json']/text()"):
            d = json.loads(s)
            if isinstance(d, dict) and d.get("@type") == "Article": art = d
        body = [t.xpath("//*[@itemprop='articleBody']") for t in T]
        if not all(body): return ("no_body", slug, "")
        tags = [H.unescape(k) for k in art.get("keywords", [])]; full = T[0].findtext(".//title") or ""
        cat = (re.search(r" - ([^-]+(?:-[^-]+)?) - Literotica\.com", full) or [None, ""])[1]
        if re.search(r"Taboo|Incest|NonConsent|Reluctance|Celebrit|Fan Fiction", cat): return ("bad_category", slug, cat)
        hit = [t for t in tags if BADTAG.search(t)]
        if hit: return ("bad_tag", slug, ",".join(hit))
        return ("ok", slug, {"slug": slug, "title": H.unescape(art.get("headline", slug)), "cat": cat, "tags": tags, "blurb": H.unescape(art.get("description") or ""),
                "author": (art.get("author") or {}).get("name", ""), "story": "\n\n".join(text(b[0]) for b in body)})
    except Exception as e: return ("error", slug, repr(e)[:120])
if __name__ == "__main__":
    g = defaultdict(list)
    for f in glob.glob(os.path.join(SRC, "*__page-*.html")): g[os.path.basename(f).split("__page-")[0]].append(f)
    with Pool(5) as p: res = p.map(story, g.items(), chunksize=8)
    with gzip.open(OUT, "wt") as f:
        for k, s, r in res:
            if k == "ok": f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok = [r for k, _, r in res if k == "ok"]
    print(dict(Counter(k for k, _, _ in res)), "words", sum(len(r["story"].split()) for r in ok), "authors", len({r["author"] for r in ok}))
    print("tags", Counter(t for k, _, r in res if k == "bad_tag" for t in r.split(",")).most_common(25))
    for k, s, r in res:
        if k in ("missing_pages", "no_body", "error"): print(k, s, r)
