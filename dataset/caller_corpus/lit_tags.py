"""Story tags that exclude a Literotica story (family, minor-coded, non-consent, celebrity)."""
import re
BADTAG = re.compile(r"\b(incest|taboo|step\w*|mom|mommy|mother|dad|daddy|father|sister|brother|sibling|siblings|daughter|son|cousin|aunt|uncle|niece|nephew|"
    r"family|twins?|teens?|teenage\w*|young|younger|youth|18|19|18yo|18 ?year.*|eighteen|barely legal|school\w*|high school|schoolgirl|cheerleader|babysit\w*|"
    r"non-?con\w*|dub-?con\w*|non-?consent\w*|reluctan\w*|rape|forced?|abdl|ddlg|age ?play|ageplay|diaper\w*|virgin\w*|coming of age|bestiality|animal|"
    r"celebrity|fan ?fiction|minor|loli\w*)\b", re.I)
# Whole stories excluded for possible under-18 characters (agent review, 25 Dec 2026). Permanent: author consent or local age of
# consent never re-admits them. New flags are appended by lit_apply.py.
import os
_F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lit_age_excluded.txt")
def title_base(t): return re.sub(r"[^a-z0-9]+", " ", re.split(r"(?i)\s*[-:,]?\s*\b(?:ch|chapter|pt|part|ep|bk|book)\b\.?\s*\d", t)[0].lower()).strip()
AGE_EXCLUDED = set(open(_F).read().splitlines()) - {""}
def bad_title(t):
    b = title_base(t); return b in AGE_EXCLUDED or bool(re.search(r"wrest(l)?ing team gone wild|teacher ?s crossroad|m (and |amp )?m kisses", b))
# adult blackmail roleplay is allowed only through agent-labelled scenes, never through the unreviewed build
UNREVIEWED = re.compile(r"blackmail", re.I)
# mostly ensemble/plot scenes (agents kept ~10%): at most this many scenes sent for labelling
LOWYIELD = re.compile(r"home for horny monsters|dead and horny", re.I)
