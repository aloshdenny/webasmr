"""Story tags that exclude a Literotica story (family, minor-coded, non-consent, celebrity)."""
import re
BADTAG = re.compile(r"\b(incest|taboo|step\w*|mom|mommy|mother|dad|daddy|father|sister|brother|sibling|siblings|daughter|son|cousin|aunt|uncle|niece|nephew|"
    r"family|twins?|teens?|teenage\w*|young|younger|youth|18|19|18yo|18 ?year.*|eighteen|barely legal|school\w*|high school|schoolgirl|cheerleader|babysit\w*|"
    r"non-?con\w*|dub-?con\w*|non-?consent\w*|reluctan\w*|rape|forced?|blackmail\w*|abdl|ddlg|age ?play|ageplay|diaper\w*|virgin\w*|coming of age|bestiality|animal|"
    r"celebrity|fan ?fiction|minor|loli\w*)\b", re.I)
