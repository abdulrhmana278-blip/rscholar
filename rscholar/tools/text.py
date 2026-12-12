"""Text utilities with explicit Arabic (RTL) support.

Arabic-specific handling:
* removal of tashkeel (harakat) and tatweel,
* unification of alef/ya/ta-marbuta variants for matching,
* conversion of Arabic-Indic and Persian digits to ASCII,
* sentence segmentation that understands Arabic punctuation.
"""

from __future__ import annotations

import re
import unicodedata
from html.parser import HTMLParser
from typing import List

ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
TATWEEL = "\u0640"
ALEF_VARIANTS = "\u0622\u0623\u0625\u0671\u0672\u0673"
YA_VARIANTS = "\u064A\u0649\u06CC"
TA_MARBUTA = "\u0629"
HEH_VARIANTS = "\u0647\u06C0\u06D5"
ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
SENTENCE_SPLIT = re.compile(r"(?<=[.!?؟؛\n])\s+")


def normalize_arabic(text: str) -> str:
    """Normalise Arabic orthography for matching (never applied to output text)."""
    text = unicodedata.normalize("NFKC", text or "")
    text = ARABIC_DIACRITICS.sub("", text)
    text = text.replace(TATWEEL, "")
    for source, target in ((ALEF_VARIANTS, "\u0627"), (YA_VARIANTS, "\u064A"),
                           (TA_MARBUTA, "\u0647"), (HEH_VARIANTS, "\u0647")):
        for char in source:
            text = text.replace(char, target)
    for digit in ARABIC_DIGITS:
        text = text.replace(digit, str(ARABIC_DIGITS.index(digit)))
    for digit in PERSIAN_DIGITS:
        text = text.replace(digit, str(PERSIAN_DIGITS.index(digit)))
    return text


def detect_language(text: str) -> str:
    """Return 'ar', 'en' or 'mixed' based on character distribution."""
    arabic = len(re.findall(r"[\u0600-\u06FF]", text or ""))
    latin = len(re.findall(r"[A-Za-z]", text or ""))
    if arabic == 0 and latin == 0:
        return "und"
    if arabic > latin * 4:
        return "ar"
    if latin > arabic * 4:
        return "en"
    return "mixed"


class _TextExtractor(HTMLParser):
    SKIP_TAGS = {"script", "style", "noscript", "svg", "head"}
    BLOCK_TAGS = {"p", "div", "br", "li", "section", "article", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: List[str] = []
        self.title: str = ""
        self._in_title = False
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP_TAGS:
            self._skip_depth += 1
        if tag == "title":
            self._in_title = True
        if tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        if tag == "title":
            self._in_title = False
        if tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title += data
            return
        self.parts.append(data)

    def text(self) -> str:
        raw = "".join(self.parts)
        raw = re.sub(r"[ \t\xa0]+", " ", raw)
        raw = re.sub(r"\n\s*\n\s*\n+", "\n\n", raw)
        return raw.strip()


def html_to_text(html: str) -> tuple:
    """Return (title, text) for an HTML document."""
    parser = _TextExtractor()
    try:
        parser.feed(html or "")
        parser.close()
    except Exception:  # pragma: no cover - malformed markup must not kill a run
        pass
    title = re.sub(r"\s+", " ", parser.title).strip()
    text = parser.text()
    if not title:
        match = re.search(r"<title[^>]*>(.*?)</title>", html or "", re.S | re.I)
        if match:
            title = re.sub(r"\s+", " ", match.group(1)).strip()
    return title, text


def strip_tags(xml_text: str) -> str:
    """Strip JATS/XML markup (used for Crossref abstracts)."""
    text = re.sub(r"<[^>]+>", " ", xml_text or "")
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    parts = [p.strip() for p in SENTENCE_SPLIT.split(text)]
    return [p for p in parts if len(p) > 2]


def looks_like_reference_block(text: str) -> bool:
    """Heuristic: long lists of 'Author (year)'-like lines at the end of a paper."""
    lines = [l.strip() for l in (text or "").splitlines() if l.strip()]
    if len(lines) < 5:
        return False
    tail = lines[-5:]
    hits = sum(1 for l in tail if re.search(r"\(\d{4}\)", l))
    return hits >= 4


PAYWALL_MARKERS = (
    "sign in", "log in", "create a free account", "subscribe", "add to cart",
    "institutional login", "access through your institution", "accept all cookies",
    "enable javascript", "your password", "create an account", "forgot password",
    "email address", "newsletter", "javascript is disabled", "terms of use",
)


def looks_like_landing_page(text: str) -> bool:
    """True when the page is a paywall / login shell rather than the document.

    Such pages must never become evidence: quoting 'Sign in with:' as if it
    were a research finding is exactly the failure mode this system guards.
    """
    if not text or len(text.strip()) < 300:
        return True
    head = text[:2500].lower()
    hits = sum(1 for marker in PAYWALL_MARKERS if marker in head)
    return hits >= 2


def truncate(text: str, limit: int = 320) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + " ..."
