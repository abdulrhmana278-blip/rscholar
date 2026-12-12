"""Reference formatting: APA, Chicago, MLA and BibTeX.

Only fields that were actually retrieved are rendered; missing fields are
marked explicitly rather than invented.
"""

from __future__ import annotations

import re
from typing import List, Sequence

from .schemas import SourceRecord


def _authors_join(authors: Sequence[str], style: str = "apa") -> str:
    names = [a.strip() for a in authors if a and a.strip()]
    if not names:
        return "Unknown author"
    if len(names) == 1:
        return names[0]
    if len(names) > 8:
        return names[0] + " et al."
    if style == "chicago":
        return ", ".join(names[:-1]) + ", and " + names[-1]
    if style == "mla":
        return names[0] + ", et al."
    return ", ".join(names[:-1]) + ", & " + names[-1]


def _doi_or_url(source: SourceRecord) -> str:
    if source.doi:
        return "https://doi.org/" + source.doi
    return source.url_or_path or ""


def format_apa(source: SourceRecord) -> str:
    year = str(source.year) if source.year else "n.d."
    parts = [_authors_join(source.authors, "apa") + " (" + year + "). " + source.title + "."]
    if source.venue:
        parts.append(source.venue + ".")
    link = _doi_or_url(source)
    if link:
        parts.append(link)
    return " ".join(parts)


def format_chicago(source: SourceRecord) -> str:
    year = str(source.year) if source.year else "n.d."
    parts = [_authors_join(source.authors, "chicago") + ". " + chr(34) + source.title + chr(34) + "."]
    if source.venue:
        parts.append(source.venue + " (" + year + ").")
    else:
        parts.append("(" + year + ").")
    link = _doi_or_url(source)
    if link:
        parts.append(link + ".")
    return " ".join(parts)


def format_mla(source: SourceRecord) -> str:
    year = str(source.year) if source.year else "n.d."
    parts = [_authors_join(source.authors, "mla") + ". " + chr(34) + source.title + chr(34) + "."]
    if source.venue:
        parts.append(source.venue + ",")
    parts.append(year + ",")
    link = _doi_or_url(source)
    if link:
        parts.append(link + ".")
    return " ".join(parts)


def bibtex_key(source: SourceRecord) -> str:
    first_author = source.authors[0] if source.authors else "anon"
    surname = re.sub(r"[^A-Za-z]", "", first_author.split()[-1] if first_author.split() else "anon") or "anon"
    words = [w for w in re.findall(r"[A-Za-z\u0600-\u06FF]{3,}", source.title) if w.lower() not in
             {"the", "and", "for", "with", "from", "towards", "using", "into"}]
    word = words[0].lower() if words else "paper"
    return surname.lower() + str(source.year or "nd") + word.lower()


def format_bibtex(source: SourceRecord) -> str:
    entry_type = "inproceedings" if "conference" in (source.source_type or "") else "article"
    if source.source_type == "preprint":
        entry_type = "misc"
    lines = [
        "@" + entry_type + "{" + bibtex_key(source) + ",",
        "  title = {" + source.title + "},",
        "  author = {" + " and ".join(source.authors) + "},",
    ]
    if source.year:
        lines.append("  year = {" + str(source.year) + "},")
    if source.venue:
        key = "journal" if entry_type == "article" else "booktitle"
        lines.append("  " + key + " = {" + source.venue + "},")
    if source.doi:
        lines.append("  doi = {" + source.doi + "},")
    if source.url_or_path:
        lines.append("  url = {" + source.url_or_path + "},")
    lines.append("}")
    return "\n".join(lines)


def format_reference(source: SourceRecord, style: str = "apa") -> str:
    style = (style or "apa").lower()
    if style == "chicago":
        return format_chicago(source)
    if style == "mla":
        return format_mla(source)
    if style == "bibtex":
        return format_bibtex(source)
    return format_apa(source)


def format_all(sources: Sequence[SourceRecord], style: str = "apa") -> List[str]:
    return [format_reference(source, style) for source in sources]
