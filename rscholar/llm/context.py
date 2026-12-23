"""Bounded context: only the passages a model may look at.

Sending a whole paper to a model is wasteful and unsafe. The builder picks
the chunks that the local BM25 index considers relevant, caps the total
character budget, and labels every item so the model can refer to it.

Two kinds of item are labelled, and the labels are not interchangeable:

* an evidence item keeps the identifier its caller gave it - ``E1``, ``E2`` -
  because that is the id the schema validates citations against. The model can
  only cite what it was shown, so the id it sees has to be the id that is
  checked.
* a retrieved chunk has no evidence id of its own; it is labelled ``C1``,
  ``C2`` and is not citable. A ``[C#]`` in the model's output is an unknown
  citation scheme, and the integrity guard counts and removes it.

A position label was previously used for both, so the model was shown ``C7``
for an item whose id was ``E8`` (the ids are not contiguous - a rejected
extraction leaves a gap), and every citation it wrote was rejected.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from ..tools.retrieval import Hit, LocalIndex

__all__ = ["ContextItem", "ContextBundle", "BoundedContext"]


@dataclass
class ContextItem:
    ref: str                 # C1, C2, ...
    source_id: str
    locator: str
    text: str
    score: float = 0.0

    def render(self) -> str:
        return ("[" + self.ref + "] (source=" + self.source_id + ", loc=" + self.locator + ")\n"
                + self.text)


@dataclass
class ContextBundle:
    items: List[ContextItem] = field(default_factory=list)
    chars: int = 0
    truncated: bool = False
    query: str = ""

    def render(self) -> str:
        return "\n\n".join(item.render() for item in self.items)

    def source_ids(self) -> List[str]:
        seen = []
        for item in self.items:
            if item.source_id not in seen:
                seen.append(item.source_id)
        return seen


class BoundedContext:
    def __init__(self, index: LocalIndex, max_chars: int = 6000, max_items: int = 12):
        self.index = index
        self.max_chars = max_chars
        self.max_items = max_items

    def build(self, query: str, source_ids: Optional[Sequence[str]] = None,
              extra_items: Optional[Sequence[ContextItem]] = None,
              top_k: int = 8) -> ContextBundle:
        hits: List[Hit] = []
        if self.index is not None and self.index.chunks:
            hits = self.index.search(query, top_k=max(top_k, self.max_items), source_ids=source_ids)
        bundle = ContextBundle(query=query)
        counter = 0
        for item in extra_items or []:
            counter += 1
            # the caller's ref is the id the schema validates against: keep it
            bundle.items.append(ContextItem(ref=item.ref or ("C" + str(counter)),
                                            source_id=item.source_id,
                                            locator=item.locator, text=item.text))
            bundle.chars += len(item.text)
        for hit in hits:
            if len(bundle.items) >= self.max_items:
                bundle.truncated = True
                break
            text = hit.chunk.text.strip()
            if bundle.chars + len(text) > self.max_chars:
                bundle.truncated = True
                continue
            counter += 1
            # a chunk has no evidence id: it is labelled, but it is not citable
            bundle.items.append(ContextItem(ref="C" + str(counter), source_id=hit.chunk.source_id,
                                            locator=hit.chunk.locator(), text=text, score=hit.score))
            bundle.chars += len(text)
        return bundle
