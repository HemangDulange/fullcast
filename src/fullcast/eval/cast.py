"""Translate characters found in the text into annotated characters, for end-to-end scoring."""

from __future__ import annotations

from collections import Counter

from fullcast.speakers.names import Person, expand_aliases


def match_cast(found: list[Person], gold: list[Person]) -> dict[int, int | None]:
    """Found character id -> annotated character id.

    A found character stands for the annotated one that owns most of its names. Two found characters may
    point to the same annotated one (the book's character was split); a merged pair maps to one of the two,
    so the other one's lines count as wrong.
    """
    forms = expand_aliases(gold)
    out: dict[int, int | None] = {}
    for f in found:
        votes = Counter(forms[a] for a in {f.name, *f.aliases} if a in forms)
        if f.narrator:
            votes.update({p.id: 100 for p in gold if p.narrator})
        out[f.id] = votes.most_common(1)[0][0] if votes else None
    return out
