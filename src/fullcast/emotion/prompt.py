"""How a line and its surroundings are written down for the emotion model (same for training and use)."""

from __future__ import annotations

from collections.abc import Sequence

BEFORE, AFTER, EARLIER = 170, 190, 130  # characters of narration and of each earlier line


def render(text: str, before: str, after: str, previous: Sequence[str]) -> tuple[str, str]:
    """(the line inside its narration, the lines spoken before it)."""
    body = text if len(text) <= 420 else f"{text[:270]} ... {text[-140:]}"
    main = f"{before[-BEFORE:].strip()} \u201c{body}\u201d {after[:AFTER].strip()}".strip()
    earlier = " ".join(f"\u201c{p[-EARLIER:].strip()}\u201d" for p in list(previous)[-2:])
    return main, earlier
