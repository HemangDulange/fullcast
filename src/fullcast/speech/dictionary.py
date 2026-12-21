"""Per-book pronunciation dictionary.

Stores reader overrides (respellings like ``"chuses": "chooses"`` or direct phonemes like
``"Lucas": "/lˈukəs/"``) alongside words that fell back to the spelling-to-sound model, so a reader
can review and edit them without losing their own changes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

VERSION = 1


@dataclass(slots=True)
class PronunciationDictionary:
    book: str
    overrides: dict[str, str] = field(default_factory=dict)  # reader-chosen respellings or /phonemes/
    detected: dict[str, str] = field(default_factory=dict)  # fallback G2P guesses for inspection
    version: int = VERSION

    def set(self, word: str, pronunciation: str) -> None:
        self.overrides[word] = pronunciation

    def remove(self, word: str) -> None:
        self.overrides.pop(word, None)

    def merge_detected(self, new_words: dict[str, str]) -> int:
        """Record newly guessed fallback words without overwriting reader overrides."""
        added = 0
        for word, sounds in new_words.items():
            if word not in self.overrides and word not in self.detected:
                self.detected[word] = f"/{sounds.strip('/')}/"
                added += 1
        return added

    def for_phonemizer(self) -> dict[str, str]:
        """Mapping passed to ``Phonemizer``: reader overrides always take priority."""
        return dict(self.overrides)

    def save(self, path: Path) -> None:
        data = {
            "version": self.version,
            "book": self.book,
            "overrides": dict(sorted(self.overrides.items())),
            "detected": dict(sorted(self.detected.items())),
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> PronunciationDictionary:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("version", 0) > VERSION:
            raise ValueError("This pronunciation dictionary was made by a newer version of Fullcast.")
        return cls(
            book=str(raw["book"]),
            overrides={str(k): str(v) for k, v in raw.get("overrides", {}).items()},
            detected={str(k): str(v) for k, v in raw.get("detected", {}).items()},
            version=int(raw.get("version", VERSION)),
        )
