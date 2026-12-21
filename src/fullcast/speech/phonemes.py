"""Spoken text to phonemes, without espeak-ng.

misaki's dictionaries and part-of-speech rules (Apache-2.0) cover ordinary words. Words they do not know,
mostly names, go to a small spelling-to-sound network trained by training/train_g2p.py.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from fullcast.speech.spoken import expand

STOPS = ".!?…"
_KEEP = re.compile(r"[^\w\sˈˌːˑ.,!?;:—…“”\"()'’ʔɾᵊᵻ]", re.UNICODE)


class SpellingToSound:
    def __init__(self, folder: Path):
        import onnxruntime as ort

        meta = json.loads((folder / "g2p.json").read_text(encoding="utf-8"))
        self.letters = {c: i + 1 for i, c in enumerate(meta["letters"])}
        self.sounds: list[str] = meta["sounds"]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(folder / "g2p.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self._seen: dict[tuple[str, bool], str] = {}

    def __call__(self, word: str, british: bool) -> str:
        w = word.lower().replace("’", "'").strip("'")
        key = (w, british)
        if key not in self._seen:
            ids = [self.letters[c] for c in w if c in self.letters]
            if not ids:
                return ""
            (z,) = self.session.run(
                None,
                {
                    "letters": np.array([ids], dtype=np.int64),
                    "accent": np.array([int(british)], dtype=np.int64),
                },
            )
            out, last = [], 0
            for s in np.asarray(z)[0].argmax(-1).tolist():
                if s != last and s:
                    out.append(self.sounds[s])
                last = s
            text = "".join(out)
            if "ˈ" not in text and re.search(r"[aeiouæɑɒɔəɛɜɪʊʌAIOQWY]", text):
                text = re.sub(r"(?=[aeiouæɑɒɔɛɜɪʊʌAIOQWY])", "ˈ", text, count=1)
            self._seen[key] = text
        return self._seen[key]


class Phonemizer:
    """Loads the language tools once; use one instance for a whole book, then drop it to free memory."""

    def __init__(self, g2p_folder: Path, dictionary: Mapping[str, str] | None = None):
        from misaki import en

        self.unknown = SpellingToSound(g2p_folder)
        self.dictionary = dict(dictionary or {})
        self.new_words: dict[str, str] = {}  # words no dictionary knew, with the sounds chosen
        self._g2p = {
            b: en.G2P(trf=False, british=b, fallback=self._fallback(b), unk="") for b in (False, True)
        }

    def _fallback(self, british: bool):  # type: ignore[no-untyped-def]
        def say(token):  # type: ignore[no-untyped-def]
            text = token.text.strip(".,!?;:—…“”\"()'’")
            if not text:
                return "", 1
            owner = re.match(r"(.+?)['’]s$", text)
            sounds = self.unknown(owner.group(1) if owner else text, british)
            if owner and sounds:
                sounds += "ɪz" if sounds[-1] in "szʃʒʧʤ" else "s" if sounds[-1] in "ptkfθ" else "z"
            if sounds:
                self.new_words[text] = sounds
            return sounds, 1

        return say

    def __call__(self, text: str, british: bool = True) -> str:
        """Phonemes for printed text. ``/ˈɛmə/`` in the reader's dictionary is used as sounds directly."""
        spell = {k: v for k, v in self.dictionary.items() if not v.startswith("/")}
        sound = {k: v.strip("/") for k, v in self.dictionary.items() if v.startswith("/")}
        spoken = expand(text, spell)
        for word, phonemes in sound.items():
            spoken = re.sub(rf"(?<![\w’'-]){re.escape(word)}(?![\w-])", f"[{word}](/{phonemes}/)", spoken)
        phonemes, _ = self._g2p[british](spoken)
        return tidy(phonemes)


def tidy(phonemes: str) -> str:
    """Only characters the voice model knows, single spaces, and no doubled stops."""
    p = phonemes.replace("❓", "").replace("“", '"').replace("”", '"').replace("’", "'")
    p = _KEEP.sub("", p).replace('"', "")
    p = re.sub(r"\s+([,.!?;:…])", r"\1", p)
    p = re.sub(r"([.!?…])[.,;:]+", r"\1", p)
    return re.sub(r"\s+", " ", p).strip(" ,;:")


def real_stops(text: str) -> int:
    """How many sentence ends the printed text has, after abbreviations and initials are taken out."""
    return len(re.findall(r"[.!?…]+", expand(text)))
