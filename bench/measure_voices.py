"""Measure every voice that can be cast: pitch, pace and how far apart any two voices are.

usage: python bench/measure_voices.py     (resumes; about half an hour on two cores)
Writes src/fullcast/casting/voice_bank.json. Voices are the model's own English ones and even blends of two
with the same gender and accent.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from fullcast.judge.voiceprint import VoicePrint
from fullcast.speech.kokoro import RATE, Kokoro

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src/fullcast/casting/voice_bank.json"
WORK = ROOT / "work/voice_bank.jsonl"
# Two plain sentences that cover most English sounds, as phonemes for each accent.
LINES = {
    "american": ["ðə bˈiʤ hjˈu ɑn ðə wˈɔTəɹz ʌv ðə lˈɑk ɪmpɹˈɛst ˈɔl, ɪnklˈudɪŋ ðə fɹˈɛnʧ kwˈin.", "ʃi hæd jʊɹ dˈɑɹk sˈut ɪn ɡɹˈisi wˈɔʃ wˈɔTəɹ ˈɔl jˈɪɹ, ænd ðˈɛn ʃi lˈɛft."],
    "british": ["ðə bˈAʒ hjˈuː ɒn ðə wˈɔːtəz ɒv ðə lˈɒk ɪmpɹˈɛst ˈɔːl, ɪnklˈuːdɪŋ ðə fɹˈɛnʧ kwˈiːn.", "ʃiː had jɔː dˈɑːk sˈuːt ɪn ɡɹˈiːsi wˈɒʃ wˈɔːtə ˈɔːl jˈɪə, and ðˈɛn ʃiː lˈɛft."],
}  # fmt: skip
SKIP = {"am_santa"}  # a party voice


def median_pitch(audio: np.ndarray) -> float:
    import pyworld

    x = audio.astype(np.float64)
    f0, t = pyworld.harvest(x, RATE, f0_floor=60, f0_ceil=450)
    f0 = pyworld.stonemask(x, f0, t, RATE)
    return float(np.median(f0[f0 > 0]))


def main() -> None:
    tts = Kokoro(ROOT / "models/kokoro", "int8", one_part=False)
    prints = VoicePrint(ROOT / "models/judge/voxceleb_resnet34_LM.onnx")
    base = [v for v in tts.voices.names() if v[:2] in ("af", "am", "bf", "bm") and v not in SKIP]
    choices = [((v, 1.0),) for v in base]
    choices += [((a, 0.5), (b, 0.5)) for a, b in combinations(base, 2) if a[:2] == b[:2]]
    done = (
        {json.loads(x)["id"] for x in WORK.read_text(encoding="utf-8").splitlines()}
        if WORK.exists()
        else set()
    )
    WORK.parent.mkdir(exist_ok=True)
    with WORK.open("a", encoding="utf-8") as fh:
        for parts in choices:
            vid = "+".join(p for p, _ in parts)
            if vid in done:
                continue
            accent = "british" if parts[0][0][0] == "b" else "american"
            clips, seconds, phonemes = [], 0.0, 0
            for line in LINES[accent]:
                audio = tts.render(tts.plan(line, parts))
                clips.append(audio)
                seconds += len(audio) / RATE
                phonemes += len(tts.tokens(line))
            e = np.mean([prints.embed(c) for c in clips], axis=0)
            row = {
                "id": vid, "parts": parts, "gender": parts[0][0][1].upper(), "accent": accent,
                "pitch": round(median_pitch(np.concatenate(clips)), 1), "pace": round(phonemes / seconds, 2),
                "print": [round(float(x), 4) for x in e / np.linalg.norm(e)],
            }  # fmt: skip
            fh.write(json.dumps(row) + "\n")
            fh.flush()
    rows = [json.loads(x) for x in WORK.read_text(encoding="utf-8").splitlines()]
    body = ",\n".join(json.dumps(r) for r in rows)
    OUT.write_text(f'{{"voices": [\n{body}\n]}}\n', encoding="utf-8")
    print(len(rows), "voices")


if __name__ == "__main__":
    main()
