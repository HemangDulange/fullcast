"""Measure peak memory of Kokoro narration in Low Memory (int8) and Fast (fp32) modes.

Each mode runs in a fresh process so measurements never contaminate each other.
usage: python bench/narration_memory.py              both modes, writes bench/results/narration_memory.json
       python bench/narration_memory.py <int8|fp32>  one mode, prints JSON
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXTS = [
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife.",
    "Mr. Bennet was so odd a mixture of quick parts, sarcastic humour, reserve, and caprice.",
    "My dear Mr. Bennet, have you heard that Netherfield Park is let at last?",
    "You mistake me, my dear. I have a high respect for your nerves.",
]


def phonemize_only() -> dict[str, object]:
    from fullcast.memory import peak_mb
    from fullcast.speech.phonemes import Phonemizer

    t0 = time.time()
    ph = Phonemizer(ROOT / "models/g2p")
    phonemes = [ph(t, british=True) for t in TEXTS]
    return {
        "phonemes": phonemes,
        "seconds": round(time.time() - t0, 1),
        "peak_mb": round(peak_mb()),
    }


def synthesize_only(precision: str, phonemes: list[str]) -> dict[str, object]:
    from fullcast.casting.voices import Voice
    from fullcast.memory import peak_mb
    from fullcast.speech.kokoro import Kokoro
    from fullcast.speech.render import AudioCache, join, make_jobs, speak
    from fullcast.speech.script import Piece

    t0 = time.time()
    pieces = [Piece(i, 0, 0, len(t), t, None, None, pause=0.25) for i, t in enumerate(TEXTS)]
    voice = Voice("bm_george", (("bm_george", 1.0),), "M", "british", 104.0, 14.0)
    jobs = make_jobs(pieces, phonemes, lambda _: voice)

    tts = Kokoro(ROOT / "models/kokoro", precision, one_part=True)
    with tempfile.TemporaryDirectory() as tmp:
        cache = AudioCache(Path(tmp) / "cache")
        made = speak(jobs, tts, cache)
        out = Path(tmp) / "chapter.flac"
        timings = join(jobs, precision, cache, out)
    return {
        "precision": precision,
        "lines": made,
        "audio_seconds": round(timings[-1].end if timings else 0.0, 1),
        "seconds": round(time.time() - t0, 1),
        "peak_mb": round(peak_mb()),
    }


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "phonemize":
        print(json.dumps(phonemize_only()))
        return
    if len(sys.argv) > 2:
        print(json.dumps(synthesize_only(sys.argv[1], json.loads(sys.argv[2]))))
        return
    ph_done = subprocess.run(
        [sys.executable, __file__, "phonemize"], check=True, capture_output=True, text=True
    )
    ph_res = json.loads(ph_done.stdout)
    phonemes = ph_res["phonemes"]
    out: dict[str, object] = {
        "machine": f"{os.cpu_count()} cores, {platform.machine()}, {platform.system()} ({platform.processor()})",
        "phonemize": {"seconds": ph_res["seconds"], "peak_mb": ph_res["peak_mb"]},
        "modes": {},
    }
    print("phonemize", out["phonemize"], flush=True)
    for mode in ("int8", "fp32"):
        done = subprocess.run(
            [sys.executable, __file__, mode, json.dumps(phonemes)],
            check=True,
            capture_output=True,
            text=True,
        )
        syn = json.loads(done.stdout)
        out["modes"][mode] = {  # type: ignore[index]
            **syn,
            "peak_mb": max(ph_res["peak_mb"], syn["peak_mb"]),
            "synthesis_peak_mb": syn["peak_mb"],
            "phonemize_peak_mb": ph_res["peak_mb"],
        }
        print(mode, out["modes"][mode], flush=True)  # type: ignore[index]
    (ROOT / "bench/results/narration_memory.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
