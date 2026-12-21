"""Measure whether each character still sounds like themselves across neutral and emotional narration.

Uses Kokoro int8 + WeSpeaker ResNet34 on 4 distinct voices from voice_bank.json.
usage: python bench/phase5_voice_similarity.py
Writes bench/results/phase5_voice_similarity.json.
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from fullcast.casting.voices import voice_bank
from fullcast.judge.voiceprint import VoicePrint, similarity
from fullcast.speech.expression import delivery, shape_audio, shape_pitch
from fullcast.speech.kokoro import Kokoro
from fullcast.speech.phonemes import Phonemizer
from fullcast.speech.render import trim

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bench/results/phase5_voice_similarity.json"

CAST = [
    ("Narrator", "bm_george"),
    ("Mr. Bennet", "am_adam"),
    ("Elizabeth", "bf_emma"),
    ("Mrs. Bennet", "af_sarah"),
]
LINES = [
    ("neutral", 0.0, "The carriage waited by the garden gate until the rain stopped."),
    ("angry", 0.8, "You have no right to speak to me in that way after all we agreed!"),
    ("sad", 0.8, "I fear we shall never see that quiet house again."),
    ("happy", 0.8, "What wonderful news! Everyone will be delighted to hear it."),
    ("afraid", 0.8, "Did you hear that sound outside the window just now?"),
]


def main() -> None:
    t0 = time.time()
    bank = voice_bank()
    ph = Phonemizer(ROOT / "models/g2p")
    ph_lines = {
        acc: [(emo, st, ph(text, british=(acc == "british"))) for emo, st, text in LINES]
        for acc in ("british", "american")
    }
    del ph

    tts = Kokoro(ROOT / "models/kokoro", "int8", one_part=True)
    prints = VoicePrint(ROOT / "models/judge/voxceleb_resnet34_LM.onnx")

    refs: dict[str, np.ndarray] = {}
    samples: dict[str, list[tuple[str, np.ndarray]]] = {}
    for name, vid in CAST:
        v = bank[vid]
        samples[name] = []
        for emo, st, phonemes in ph_lines[v.accent]:
            d = delivery(emo, st, expressiveness=1.0)
            plan = shape_pitch(tts.plan(phonemes, v.parts, d.pace), d)
            audio = shape_audio(trim(tts.render(plan)), d, seed=0)
            emb = prints.embed(audio)
            if emo == "neutral":
                refs[name] = emb
            else:
                samples[name].append((emo, emb))

    per_char: dict[str, object] = {}
    for name, vid in CAST:
        own_sims = [similarity(refs[name], emb) for _, emb in samples[name]]
        other_sims = [
            similarity(refs[other], emb) for other, _ in CAST if other != name for _, emb in samples[name]
        ]
        per_char[name] = {
            "voice": vid,
            "own_similarity_mean": round(float(np.mean(own_sims)), 4),
            "own_similarity_min": round(float(np.min(own_sims)), 4),
            "other_similarity_mean": round(float(np.mean(other_sims)), 4),
            "margin": round(float(np.mean(own_sims) - np.mean(other_sims)), 4),
            "by_emotion": {emo: round(similarity(refs[name], emb), 4) for emo, emb in samples[name]},
            "closest_voice_always_self": all(
                similarity(refs[name], emb)
                > max(similarity(refs[other], emb) for other, _ in CAST if other != name)
                for _, emb in samples[name]
            ),
        }
        print(name, per_char[name], flush=True)

    mean_own = float(np.mean([v["own_similarity_mean"] for v in per_char.values()]))  # type: ignore[index]
    mean_other = float(np.mean([v["other_similarity_mean"] for v in per_char.values()]))  # type: ignore[index]
    out = {
        "date": time.strftime("%Y-%m-%d"),
        "machine": f"{os.cpu_count()} cores, {platform.machine()}, {platform.system()} ({platform.processor()})",
        "model": "kokoro-v1.0.int8.onnx (split)",
        "judge": "wespeaker voxceleb_resnet34_LM.onnx",
        "mean_own_similarity": round(mean_own, 4),
        "mean_other_similarity": round(mean_other, 4),
        "mean_margin": round(mean_own - mean_other, 4),
        "all_closest_to_self": all(v["closest_voice_always_self"] for v in per_char.values()),  # type: ignore[index]
        "characters": per_char,
        "seconds": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
