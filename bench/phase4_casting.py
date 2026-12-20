"""Benchmark within-scene voice distance for Fullcast casting vs random casting.

Uses PDNC validation novels only (never test novels).
usage: python bench/phase4_casting.py
Writes bench/results/phase4_casting.json.
"""

from __future__ import annotations

import json
import os
import platform
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

from fullcast.casting.cast import SMALL_ROLE, conversation_weights, make_cast
from fullcast.casting.traits import read_traits
from fullcast.casting.voices import VoiceBank, voice_bank
from fullcast.data.pdnc import load_novel
from fullcast.data.split import novels
from fullcast.speakers.attribute import attribute, model_folder
from fullcast.speakers.model import SpeakerRanker
from fullcast.text.importers import build_book

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bench/results/phase4_casting.json"
TRIALS = 200


def weighted_scene_distance(
    talk: Counter[tuple[int, int]], voice_by_id: dict[int, str], bank: VoiceBank
) -> float:
    total_w = 0.0
    total_d = 0.0
    for (a, b), w in talk.items():
        if a in voice_by_id and b in voice_by_id:
            total_w += w
            total_d += w * bank.distance(voice_by_id[a], voice_by_id[b])
    return total_d / total_w if total_w else 0.0


def random_cast_distances(
    speaking_ids: list[int],
    genders: dict[int, str],
    talk: Counter[tuple[int, int]],
    bank: VoiceBank,
    accent: str = "british",
    trials: int = TRIALS,
    seed: int = 0,
) -> list[float]:
    rng = random.Random(seed)
    pools = {
        g: [v.id for v in bank.voices if v.gender == g and v.accent == accent]
        or [v.id for v in bank.voices if v.gender == g]
        for g in ("M", "F")
    }
    all_accent = [v.id for v in bank.voices if v.accent == accent] or [v.id for v in bank.voices]
    out: list[float] = []
    for _ in range(trials):
        chosen: dict[int, str] = {}
        for pid in speaking_ids:
            g = genders.get(pid, "U")
            pool = pools.get(g, all_accent)
            chosen[pid] = rng.choice(pool)
        out.append(weighted_scene_distance(talk, chosen, bank))
    return out


def main() -> None:
    bank = voice_bank()
    ranker = SpeakerRanker(model_folder())
    results: dict[str, object] = {}
    for name in novels("validation"):
        t0 = time.time()
        novel = load_novel(name, "tuning")
        book = build_book(novel.text, name, "")
        attr = attribute(book, ranker)
        speakers = [d.speaker for d in attr.decisions]
        chapters = [book.quotes[i].chapter for i in attr.quotes]
        traits = {p.id: read_traits(book, p) for p in attr.people}
        cast = make_cast(name, attr.people, traits, speakers, chapters, bank, accent="british")

        by_name = {r.name: r for r in cast.roles}
        counts = Counter(s for s in speakers if s is not None)
        speaking = [p for p in attr.people if counts[p.id] and not p.narrator]
        voice_by_id = {p.id: by_name[p.name].voice for p in speaking if p.name in by_name}
        talk = conversation_weights(speakers, chapters)
        fullcast_dist = weighted_scene_distance(talk, voice_by_id, bank)

        # Pairwise worst (minimum) distance among frequently interacting pairs (weight >= 2)
        pair_dists = [
            bank.distance(voice_by_id[a], voice_by_id[b])
            for (a, b), w in talk.items()
            if w >= 2 and a in voice_by_id and b in voice_by_id
        ]
        genders = {p.id: traits[p.id].gender for p in speaking}
        rand_dists = random_cast_distances([p.id for p in speaking], genders, talk, bank, accent="british")
        rand_mean = float(np.mean(rand_dists))
        rand_std = float(np.std(rand_dists))

        active_big = [p for p in speaking if counts[p.id] >= SMALL_ROLE]
        big_voices = [voice_by_id[p.id] for p in active_big if p.id in voice_by_id]
        results[name] = {
            "speaking_characters": len(speaking),
            "major_characters": len(active_big),
            "unique_major_voices": len(set(big_voices)),
            "fullcast_scene_distance": round(fullcast_dist, 4),
            "random_scene_distance_mean": round(rand_mean, 4),
            "random_scene_distance_std": round(rand_std, 4),
            "delta": round(fullcast_dist - rand_mean, 4),
            "min_frequent_pair_distance": round(min(pair_dists), 4) if pair_dists else 0.0,
            "seconds": round(time.time() - t0, 1),
        }
        print(name, results[name], flush=True)

    mean_fc = float(np.mean([v["fullcast_scene_distance"] for v in results.values()]))  # type: ignore[index]
    mean_rnd = float(np.mean([v["random_scene_distance_mean"] for v in results.values()]))  # type: ignore[index]
    out = {
        "date": time.strftime("%Y-%m-%d"),
        "machine": f"{os.cpu_count()} cores, {platform.machine()}, {platform.system()} ({platform.processor()})",
        "voices_in_bank": len(bank.voices),
        "random_trials_per_novel": TRIALS,
        "split": "validation (never test novels)",
        "mean_fullcast_scene_distance": round(mean_fc, 4),
        "mean_random_scene_distance": round(mean_rnd, 4),
        "mean_delta": round(mean_fc - mean_rnd, 4),
        "novels": results,
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
