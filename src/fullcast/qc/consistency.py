"""Check that each character's voice stays consistent across a chapter."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from fullcast.judge.voiceprint import VoicePrint, similarity


@dataclass(slots=True)
class CharacterConsistency:
    speaker: str
    lines: int
    mean_similarity: float
    min_similarity: float
    outliers: list[int]  # indices within the speaker's clips that fall below threshold


def check_embeddings_consistency(
    embeddings_by_speaker: Mapping[str, Sequence[NDArray[np.float32]]],
    threshold: float = 0.55,
) -> dict[str, CharacterConsistency]:
    """Compare each line's voiceprint to the speaker's centroid voiceprint."""
    out: dict[str, CharacterConsistency] = {}
    for speaker, embs in embeddings_by_speaker.items():
        if not embs:
            continue
        mat = np.stack([e / max(float(np.linalg.norm(e)), 1e-8) for e in embs], axis=0).astype(np.float32)
        centroid = mat.mean(axis=0).astype(np.float32)
        centroid = (centroid / max(float(np.linalg.norm(centroid)), 1e-8)).astype(np.float32)
        sims = [similarity(centroid, mat[i]) for i in range(len(embs))]
        outliers = [i for i, s in enumerate(sims) if s < threshold]
        out[speaker] = CharacterConsistency(
            speaker=speaker,
            lines=len(embs),
            mean_similarity=round(float(np.mean(sims)), 4),
            min_similarity=round(float(np.min(sims)), 4),
            outliers=outliers,
        )
    return out


def check_voice_consistency(
    audio_by_speaker: Mapping[str, Sequence[NDArray[np.float32]]],
    voiceprint: VoicePrint,
    rate: int = 24000,
    threshold: float = 0.55,
) -> dict[str, CharacterConsistency]:
    """Embed each clip with WeSpeaker and check cosine similarity to the character's centroid."""
    embs = {
        speaker: [voiceprint.embed(clip, rate=rate) for clip in clips]
        for speaker, clips in audio_by_speaker.items()
        if clips
    }
    return check_embeddings_consistency(embs, threshold=threshold)
