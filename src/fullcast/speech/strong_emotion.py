"""Strong emotion synthesis (Phase 6) — Fast mode only.

Measured on the Windows 10 Home laptop (Ryzen 5 4500U, 8 GB RAM):
- ``conditional_decoder.onnx`` alone peaks at **813.8 MB**, exceeding the 700 MB Low Memory limit.
- All four parts fit under the 1200 MB Fast mode limit when loaded one at a time in subprocesses.
- Reference clips are strictly generated from the character's own Kokoro main voice (no real-person cloning).
- Resemble AI's Perth implicit watermark MUST stay enabled on every expressive clip.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from fullcast.casting.voices import Voice
from fullcast.judge.voiceprint import VoicePrint, similarity
from fullcast.qc.repair import normalise_loudness
from fullcast.qc.words import Transcriber, word_error_rate
from fullcast.speech.expression import delivery, shape_audio, shape_pitch
from fullcast.speech.kokoro import RATE, Kokoro
from fullcast.speech.render import trim

Audio = NDArray[np.float32]
StrongSetting = Literal["off", "strong", "more"]
STRONG_SETTINGS: tuple[StrongSetting, ...] = ("off", "strong", "more")
REQUIRED_FILES = (
    "speech_encoder.onnx",
    "embed_tokens.onnx",
    "language_model_q4.onnx",
    "conditional_decoder.onnx",
)
# Seconds of expressive work per second of audio from SPEC.md (~6.5s/s on CPU).
ESTIMATED_SECONDS_PER_LINE = 26.0


def chatterbox_dir(models_root: Path | None = None) -> Path:
    from fullcast.speakers.attribute import model_folder

    root = models_root if models_root is not None else model_folder().parent
    return root / "chatterbox" / "onnx"


def models_present(models_root: Path | None = None) -> bool:
    folder = chatterbox_dir(models_root)
    return all((folder / name).exists() for name in REQUIRED_FILES)


def perth_available() -> bool:
    try:
        import perth

        return perth.PerthImplicitWatermarker is not None
    except Exception:
        return False


def allowed_in_mode(mode: str, models_root: Path | None = None) -> bool:
    """Fast mode only: conditional_decoder alone uses 813.8 MB (> 700 MB Low Memory limit)."""
    return mode == "fast" and models_present(models_root) and perth_available()


def status_info(models_root: Path | None = None) -> dict[str, object]:
    have_models = models_present(models_root)
    have_perth = perth_available()
    available = have_models and have_perth
    if not have_models:
        reason = "Chatterbox ONNX files missing from models/chatterbox/onnx."
    elif not have_perth:
        reason = "resemble-perth watermarker unavailable (watermark must stay on)."
    else:
        reason = (
            "Fast mode only (conditional_decoder peaks at 813.8 MB, above the 700 MB Low Memory limit). "
            "Perth watermark enabled; character own-voice references only."
        )
    return {
        "strong_emotion_available": available,
        "strong_emotion_modes": ["fast"] if available else [],
        "strong_emotion_settings": list(STRONG_SETTINGS),
        "strong_emotion_reason": reason,
        "watermark_enabled": have_perth,
    }


def select_line_indices(strengths: Sequence[float], setting: StrongSetting) -> list[int]:
    """Which lines qualify for expressive synthesis under ``off`` / ``strong`` / ``more``."""
    if setting == "off":
        return []
    threshold = 0.7 if setting == "strong" else 0.5
    return [i for i, s in enumerate(strengths) if s >= threshold]


def extra_seconds_estimate(strengths: Sequence[float], setting: StrongSetting) -> float:
    return round(len(select_line_indices(strengths, setting)) * ESTIMATED_SECONDS_PER_LINE, 1)


def apply_watermark(audio: Audio, sample_rate: int = RATE) -> Audio:
    """Apply Resemble Perth implicit watermark. Refuses to return unwatermarked audio."""
    import perth

    if perth.PerthImplicitWatermarker is None:
        raise RuntimeError("PerthImplicitWatermarker is unavailable; refusing to output unwatermarked audio.")
    wm = perth.PerthImplicitWatermarker()
    out = wm.apply_watermark(np.asarray(audio, dtype=np.float32), sample_rate=sample_rate)
    return np.asarray(out, dtype=np.float32)


def make_reference_clip(
    tts: Kokoro,
    phonemes: str,
    voice: Voice,
    emotion: str,
    strength: float,
) -> Audio:
    """Build a reference clip strictly from the character's own Kokoro main voice."""
    d = delivery(emotion, max(0.6, strength), expressiveness=1.0)
    plan = shape_pitch(tts.plan(phonemes, voice.parts, d.pace), d)
    return normalise_loudness(shape_audio(trim(tts.render(plan)), d, seed=0))


@dataclass(slots=True)
class TakeChoice:
    audio: Audio
    used_expressive: bool
    wer: float
    voice_similarity: float
    reason: str


def select_best_take(
    takes: Sequence[Audio],
    fallback_audio: Audio,
    reference_text: str,
    reference_emb: NDArray[np.float32],
    checker: Transcriber,
    voiceprint: VoicePrint | None = None,
    take_embs: Sequence[NDArray[np.float32]] | None = None,
    max_wer: float = 0.25,
    min_similarity: float = 0.55,
) -> TakeChoice:
    """Pick the best expressive take by words and voice similarity; fall back to Phase 5 if none passes."""
    best: TakeChoice | None = None
    for idx, take in enumerate(takes):
        heard = checker.transcribe(take, RATE)
        wer = word_error_rate(reference_text, heard)
        if take_embs is not None:
            sim = similarity(reference_emb, take_embs[idx])
        elif voiceprint is not None:
            sim = similarity(reference_emb, voiceprint.embed(take, RATE))
        else:
            sim = 1.0
        if wer <= max_wer and sim >= min_similarity:
            score = (1.0 - wer) + 0.5 * sim
            cand = TakeChoice(
                audio=normalise_loudness(take),
                used_expressive=True,
                wer=round(wer, 4),
                voice_similarity=round(sim, 4),
                reason=f"selected take {idx + 1}",
            )
            if best is None or score > (1.0 - best.wer) + 0.5 * best.voice_similarity:
                best = cand
    if best is not None:
        return best
    return TakeChoice(
        audio=fallback_audio,
        used_expressive=False,
        wer=0.0,
        voice_similarity=1.0,
        reason="fell back to Phase 5 audio (no take passed word/voice checks)",
    )
