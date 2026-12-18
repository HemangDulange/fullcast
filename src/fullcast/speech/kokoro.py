"""Run the Kokoro voice model in two parts, with room to change melody and loudness in between."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Audio = NDArray[np.float32]
RATE = 24000
FRAME = 600  # audio samples per duration step; the pitch curve has two points per step
MAX_TOKENS = 500


@dataclass(slots=True)
class Plan:
    """What the first part decided. ``pitch`` (Hz) and ``loudness`` can be edited before rendering."""

    features: NDArray[np.float32]
    pitch: NDArray[np.float32]
    loudness: NDArray[np.float32]
    durations: NDArray[np.int64]
    style: NDArray[np.float32]


class Voices:
    """The voice styles that come with the model. A blend is the weighted mean of styles."""

    def __init__(self, path: Path):
        self._all = np.load(path)
        self._cache: dict[str, NDArray[np.float32]] = {}

    def names(self) -> list[str]:
        return list(self._all.files)

    def style(self, parts: Sequence[tuple[str, float]], tokens: int) -> NDArray[np.float32]:
        total = np.zeros((1, 256), dtype=np.float32)
        for name, share in parts:
            if name not in self._cache:
                self._cache[name] = np.asarray(self._all[name], dtype=np.float32)
            table = self._cache[name]
            total += share * table[min(max(tokens, 0), len(table) - 1)]
        return total


def load_vocab(folder: Path) -> dict[str, int]:
    vocab: dict[str, int] = json.loads((folder / "config.json").read_text(encoding="utf-8"))["vocab"]
    return vocab


def _session(path: Path, threads: int):  # type: ignore[no-untyped-def]
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.enable_cpu_mem_arena = False
    opts.log_severity_level = 3
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class Kokoro:
    """``precision`` "int8" is the small model for Low Memory mode, "fp32" the full one for Fast mode.

    With ``one_part`` only the part in use is loaded: call ``plan`` for a batch of lines, then ``render``.
    """

    def __init__(self, folder: Path, precision: str = "int8", threads: int = 0, one_part: bool = True):
        self.folder, self.precision, self.threads, self.one_part = folder, precision, threads, one_part
        self.vocab = load_vocab(folder)
        self.voices = Voices(folder / "voices-v1.0.bin")
        self._loaded: dict[str, object] = {}

    def _part(self, name: str):  # type: ignore[no-untyped-def]
        if name not in self._loaded:
            if self.one_part:
                self._loaded.clear()
            self._loaded[name] = _session(self.folder / f"{name}-{self.precision}.onnx", self.threads)
        return self._loaded[name]

    def tokens(self, phonemes: str) -> list[int]:
        return [self.vocab[c] for c in phonemes if c in self.vocab]

    def plan(self, phonemes: str, parts: Sequence[tuple[str, float]], speed: float = 1.0) -> Plan:
        ids = self.tokens(phonemes)
        if not ids:
            raise ValueError("nothing to say")
        if len(ids) > MAX_TOKENS:
            raise ValueError(f"{len(ids)} phonemes is too long for one piece")
        style = self.voices.style(parts, len(ids) - 1)
        f, p, n, d = self._part("plan").run(
            ["features", "pitch", "loudness", "durations"],
            {
                "tokens": np.array([[0, *ids, 0]], dtype=np.int64),
                "style": style,
                "speed": np.array([speed], dtype=np.float32),
            },
        )
        return Plan(f, p, n, np.asarray(d).reshape(-1).astype(np.int64), style)

    def render(self, plan: Plan) -> Audio:
        (audio,) = self._part("render").run(
            ["audio"],
            {"features": plan.features, "pitch": plan.pitch, "loudness": plan.loudness, "style": plan.style},
        )
        return np.asarray(audio, dtype=np.float32).reshape(-1)
