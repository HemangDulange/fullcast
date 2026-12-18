"""Run the trained emotion model with onnxruntime."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from fullcast.emotion.context import LineContext
from fullcast.emotion.prompt import render

MAX_TOKENS = 200


class EmotionModel:
    """Loads ``emotion.onnx`` and ``tokenizer.json`` from a folder."""

    def __init__(self, folder: Path, threads: int = 0):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.meta = json.loads((folder / "emotion.json").read_text(encoding="utf-8"))
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tok.enable_truncation(MAX_TOKENS, strategy="longest_first")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.enable_mem_pattern = False
        self.run_options = ort.RunOptions()
        self.run_options.add_run_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")
        self.session = ort.InferenceSession(
            str(folder / "emotion.onnx"), opts, providers=["CPUExecutionProvider"]
        )

    def read(
        self, lines: Sequence[LineContext], progress: Callable[[float], None] | None = None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Probabilities over ``EMOTIONS`` and a raw strength for each line, one line at a time."""
        probs = np.zeros((len(lines), 8))
        strength = np.zeros(len(lines))
        temperature = float(self.meta.get("temperature", 1.0))
        for i, x in enumerate(lines):
            ids = self.tok.encode(*render(x.text, x.before, x.after, x.previous)).ids
            logits, s = self.session.run(
                None, {"input_ids": np.array([ids], dtype=np.int64)}, self.run_options
            )
            z = np.asarray(logits[0], dtype=np.float64) / temperature
            z = np.exp(z - np.max(z))
            probs[i] = z / z.sum()
            strength[i] = float(s[0])
            if progress and i % 20 == 0:
                progress((i + 1) / len(lines))
        return probs, strength
