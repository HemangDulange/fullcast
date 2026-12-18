"""Run the trained speaker model with onnxruntime, one window at a time."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from fullcast.speakers.decode import CLUES, LineScores
from fullcast.speakers.evidence import FEATURES, Evidence
from fullcast.speakers.windows import (
    OTHER,
    PARA,
    QUOTE_CLOSE,
    QUOTE_OPEN,
    SLOTS,
    Vocab,
    build_streams,
    make_window,
    name_encoder,
    plan_windows,
)  # fmt: skip

BUDGET, LEFT, RIGHT = 512, 160, 80


def clues(ev: Evidence, n: int, people: list[int], rows: list[list[float]]) -> list[list[float]]:
    """The direct evidence the conversation step weighs itself, one row per candidate, in CLUES order."""
    lead = ev.lead_subject(n)
    noun = ev.noun_tag(n)[2] or ev.lead_gender(n)
    asked = ev.answered_by_relative(n)
    relative = ev.relative(n)
    to = ev.spoken_to_gender(n)
    columns = [FEATURES.index(c) for c in CLUES if c in FEATURES]
    out = []
    for p, row in zip(people, rows, strict=True):
        g = ev.people[p].gender
        fits = [float(w != "" and g == w) for w in (noun, to)]
        clashes = [float(w != "" and g not in (w, "U")) for w in (noun, to)]
        extra = [p == lead, fits[0], clashes[0], p == relative, fits[1], clashes[1], p == asked]
        out.append([*(row[c] for c in columns), *map(float, extra)])
    return out


class SpeakerRanker:
    """Loads ``speaker.onnx`` and ``tokenizer.json`` from a folder."""

    def __init__(self, folder: Path, threads: int = 0):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.meta = json.loads((folder / "speaker.json").read_text(encoding="utf-8"))
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        # Windows differ in size. Reusing one arena and shrinking it after each run keeps the peak lowest.
        opts.enable_mem_pattern = False
        self.run_options = ort.RunOptions()
        self.run_options.add_run_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")
        self.session = ort.InferenceSession(
            str(folder / "speaker.onnx"), opts, providers=["CPUExecutionProvider"]
        )

        def tid(token: str) -> int:
            i = self.tok.token_to_id(token)
            if i is None:
                raise ValueError(f"tokenizer has no {token}")
            return int(i)

        self.vocab = Vocab(
            tid("[CLS]"), tid("[SEP]"), tid(QUOTE_OPEN), tid(QUOTE_CLOSE), tid(PARA), tid(OTHER),
            tuple(tid(f"[C{i}]") for i in range(SLOTS)),
        )  # fmt: skip

    def encode(self, texts: list[str]) -> list[list[int]]:
        out: list[list[int]] = []
        for i in range(0, len(texts), 2000):
            out.extend(e.ids for e in self.tok.encode_batch(texts[i : i + 2000], add_special_tokens=False))
        return out

    def score(
        self, ev: Evidence, progress: Callable[[float], None] | None = None, only: set[int] | None = None
    ) -> list[LineScores]:
        """Scores for every line. A line seen in two windows keeps the scores with most context."""
        names = name_encoder(ev, self.encode)
        best: dict[int, tuple[int, LineScores]] = {}
        streams = build_streams(ev, self.encode, self.vocab)
        jobs = [(s, w) for s in streams for w in plan_windows(s, BUDGET, LEFT, RIGHT, overlap=False)]
        if only is not None:  # just the windows that hold these lines
            jobs = [(s, w) for s, w in jobs if only & set(s.lines[w[2] : w[3] + 1])]
        for done, (s, span) in enumerate(jobs):
            w = make_window(ev, s, span, self.vocab, names)
            feats = np.array([ev.features(n, w.candidates) for n in w.lines], dtype=np.float32)
            if not w.candidates:
                continue
            scores, pair = self.session.run(
                None,
                {
                    "input_ids": np.array(w.ids, dtype=np.int64),
                    "opens": np.array(w.opens, dtype=np.int64),
                    "closes": np.array(w.closes, dtype=np.int64),
                    "slots": np.array(w.slots, dtype=np.int64),
                    "features": feats,
                },
                self.run_options,
            )
            scores = scores - np.logaddexp.reduce(scores, axis=1, keepdims=True)
            for i, n in enumerate(w.lines):
                if n in best and best[n][0] >= w.room[i]:
                    continue
                gap = 99
                if n and ev.lines[n - 1].chapter == ev.lines[n].chapter:
                    gap = ev.lines[n].first_paragraph - ev.lines[n - 1].last_paragraph
                # Inside the window the previous line may be missing; then the pair scores say nothing.
                one = float(pair[i, 0]) if i >= 1 else 0.0
                two = float(pair[i, 1]) if i >= 2 else 0.0
                line = LineScores(list(w.candidates), [float(x) for x in scores[i]], one, two, gap)
                line.clues = clues(ev, n, w.candidates, feats[i].tolist())
                best[n] = (w.room[i], line)
            if progress:
                progress((done + 1) / len(jobs))
        empty = LineScores([], [], 0.0, 0.0, 99)
        return [best[n][1] if n in best else empty for n in range(len(ev.lines))]
