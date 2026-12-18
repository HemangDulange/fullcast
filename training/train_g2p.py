"""Train a small spelling-to-sound model for words that are in no dictionary, such as "Netherfield".

usage: python training/train_g2p.py models/g2p
Learns from misaki's pronunciation dictionaries (Apache-2.0). It replaces espeak-ng, which is GPL-3.0.
One network serves both accents. Scored on words that were held out of training.
"""

import json
import math
import random
import sys
import time
from importlib import resources
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

LETTERS = "abcdefghijklmnopqrstuvwxyzàâäæçèéêëîïôöœùûüñ'"
STRETCH = 3  # output steps per letter; "x" can need "ɪɡz" plus a stress mark


def words(code: str) -> dict[str, str]:
    out = {}
    for part in ("silver", "gold"):
        raw = json.loads(
            resources.files("misaki.data").joinpath(f"{code}_{part}.json").read_text(encoding="utf-8")
        )
        for w, p in raw.items():
            if isinstance(p, dict):
                p = p.get("DEFAULT")
            w = w.lower()
            if p and len(w) > 2 and all(c in LETTERS for c in w) and 3 * len(w) >= len(p) + 2:
                out[w] = p
    return out


class SpellingToSound(nn.Module):
    def __init__(self, sounds: int, width: int = 256):
        super().__init__()
        self.letters = nn.Embedding(len(LETTERS) + 1, 64, padding_idx=0)
        self.accent = nn.Embedding(2, 16)
        self.rnn = nn.GRU(80, width, num_layers=3, bidirectional=True, batch_first=True, dropout=0.15)
        self.out = nn.Linear(width * 2, STRETCH * (sounds + 1))
        self.sounds = sounds

    def forward(self, ids, accent):
        x = torch.cat([self.letters(ids), self.accent(accent)[:, None].expand(-1, ids.shape[1], -1)], -1)
        h, _ = self.rnn(x)
        return self.out(h).reshape(ids.shape[0], ids.shape[1] * STRETCH, self.sounds + 1)


def collapse(path: list[int]) -> list[int]:
    out, last = [], 0
    for s in path:
        if s != last and s:
            out.append(s)
        last = s
    return out


def main():
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    data = [(w, a, p) for a, code in enumerate(("us", "gb")) for w, p in words(code).items()]
    table = ["", *sorted({c for _, _, p in data for c in p})]
    sid = {c: i for i, c in enumerate(table)}
    lid = {c: i + 1 for i, c in enumerate(LETTERS)}
    vocabulary = sorted({w for w, _, _ in data})
    rng = random.Random(0)
    held = set(rng.sample(vocabulary, 4000))  # both accents of a word are held out together
    train = [d for d in data if d[0] not in held]
    test = [d for d in data if d[0] in held]
    rng.shuffle(test)
    test = test[:4000]
    torch.manual_seed(0)
    model = SpellingToSound(len(table) - 1)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    epochs, size = 8, 128
    total = epochs * len(train) // size
    step, t0 = 0, time.time()

    def batch(items):
        n = max(len(w) for w, _, _ in items)
        ids = torch.tensor([[lid[c] for c in w] + [0] * (n - len(w)) for w, _, _ in items])
        return (
            ids,
            torch.tensor([a for _, a, _ in items]),
            torch.tensor([len(w) * STRETCH for w, _, _ in items]),
        )

    for epoch in range(epochs):
        rng.shuffle(train)
        chunks = []
        for i in range(0, len(train), size * 50):
            block = sorted(train[i : i + size * 50], key=lambda d: len(d[0]))
            chunks += [block[k : k + size] for k in range(0, len(block), size)]
        rng.shuffle(chunks)
        for items in chunks:
            ids, accent, lengths = batch(items)
            y = torch.tensor([sid[c] for _, _, p in items for c in p])
            for g in opt.param_groups:
                g["lr"] = (
                    2e-3
                    * min(1, (step + 1) / 400)
                    * max(0.02, 0.5 * (1 + math.cos(math.pi * min(1, step / total))))
                )
            logp = F.log_softmax(model(ids, accent), -1).transpose(0, 1)
            loss = F.ctc_loss(
                logp, y, lengths, torch.tensor([len(p) for _, _, p in items]), zero_infinity=True
            )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
        model.eval()
        right = edits = sounds = 0
        with torch.no_grad():
            for i in range(0, len(test), 256):
                items = test[i : i + 256]
                ids, accent, lengths = batch(items)
                best = model(ids, accent).argmax(-1)
                for (_, _, p), row, n in zip(items, best.tolist(), lengths.tolist(), strict=True):
                    got = "".join(table[s] for s in collapse(row[:n]))
                    right += got == p
                    edits += distance(got, p)
                    sounds += len(p)
        model.train()
        result = {
            "epoch": epoch + 1,
            "train_words": len(train),
            "test_words": len(test),
            "words_right": round(right / len(test), 4),
            "sound_error_rate": round(edits / sounds, 4),
            "minutes": round((time.time() - t0) / 60, 1),
        }
        print(result, float(loss.detach()), flush=True)
    model.eval()
    torch.onnx.export(
        model, (torch.ones(1, 7, dtype=torch.long), torch.zeros(1, dtype=torch.long)), str(folder / "g2p.onnx"), dynamo=False, opset_version=17,
        input_names=["letters", "accent"], output_names=["scores"], dynamic_axes={"letters": {1: "n"}},
    )  # fmt: skip
    (folder / "g2p.json").write_text(
        json.dumps({"letters": LETTERS, "sounds": table, "held_out": result}, ensure_ascii=False, indent=1)
    )


def distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


if __name__ == "__main__":
    main()
