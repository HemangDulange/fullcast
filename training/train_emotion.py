"""Fine-tune the emotion model. Resumes from its last checkpoint.

usage: python training/train_emotion.py --out work/emotion [--epochs 2] [--encoder NAME]

Training data: narrator-labelled novel lines (emotion_data.py) and GoEmotions. The AI-labelled "tuning"
lines of the test set are used only to choose between checkpoints and to fit calibration, never as
gradient data; the held-out novels and verbs are not read here at all.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import random
import re
import shutil
import time
from collections import Counter
from pathlib import Path

import checkpoint
import goemotions
import torch
from emotion_data import HELD_OUT_VERBS, OUT, contrast_lines
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from fullcast.emotion import EMOTIONS
from fullcast.emotion.prompt import render

ENCODER = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"  # MIT licence
FROZEN_LAYERS = 4
ROOT = Path(__file__).resolve().parents[1]
SWAPS = [
    v
    for v in [
        "said",
        "cried",
        "replied",
        "answered",
        "asked",
        "returned",
        "added",
        "continued",
        "called",
        "muttered",
        "observed",
        "went",
        "on",
        "remarked",
    ]
    if v not in HELD_OUT_VERBS
]


class EmotionModel(nn.Module):
    def __init__(self, name: str = ENCODER):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name, dtype=torch.float32)
        # The word table is half the model. Freezing it and the lowest layers keeps training in memory.
        self.encoder.embeddings.requires_grad_(False)
        for layer in self.encoder.encoder.layer[:FROZEN_LAYERS]:
            layer.requires_grad_(False)
        h = self.encoder.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(h * 2, 256), nn.GELU(), nn.Dropout(0.1))
        self.kind = nn.Linear(256, len(EMOTIONS))
        self.strength = nn.Linear(256, 1)

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()
        mask = attention_mask[..., None].float()
        pooled = torch.cat([h[:, 0], (h * mask).sum(1) / mask.sum(1)], -1)
        z = self.head(pooled)
        return self.kind(z), torch.sigmoid(self.strength(z))[:, 0]


def vary(r: dict, rng: random.Random) -> tuple[str, str]:
    """One random view of a training line: the telling phrase removed, the verb swapped, context dropped."""
    before, after, previous = r["before"], r["after"], r["previous"]
    if r["cue"] and rng.random() < 0.5:
        before, after = (re.sub(re.escape(r["cue"]), "", s, count=1) for s in (before, after))
        after = re.sub(r"\s+([,.;])", r"\1", re.sub(r"\s{2,}", " ", after))
    if r["word"] and rng.random() < 0.4:
        new = "said" if rng.random() < 0.6 else rng.choice(SWAPS)
        rx = re.compile(rf"\b{re.escape(r['word'])}\b")
        if rx.search(after[:60]):
            after = rx.sub(new, after, count=1)
        elif rx.search(before[-80:]):
            before = before[:-80] + rx.sub(new, before[-80:], count=1)
    if rng.random() < 0.25:
        previous = []
    if rng.random() < 0.08 and r["book"]:
        before = after = ""
    return render(r["text"], before, after, previous)


def batches(data, tok, size, rng, length=176):
    order = list(range(len(data)))
    rng.shuffle(order)
    for i in range(0, len(order), size * 16):
        chunk = [(vary(data[j], rng), data[j]) for j in order[i : i + size * 16]]
        chunk.sort(key=lambda c: len(c[0][0]) + len(c[0][1]))
        groups = [chunk[k : k + size] for k in range(0, len(chunk), size)]
        rng.shuffle(groups)
        for g in groups:
            enc = tok(
                [c[0][0] for c in g],
                [c[0][1] for c in g],
                truncation="longest_first",
                max_length=length,
                padding=True,
                return_tensors="pt",
            )
            yield (
                enc["input_ids"],
                enc["attention_mask"],
                torch.tensor([EMOTIONS.index(c[1]["emotion"]) for c in g]),
                torch.tensor([c[1]["strength"] for c in g]),
            )


def evaluate(model, tok, rows):
    model.eval()
    probs, strengths = [], []
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        for i in range(0, len(rows), 16):
            views = [render(r["text"], r["before"], r["after"], r["previous"]) for r in rows[i : i + 16]]
            enc = tok(
                [v[0] for v in views],
                [v[1] for v in views],
                truncation="longest_first",
                max_length=200,
                padding=True,
                return_tensors="pt",
            )
            k, s = model(enc["input_ids"], enc["attention_mask"])
            probs.append(k.float().softmax(-1))
            strengths.append(s.float())
    model.train()
    return torch.cat(probs), torch.cat(strengths)


def macro_f1(pred, gold):
    out = {}
    for i, e in enumerate(EMOTIONS):
        tp = int(((pred == i) & (gold == i)).sum())
        p, g = int((pred == i).sum()), int((gold == i).sum())
        out[e] = 2 * tp / (p + g) if p + g else 0.0
    return sum(out.values()) / len(out), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--encoder", default=ENCODER)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--thin", type=int, default=1, help="use every n-th GoEmotions line")
    ap.add_argument("--start-from", type=Path, help="weights of an earlier run to continue from")
    ap.add_argument("--probe", type=int, default=0, help="stop after this many steps (speed test)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    data = (
        [json.loads(x) for x in OUT.read_text(encoding="utf-8").splitlines()]
        + goemotions.rows()[:: a.thin]
        + 6 * contrast_lines()
    )
    tuning = [
        json.loads(x)
        for x in (ROOT / "bench/data/emotion_lines.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    tuning = [r for r in tuning if r["part"] == "tuning"]
    gold = torch.tensor([EMOTIONS.index(r["emotion"]) for r in tuning])
    counts = Counter(r["emotion"] for r in data)
    weight = torch.tensor([(len(data) / 8 / counts[e]) ** 0.5 for e in EMOTIONS])
    tok = AutoTokenizer.from_pretrained(a.encoder)
    model = EmotionModel(a.encoder)
    head = [p for n, p in model.named_parameters() if not n.startswith("encoder")]
    body = [p for p in model.encoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": body, "lr": a.lr}, {"params": head, "lr": a.lr * 15}],
        weight_decay=0.01,
        foreach=False,
    )
    total = a.epochs * math.ceil(len(data) / a.batch)
    ckpt, step, epoch = a.out / "last", 0, 0
    if a.start_from:
        checkpoint.load_weights(a.start_from, model)
    if saved := checkpoint.load(ckpt, model, opt):
        step, epoch = saved["step"], saved["epoch"]
    print(len(data), "lines", dict(counts), total, "steps", flush=True)
    t0, run, best = time.time(), [0.0, 0, 0], -1.0
    if (a.out / "best.json").exists():
        best = json.loads((a.out / "best.json").read_text())["macro_f1"]
    while epoch < a.epochs:
        rng = random.Random(epoch)
        skip = step - epoch * math.ceil(len(data) / a.batch)
        for n, (ids, mask, y, s) in enumerate(batches(data, tok, a.batch, rng)):
            if n < skip:
                continue
            scale = min(1, (step + 1) / (0.08 * total)) * max(0.02, 1 - step / total)
            for g, lr in zip(opt.param_groups, (a.lr, a.lr * 15), strict=True):
                g["lr"] = lr * scale
            with torch.autocast("cpu", dtype=torch.bfloat16):
                k, st = model(ids, mask)
            loss = F.cross_entropy(k.float(), y, weight=weight, label_smoothing=0.08) + F.mse_loss(
                st.float(), s
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*body, *head], 1.0, foreach=False)
            opt.step()
            opt.zero_grad()
            step += 1
            run = [run[0] + float(loss.detach()), run[1] + int((k.argmax(-1) == y).sum()), run[2] + len(y)]
            if step % 50 == 0:
                print(
                    step,
                    round(run[0] / 50, 3),
                    round(run[1] / run[2], 3),
                    round((time.time() - t0) / 60, 1),
                    "min",
                    flush=True,
                )
                run = [0.0, 0, 0]
            if a.probe and step >= a.probe:
                return
            if step % 400 == 0 or step == total:
                p, _ = evaluate(model, tok, tuning)
                acc = float((p.argmax(-1) == gold).float().mean())
                f, each = macro_f1(p.argmax(-1), gold)
                print(
                    "tuning",
                    step,
                    round(acc, 3),
                    round(f, 3),
                    {k: round(v, 2) for k, v in each.items()},
                    flush=True,
                )
                ctypes.CDLL("libc.so.6").malloc_trim(0)
                checkpoint.save(ckpt, model, opt, step=step, epoch=epoch)
                if f > best:
                    best = f
                    weights_only = shutil.ignore_patterns("a*.npy", "b*.npy")
                    shutil.copytree(ckpt, a.out / "best", ignore=weights_only, dirs_exist_ok=True)
                    (a.out / "best.json").write_text(
                        json.dumps({"step": step, "accuracy": acc, "macro_f1": f})
                    )
        epoch += 1
    print("finished")


if __name__ == "__main__":
    main()
