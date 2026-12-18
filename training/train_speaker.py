"""Train the speaker model on the PDNC training novels. Resumes from its last checkpoint.

usage: python training/train_speaker.py --out work/speaker [--epochs 3] [--minutes 8.5] [--encoder NAME]

Only training novels are read. Validation is scored by bench/phase2_validate.py.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import random
import shutil
import time
from pathlib import Path

import checkpoint
import psutil
import torch
from rename import Renamer, rename_stream
from speaker_model import ENCODER, SpeakerModel, make_tokenizer, marker_ids
from torch.nn import functional as F

from fullcast.data.pdnc import load_novel
from fullcast.data.split import novels
from fullcast.eval.lines import label_lines
from fullcast.speakers.evidence import Evidence
from fullcast.speakers.windows import build_streams, make_window, name_encoder, plan_windows


def prepare(names, purpose, encode, vocab):
    books = []
    for n in names:
        g = load_novel(n, purpose)
        lab = label_lines(g)
        ev = Evidence(g.text, lab.book.paragraphs, lab.parts, g.people())
        books.append((lab.speakers, ev, build_streams(ev, encode, vocab), name_encoder(ev, encode)))
    return books


def epoch_windows(books, vocab, rng, budget):
    out = []
    for b, (_, _, streams, _) in enumerate(books):
        for s in streams:
            left, right = rng.randint(60, 200), rng.randint(30, 110)
            out.extend((b, s, w) for w in plan_windows(s, budget, left, right, overlap=False))
    rng.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minutes", type=float, default=1e9)
    ap.add_argument("--encoder", default=ENCODER)
    ap.add_argument("--budget", type=int, default=400)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--rename", type=float, default=0.0, help="share of windows whose characters get new names"
    )
    ap.add_argument(
        "--start-from", type=Path, help="weights of an earlier run to continue from with a fresh schedule"
    )
    ap.add_argument(
        "--start-from", type=Path, help="weights of an earlier run to continue from with a fresh schedule"
    )
    a = ap.parse_args()
    started = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    _, vocab, encode = make_tokenizer(a.encoder)
    torch.manual_seed(a.seed)
    model = SpeakerModel(marker_ids(vocab), a.encoder)
    head = [p for n, p in model.named_parameters() if not n.startswith("encoder") and p.requires_grad]
    body = [p for n, p in model.named_parameters() if n.startswith("encoder") and p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": body, "lr": a.lr}, {"params": head, "lr": a.lr * 10}], weight_decay=0.01, foreach=False
    )
    ckpt, step, epoch, at = a.out / "last", 0, 0, 0
    if a.start_from:
        checkpoint.load_weights(a.start_from, model)
    if a.start_from:
        checkpoint.load_weights(a.start_from, model)
    if saved := checkpoint.load(ckpt, model, opt):
        step, epoch, at = saved["step"], saved["epoch"], saved["at"]
    books = prepare(novels("train"), "training", encode, vocab)
    log = (a.out / "log.jsonl").open("a", encoding="utf-8")
    total = a.epochs * len(epoch_windows(books, vocab, random.Random(1), a.budget)) // a.batch
    base = [g["lr"] if step == 0 else lr for g, lr in zip(opt.param_groups, (a.lr, a.lr * 10), strict=False)]
    print(f"{total} steps planned, starting at {step} (epoch {epoch}, batch {at})", flush=True)

    def save(epoch, at):
        ctypes.CDLL("libc.so.6").malloc_trim(0)
        checkpoint.save(ckpt, model, opt, step=step, epoch=epoch, at=at)

    model.train()
    run = [0.0, 0, 0]
    last_save = time.time()
    while epoch < a.epochs:
        rng = random.Random(f"{a.seed}-{epoch}")
        windows = epoch_windows(books, vocab, rng, a.budget)
        batches = [windows[i : i + a.batch] for i in range(0, len(windows), a.batch)]
        while at < len(batches):
            wrng = random.Random(f"{a.seed}-{epoch}-{at}")
            warm = min(1.0, (step + 1) / (0.06 * total))
            scale = warm * max(0.02, 0.5 * (1 + math.cos(math.pi * min(1, step / max(1, total)))))
            for g, lr in zip(opt.param_groups, base, strict=False):
                g["lr"] = lr * scale
            for b, s, span in batches[at]:
                gold, ev, _, names = books[b]

                def order(p, wrng=wrng):
                    p = list(p)
                    wrng.shuffle(p)
                    return p

                if wrng.random() < a.rename:
                    new = Renamer(wrng)
                    s = rename_stream(s, span[0], span[1], ev.text, encode, new)
                    span = (0, len(s.tokens), 0, 0)

                    def names(p, ev=ev, new=new):
                        who = ev.people[p]
                        tail = " narrator I" if who.narrator else ""
                        return encode([f" {new.text(who.name[:40])} {who.gender}{tail}"])[0][:10]

                w = make_window(ev, s, span, vocab, names, order)
                slot = {p: i for i, p in enumerate(w.candidates)}
                y = torch.tensor([slot.get(gold[n], -100) for n in w.lines])
                feats = torch.tensor([ev.features(n, w.candidates) for n in w.lines])
                if wrng.random() < 0.15:  # learn to read the text even when a hand-made clue is missing
                    feats = feats * (torch.rand(feats.shape[-1]) > 0.5)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    scores, pair = model(
                        torch.tensor(w.ids),
                        torch.tensor(w.opens),
                        torch.tensor(w.closes),
                        torch.tensor(w.slots),
                        feats,
                    )
                scores, pair = scores.float(), pair.float()
                loss = F.cross_entropy(scores, y, ignore_index=-100, reduction="sum") / 8
                spk = [gold[n] for n in w.lines]
                for back in (1, 2):
                    known = [
                        j for j in range(back, len(spk)) if spk[j] is not None and spk[j - back] is not None
                    ]
                    if known:
                        t = torch.tensor([float(spk[j] == spk[j - back]) for j in known])
                        loss = (
                            loss
                            + 0.3
                            * F.binary_cross_entropy_with_logits(pair[known, back - 1], t, reduction="sum")
                            / 8
                        )
                (loss / len(batches[at])).backward()
                ok = y >= 0
                run[0] += float(loss.detach())
                run[1] += int((scores.argmax(-1) == y)[ok].sum())
                run[2] += int(ok.sum())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
            opt.step()
            opt.zero_grad()
            step += 1
            at += 1
            if step % 25 == 0 or step < 4:
                row = {
                    "step": step,
                    "epoch": epoch,
                    "loss": round(run[0] / 25 / a.batch, 4),
                    "train_acc": round(run[1] / max(1, run[2]), 4),
                    "rss_gb": round(psutil.Process().memory_info().rss / 1e9, 2),
                    "minutes": round((time.time() - started) / 60, 1),
                }
                print(row, flush=True)
                log.write(json.dumps(row) + "\n")
                log.flush()
                run = [0.0, 0, 0]
            if time.time() - last_save > 480:
                save(epoch, at)
                last_save = time.time()
            if time.time() - started > a.minutes * 60:
                save(epoch, at)
                print("time is up, saved")
                return
        epoch, at = epoch + 1, 0
        save(epoch, at)
        shutil.copytree(
            ckpt,
            a.out / f"epoch{epoch}",
            ignore=shutil.ignore_patterns("a*.npy", "b*.npy"),
            dirs_exist_ok=True,
        )
    print("finished")


if __name__ == "__main__":
    main()
