"""Fit the conversation step as a conditional random field, with gradients (needs PyTorch)."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from fullcast.speakers.decode import CLUES, KEEP, ChainWeights, LineScores, line_totals

START = [1.0, 0.6, 0.4, 1.0, -1.0, 0.0, 0.0, 0.3, 0.0, *[0.5, 0.0, 0.0, 0.0, -0.5, 0.5, -0.5, 0.0, 0.5, 0.3, -0.5, 0.5, 0.2, -0.3, 0.5]]  # fmt: skip
LOW = -1e4


def to_weights(x: list[float]) -> ChainWeights:
    return ChainWeights(x[0], x[1], x[2], list(x[3:6]), list(x[6:9]), list(x[9 : 9 + len(CLUES)]))


def chains(scores: list[LineScores], gold: dict[int, int]) -> list[list[tuple[LineScores, int | None]]]:
    out: list[list[tuple[LineScores, int | None]]] = []
    for i, s in enumerate(scores):
        if s.gap > 12 or not out:
            out.append([])
        out[-1].append((s, gold.get(i)))
    return out


def pack(all_chains: list[list[tuple[LineScores, int | None]]]) -> dict[str, torch.Tensor]:
    """Pad chains of similar length into one block. Short pieces of 60 lines keep the block small."""
    pieces = [c[i : i + 60] for c in all_chains for i in range(0, len(c), 60)]
    b, t = len(pieces), max(map(len, pieces))
    z: dict[str, torch.Tensor] = {
        "people": torch.full((b, t, KEEP), -1), "score": torch.full((b, t, KEEP), LOW), "clue": torch.zeros(b, t, KEEP, len(CLUES)),
        "same": torch.zeros(b, t, 2), "gap": torch.zeros(b, t, dtype=torch.long), "gold": torch.full((b, t), -1), "real": torch.zeros(b, t, dtype=torch.bool),
    }  # fmt: skip
    start = to_weights(START)
    for i, piece in enumerate(pieces):
        for j, (s, g) in enumerate(piece):
            if not s.people:
                z["score"][i, j, 0] = 0
                z["real"][i, j] = True
                continue
            totals = line_totals(s, start)
            order = sorted(range(len(s.people)), key=lambda k: -totals[k])[:KEEP]
            for k, o in enumerate(order):
                z["people"][i, j, k] = s.people[o]
                z["score"][i, j, k] = s.scores[o]
                z["clue"][i, j, k] = torch.tensor(s.clues[o])
                if s.people[o] == g:
                    z["gold"][i, j] = k
            z["same"][i, j] = torch.tensor([s.same1, s.same2])
            z["gap"][i, j] = min(s.gap, 2) if s.gap <= 12 else 3
            z["real"][i, j] = True
    return z


def log_partition(z: dict[str, torch.Tensor], x: torch.Tensor, clamp: bool) -> torch.Tensor:
    u = x[0] * z["score"].clamp(min=LOW) + (z["clue"] * x[9:]).sum(-1)
    if clamp:
        g = z["gold"]
        one = F.one_hot(g.clamp(min=0), KEEP).bool()
        u = torch.where((g >= 0)[..., None] & ~one, torch.full_like(u, LOW), u)
    p = z["people"]
    same, back = torch.cat([x[3:6], x[:1] * 0]), torch.cat([x[6:9], x[:1] * 0])
    near = (z["gap"] < 3).float()
    a = (x[1] * z["same"][..., 0] + same[z["gap"]]) * near
    b = (x[2] * z["same"][..., 1] + back[z["gap"]]) * near
    _n, t = p.shape[:2]
    if t == 1:
        return torch.logsumexp(u[:, 0], -1)
    eq1 = ((p[:, 0, :, None] == p[:, 1, None]) & (p[:, 1, None] >= 0)).float()
    alpha = u[:, 0, :, None] + u[:, 1, None] + a[:, 1, None, None] * eq1
    total = torch.where(z["real"][:, 1], torch.logsumexp(alpha.flatten(1), -1), torch.logsumexp(u[:, 0], -1))
    for j in range(2, t):
        eq1 = ((p[:, j - 1, :, None] == p[:, j, None]) & (p[:, j, None] >= 0)).float()
        eq2 = ((p[:, j - 2, :, None] == p[:, j, None]) & (p[:, j, None] >= 0)).float()
        step = (
            alpha[:, :, :, None]
            + a[:, j, None, None, None] * eq1[:, None]
            + b[:, j, None, None, None] * eq2[:, :, None]
        )
        alpha = torch.logsumexp(step, 1) + u[:, j, None]
        total = torch.where(z["real"][:, j], torch.logsumexp(alpha.flatten(1), -1), total)
    return total


def fit(data: list[tuple[list[LineScores], dict[int, int]]], steps: int = 120) -> list[float]:
    z = pack([c for s, g in data for c in chains(s, g)])
    start = torch.tensor(START)
    x = start.clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=0.05)
    count = float((z["gold"] >= 0).sum())
    for _ in range(steps):
        opt.zero_grad()
        loss = (log_partition(z, x, False) - log_partition(z, x, True)).sum() / count + 0.001 * (
            (x - start) ** 2
        ).sum()
        loss.backward()
        opt.step()
    return [round(float(v), 4) for v in x.detach()]
