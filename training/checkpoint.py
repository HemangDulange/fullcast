"""Checkpoints that do not need spare memory.

A checkpoint of a 150-million-parameter model with its optimiser is 1.8 GB. Written in one go, the file data
waiting for the disk counts against the machine's memory limit and the trainer gets killed. Here every
tensor goes to its own flushed file, and the finished folder replaces the old one in a single step.
"""

import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch


def _write(path: Path, t: torch.Tensor) -> None:
    with path.open("wb") as fh:
        np.save(fh, t.detach().cpu().numpy())
        fh.flush()
        os.fsync(fh.fileno())
        os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def save(folder: Path, model, opt, **numbers) -> None:
    new = folder.with_name(folder.name + ".new")
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir(parents=True)
    for i, t in enumerate(model.state_dict().values()):
        _write(new / f"m{i}.npy", t)
    steps = {}
    for i, p in enumerate(q for g in opt.param_groups for q in g["params"]):
        s = opt.state.get(p)
        if s:
            _write(new / f"a{i}.npy", s["exp_avg"])
            _write(new / f"b{i}.npy", s["exp_avg_sq"])
            steps[i] = float(s["step"])
    (new / "numbers.json").write_text(json.dumps({**numbers, "steps": steps}))
    old = folder.with_name(folder.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if folder.exists():
        folder.rename(old)
    new.rename(folder)
    shutil.rmtree(old, ignore_errors=True)


def load(folder: Path, model, opt) -> dict:
    """Restore in place, one tensor at a time. Returns the saved numbers, or {} without a checkpoint."""
    if not folder.exists():
        old = folder.with_name(folder.name + ".old")
        if not old.exists():
            return {}
        old.rename(folder)
    numbers = json.loads((folder / "numbers.json").read_text())
    load_weights(folder, model)
    for i, p in enumerate(q for g in opt.param_groups for q in g["params"]):
        if str(i) in numbers["steps"]:
            opt.state[p] = {
                "step": torch.tensor(numbers["steps"][str(i)]),
                "exp_avg": torch.from_numpy(np.load(folder / f"a{i}.npy")),
                "exp_avg_sq": torch.from_numpy(np.load(folder / f"b{i}.npy")),
            }
    return numbers


def load_weights(folder: Path, model) -> None:
    with torch.no_grad():
        for i, t in enumerate(model.state_dict().values()):
            t.copy_(torch.from_numpy(np.load(folder / f"m{i}.npy")))
