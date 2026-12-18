# Fullcast

Fullcast is being built to turn a novel into a full-cast audiobook: every character gets their own voice, and everything runs locally and free.

**Status: in progress, 2 of 10 phases finished.** It can read a book, find every spoken line and work out who says it. It does not make audio yet. See [PROGRESS.md](PROGRESS.md).

Use Fullcast only for books you have the right to use. It refuses files protected by DRM and never removes or bypasses it.

## Set up

Needs Python 3.11 or newer and git.

```
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

On Windows, use `.venv\Scripts\pip` and the same folder for the commands below.

## Use

```
.venv/bin/fullcast import book.epub
```

This prints the chapters, paragraphs and quoted lines found in a TXT or EPUB book. Finding the speakers needs the trained model; [docs/SPEAKERS.md](docs/SPEAKERS.md) explains how it works and how to build it.

## Check

```
.venv/bin/fullcast fetch pdnc
.venv/bin/pytest
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy
```

`fetch pdnc` downloads the annotated novels. Without them, the tests that need them are skipped.

## Results so far

[docs/BENCHMARKS.md](docs/BENCHMARKS.md) has quote detection and the two speaker baselines, measured on novels that are split by book. No test author appears in the training novels.

[DECISIONS.md](DECISIONS.md) explains the choices, and [docs/LICENSES.md](docs/LICENSES.md) lists every dataset and component.
