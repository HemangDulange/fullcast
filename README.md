# Fullcast

Turn a novel into a full-cast audiobook — locally, privately, and free. Fullcast detects who speaks every line, infers how they feel, casts distinct voices optimised over the conversation network, narrates with Kokoro-82M (plus optional Chatterbox strong emotion in Fast mode), checks word accuracy and voice consistency, and exports `.m4b`, MP3 chapters, and exact line timings.

**Live demo & blind listening test:** https://hemangdulange.github.io/fullcast/

> **Rights & DRM:** Use Fullcast only for books you have the right to use. It refuses DRM-protected files and never removes or bypasses DRM. Only Kokoro's own synthetic voices and blends are used — never cloning of real people.

## Architecture

```mermaid
flowchart LR
    A["TXT / EPUB Book"] --> B["Import & Quotes\n(text/)"]
    B --> C["Speaker Attribution\n(Ettin-150m ONNX + Chain)"]
    C --> D["Emotion & Scene\n(DeBERTa-v3 ONNX)"]
    C --> E["Voice Casting\n(WeSpeaker Distance Optimiser)"]
    D --> F["Narration Script & G2P\n(misaki + g2p.onnx)"]
    E --> F
    F --> G["Kokoro-82M Split ONNX\n(plan -> pitch -> render)"]
    G --> H["Optional Strong Emotion\n(Chatterbox q4, Fast mode + Perth)"]
    H --> I["QC & Repair\n(faster-whisper, WeSpeaker, clicks, RMS)"]
    I --> J["Export (.m4b, .mp3, timings.json)\n& Local Web App (127.0.0.1)"]
```

## Measured results

Every figure below comes directly from a committed file in `bench/results/` (or `models/g2p/g2p.json`).

| Metric | Result | Machine / Source |
|---|---|---|
| Quote detection (8 test novels) | **99.7%** recall, **96.4%** precision (overlap) | 2-core Linux — `bench/results/phase1.json` |
| Speaker accuracy (8 test novels, cast given) | **76.1%** (95% CI 68.6–84.3%) vs 67.4% NovelGraph, 47.2% nearest name | 2-core Linux — `bench/results/phase2_test.json` |
| Speaker accuracy (8 test novels, own cast) | **72.0%** vs 57.5% NovelGraph | 2-core Linux — `bench/results/phase2_test.json` |
| Speaker accuracy (4 validation novels) | **76.3%** macro (vs 77.1% Linux committed) | Windows 10 Ryzen 5 4500U — `bench/results/windows_check.json` |
| Emotion, held-out novels (400 lines, AI-made labels) | **58.3%** acc. (0.533 macro F1) vs 47.0% DeBERTa, 40.0% j-hartmann | Windows 10 Ryzen 5 4500U — `bench/results/phase3_test.json` |
| Emotion, held-out verbs (90 lines, AI-made labels) | **62.2%** acc. (0.587 macro F1) vs **64.4%** DeBERTa (target missed), 47.8% j-hartmann | Windows 10 Ryzen 5 4500U — `bench/results/phase3_test.json` |
| Casting, within-scene voice distance (4 validation novels) | **0.941** vs **0.654** random (**+0.287** mean delta) | Windows 10 Ryzen 5 4500U — `bench/results/phase4_casting.json` |
| Spelling-to-sound (`models/g2p/g2p.json`, 4,000 test words) | **72.1%** words right, **5.3%** sound error rate | Kaggle (epoch 8, 113.6 min) |
| Voice similarity across emotions (4 voices) | Own mean **0.729–0.855** vs other **0.104–0.154** (all closest to self) | Windows 10 Ryzen 5 4500U — `bench/results/phase5_voice_similarity.json` |
| QC & export (5 full public-domain chapters) | **93.1%** mean word acc. (`tiny.en`), **0.886** mean voice consistency, **-19.72 to -19.93 dB** | Windows 10 Ryzen 5 4500U — `bench/results/phase7_qc.json` |
| Peak memory (Low Memory limit 700 MB / Fast limit 1200 MB) | Speakers **472–505 MB** (Linux); Emotion **653–654 MB** (Win); Phonemize **490 MB** / Kokoro **288 MB** (`int8`) / **431 MB** (`fp32`); App server **43 MB**; Chatterbox `conditional_decoder` **813.8 MB** (Fast mode only) | `bench/results/*_memory.json` |
| Demo audio budget | **2.85 MB** across 30 MP3 files (limit 50 MB) | `demo/public/audio/` (`tests/test_demo.py`) |

> **Honest note on emotion labels:** The Phase 3 evaluation set (`bench/data/emotion_lines.jsonl`) was labelled by an AI (Claude), not by human annotators.

## Quick start

Requires Python 3.11+ and Git (no GPU or API keys needed).

### Linux / macOS
```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev,speakers]"
.venv/bin/fullcast import book.epub
```

### Windows 10/11 (PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,speakers]"
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\fullcast.exe import book.epub
```

### Commands
- `fullcast import BOOK` — inspect chapters, paragraphs, and quote styles in a TXT or EPUB book.
- `fullcast speakers BOOK [--out FILE]` — attribute every spoken line to a character (CSV).
- `fullcast emotions BOOK [--out FILE]` — predict emotion, strength, and confidence per line (CSV).
- `fullcast cast BOOK [--out FILE] [--earlier PREQUEL.cast.json]` — assign voices and save `cast.json`.
- `fullcast app [--port 8765]` — launch the local web studio at `http://127.0.0.1:8765`.
- `fullcast fetch pdnc` — download the PDNC dataset for benchmarks.
- `fullcast fetch models` — download & SHA-256 verify the speaker and emotion model zips from GitHub Releases.

For speech synthesis, install the optional group: `pip install -e ".[speech]"`. See [HANDOFF.md](HANDOFF.md) for manual model placement.

## Verify

```bash
.venv/bin/pytest
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy
```

## Documentation
- [docs/INTERNALS.md](docs/INTERNALS.md) — plain-English pipeline walkthrough
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — generated benchmark tables (do not edit by hand)
- [docs/SPEAKERS.md](docs/SPEAKERS.md) · [docs/EMOTION.md](docs/EMOTION.md) · [docs/CASTING.md](docs/CASTING.md) · [docs/NARRATION.md](docs/NARRATION.md) · [docs/STRONG_EMOTION.md](docs/STRONG_EMOTION.md) · [docs/QC_EXPORT.md](docs/QC_EXPORT.md) · [docs/APP.md](docs/APP.md) · [docs/DEMO.md](docs/DEMO.md)
- [docs/INTERVIEW.md](docs/INTERVIEW.md) — 25 technical Q&A tied to source files
- [docs/RESUME.md](docs/RESUME.md) — measured resume bullets
- [docs/LICENSES.md](docs/LICENSES.md) — third-party licences
- [DECISIONS.md](DECISIONS.md) · [PROGRESS.md](PROGRESS.md)

## Licence
Original code is MIT-licensed — see [LICENSE](LICENSE). Third-party models and datasets keep their own licences ([docs/LICENSES.md](docs/LICENSES.md)).
