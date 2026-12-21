# Quality Control and Export (Phase 7)

Phase 7 checks rendered speech for missing/wrong words, voice drift, uneven loudness, and clicks, then exports `.m4b` audiobooks (with chapter markers, title, author, and cover), per-chapter `.mp3` files, and exact line timings JSON.

> **Note on Phase 6:** Phase 6 (Strong emotion) is **postponed**. Phase 7 runs directly on Phase 5 narration output (`kokoro-v1.0.int8.onnx`) with no Chatterbox dependency.

## Modules

- **`src/fullcast/qc/repair.py`:** Active-speech RMS loudness measurement/normalisation (target `-20 dB`, peak limit `0.95`) and isolated click detection/linear interpolation repair.
- **`src/fullcast/qc/words.py`:** Text normalisation, Levenshtein word error rate, `WhisperChecker` (always passes a **16 kHz float32 numpy array** to `faster-whisper`, never a file path), and `check_and_retry()` (retries bad lines with slight pace/seed variation and keeps the lowest-WER take).
- **`src/fullcast/qc/consistency.py`:** Per-character voiceprint centroid comparison with WeSpeaker ResNet34 (`voxceleb_resnet34_LM.onnx`), flagging outlier lines below threshold.
- **`src/fullcast/export/audiobook.py`:** `find_ffmpeg()` (PATH or bundled `imageio-ffmpeg` in `.venv`), pure-stdlib PNG cover generator, `write_timings()`, `export_chapter_mp3()` (64 kbps mono 24 kHz), and `export_m4b()` (AAC with FFMETADATA chapters, title, author, and embedded cover).

## 5-book full-chapter results (`bench/results/phase7_qc.json`)

Measured on **2026-12-21** on the **Windows 10 Home laptop** (`6 cores, AMD64, Windows`, **AMD Ryzen 5 4500U with Radeon Graphics**), using 1 full chapter from each of 5 PDNC non-test books (`tiny.en`, `int8`, 16 kHz numpy array). Sample exports live under `work/phase7_exports/` (gitignored).

| Book | Chapter | Pieces | Audio | Word accuracy | Mean WER | Flagged / Improved | Voice consistency mean (min) | Final loudness | Spread before → after | Clicks repaired | MP3 | M4B |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PrideAndPrejudice` | CHAPTER XII. | 21 | 245.1 s | **95.9%** | 0.0415 | 1 / 0 | **0.949** (0.662) | -19.93 dB | 0.0 → 0.0 dB | 29 | 2.0 MB | 2.1 MB |
| `Persuasion` | Chapter 24 | 47 | 572.3 s | **95.1%** | 0.0494 | 1 / 0 | **0.951** (0.466) | -19.92 dB | 0.0 → 0.0 dB | 78 | 4.6 MB | 4.9 MB |
| `ARoomWithAView` | Chapter XX: The End of the Middle Ages | 108 | 525.6 s | **91.4%** | 0.0856 | 11 / 2 | **0.852** (0.442) | -19.90 dB | 1.0 → 0.0 dB | 109 | 4.2 MB | 4.5 MB |
| `WhereAngelsFearToTread` | Chapter 9 | 126 | 836.6 s | **90.8%** | 0.0924 | 10 / 1 | **0.846** (0.468) | -19.87 dB | 0.0 → 0.0 dB | 118 | 6.7 MB | 7.1 MB |
| `AlicesAdventuresInWonderland` | CHAPTER III. A Caucus-Race and a Long Tale | 144 | 561.2 s | **92.6%** | 0.0745 | 5 / 0 | **0.832** (0.335) | -19.72 dB | 1.0 → 0.0 dB | 77 | 4.5 MB | 4.8 MB |
| **Mean** | — | — | — | **93.1%** | — | — | **0.886** | — | — | — | — | — |

## What to judge by ear

Automated checks cannot hear audio. A listener still needs to judge:
- Whether click repair introduces any dulling on sharp consonants (plosives/sibilants).
- Whether lines flagged by `tiny.en` are real mispronunciations or just ASR errors on nineteenth-century words/names.
- Whether the exported `.m4b` chapters seek cleanly and sound consistent in loudness in your audiobook player.
