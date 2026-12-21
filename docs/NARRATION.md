# Narration (Phase 5)

Fullcast turns a cast book into spoken audio line by line using the split **Kokoro-82M** ONNX voice model, with **misaki** + a small custom spelling-to-sound network (`models/g2p`, replacing GPL-3.0 `espeak-ng`), a per-book pronunciation dictionary, everyday emotion shaping, and content-addressed FLAC caching.

## How it works

1. **Text expansion (`src/fullcast/speech/spoken.py`):** Expands titles (`Mr.`, `Mrs.`, `Dr.`, `St.`, `Esq.`), initials, phrases (`i.e.`, `etc.`), numbers, times, decimals, and nineteenth-century spellings before phonemisation so a full stop only remains at real sentence ends.
2. **Spelling-to-sound (`src/fullcast/speech/phonemes.py`, `models/g2p`):** `misaki` handles known words; unknown words (mostly names) fall back to `models/g2p/g2p.onnx`. **Trained on Kaggle** (not retrained locally); held-out score from `models/g2p/g2p.json`:
   - Epoch: `8` (`356,116` train words, `113.6 min`)
   - Test words: `4,000`
   - Words right: **72.1%** (`0.7212`)
   - Sound error rate: **5.3%** (`0.0527`)
3. **Per-book pronunciation dictionary (`src/fullcast/speech/dictionary.py`):** `PronunciationDictionary` stores reader overrides (respellings like `"chuses": "chooses"` or direct phonemes like `"Lucas": "/lˈukəs/"`) separately from newly detected fallback words, so editing a word never gets overwritten.
4. **Script & pauses (`src/fullcast/speech/script.py`):** Splits chapters into speaking pieces with explicit silence durations (`AFTER_TAG_COMMA = 0.10 s`, `IN_SENTENCE = 0.16 s`, `SENTENCE = 0.34 s`, `NEW_SPEAKER = 0.45 s`, `PARAGRAPH = 0.60 s`, `TITLE = 1.1 s`, `SCENE = 1.4 s`, `CHAPTER = 2.0 s`). Fixed a bug where `y.text[:1].islower()` inspected a closing quote mark `”` instead of the tag's first letter.
5. **Everyday emotion (`src/fullcast/speech/expression.py`):** Edits Kokoro's planned pitch curve before audio exists, then applies subtle loudness, brightness, and breath shaping. Pace stays within ±12% (`MAX_PACE_CHANGE = 0.12`).
6. **Split model & cache (`src/fullcast/speech/kokoro.py`, `render.py`):** Kokoro is split into `plan` and `render` ONNX files for both `int8` (Low Memory) and `fp32` (Fast), loading one part at a time (`one_part=True`). Each piece is cached as a 24 kHz mono FLAC keyed by phonemes, voice parts, delivery settings, and precision, so stop/resume is bit-for-bit identical and changing one character's voice regenerates only that character's lines.

## Measured results (Windows 10 Home, AMD Ryzen 5 4500U with Radeon Graphics)

### Voice similarity across emotions (`bench/results/phase5_voice_similarity.json`)

Measured with `kokoro-v1.0.int8.onnx` (split) and WeSpeaker `voxceleb_resnet34_LM.onnx`. Each character's emotional lines (`angry`, `sad`, `happy`, `afraid` at strength `0.8`) are compared against their neutral line and against the other three characters:

| Character | Voice | Own mean | Own min | Other mean | Margin | Closest always self |
|---|---|---:|---:|---:|---:|---|
| Narrator | `bm_george` | **0.855** | 0.836 | 0.104 | **+0.751** | Yes |
| Mr. Bennet | `am_adam` | **0.729** | 0.576 | 0.154 | **+0.576** | Yes |
| Elizabeth | `bf_emma` | **0.821** | 0.759 | 0.139 | **+0.682** | Yes |
| Mrs. Bennet | `af_sarah` | **0.786** | 0.713 | 0.129 | **+0.657** | Yes |

### Memory in Low Memory and Fast modes (`bench/results/narration_memory.json`)

Measured in a fresh subprocess per stage on the Windows 10 laptop (`6 cores, AMD64, Windows`). Running `Phonemizer` (spaCy + misaki + `g2p.onnx`) and `Kokoro int8` together in **one** Python process peaked at **708 MB** (8 MB over the 700 MB Low Memory limit because freed heap pages remain resident). Running phonemisation and synthesis in separate subprocesses stays comfortably under both limits:

| Stage / Mode | Precision | Peak memory | Limit | Time (4 lines, ~23 s audio) |
|---|---|---:|---:|---:|
| Phonemisation (`Phonemizer`) | `g2p.onnx` + spaCy | **490 MB** | 700 MB | 5.3 s |
| Synthesis — Low Memory | `int8` (`one_part=True`) | **288 MB** | 700 MB | 19.8 s |
| Synthesis — Fast | `fp32` (`one_part=True`) | **431 MB** | 1200 MB | 15.1 s |

## End-to-end sample chapter

*Pride and Prejudice* Chapter 1 was rendered end-to-end to `work/pride_ch1.flac` (gitignored, 264.2 s audio, 49 pieces, 0 extra-stop warnings).

## What to judge by ear

Automated checks cannot hear audio. A listener still needs to judge:
- Pronunciations of character/place names (`Bennet`, `Netherfield`, `Bingley`, `Lucas`, `Lizzy`, `chuses`).
- Whether titles like `Mr. Bennet` and `Mrs. Long` flow smoothly with no false pauses.
- Whether dialogue pauses and tags (`"Wait!" she cried.`) feel natural.
- Whether everyday emotion shaping (especially `afraid`, which had the lowest voice-similarity min of `0.576` on `am_adam`) still sounds natural and like the same character.
