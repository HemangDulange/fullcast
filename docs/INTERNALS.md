# How Fullcast Works (Internals)

A plain-English tour from raw book file to finished audiobook.

## 1. Reading the book (`src/fullcast/text/`)
`importers.py` opens TXT and EPUB files, rejects DRM-protected archives, splits chapters and paragraphs, detects single vs double quotation styles, joins split quotes (like `"Yes," said he, "I agree."`), and separates spoken dialogue from thoughts and mentions.

## 2. Finding who said every line (`src/fullcast/speakers/`)
- `characters.py` and `names.py` build a character list with aliases and titles (`Mr. Bennet`, `Bennet`, `Elizabeth`, `Lizzy`).
- `model.py` runs a quantised `Ettin-150m` ONNX ranker across ~500-token windows so one pass scores many lines at once.
- `decode.py` runs a conversation-level step (turn-taking, direct `"said Tom"` clues, and reader-confirmed corrections) and produces a calibrated confidence score per line.

## 3. Finding how they feel (`src/fullcast/emotion/`)
- `context.py` gathers the line, narration before/after it, the speech verb, and prior lines.
- `model.py` runs a quantised `DeBERTa-v3` ONNX model outputting probabilities over 8 emotions (`neutral`, `angry`, `sad`, `happy`, `afraid`, `surprised`, `tender`, `sarcastic`) plus a raw strength.
- `scene.py` blends each line with the speaker's last feeling, recent scene mood, and speaker-listener bond, falling back to `neutral` when uncertain.

## 4. Casting voices (`src/fullcast/casting/`)
- `traits.py` collects text evidence for gender, age, and manner from narration around mentions.
- `voice_bank.json` stores pitch, pace, and WeSpeaker voiceprints for 122 Kokoro synthetic voices and same-gender/accent 50/50 blends (measured by `bench/measure_voices.py`).
- `cast.py` minimises `fit_cost + talk_weight * voice_similarity` deterministically so frequent conversation partners sound distinct. Saved `cast.json` files never change by themselves and carry forward into sequels.

## 5. Narration & pronunciation (`src/fullcast/speech/`)
- `spoken.py` expands abbreviations (`Mr.`, `Mrs.`, `Dr.`, `St.`, `Esq.`), initials, decimals, times, and 19th-century spellings so full stops only remain at real sentence ends.
- `phonemes.py` uses `misaki` (Apache-2.0, avoiding GPL-3.0 `espeak-ng`) plus our custom `g2p.onnx` spelling-to-sound model (trained on Kaggle) for unknown names.
- `dictionary.py` keeps per-book reader overrides separate from newly detected fallback words.
- `script.py` inserts silence durations based on punctuation, speaker changes, and tags (`AFTER_TAG_COMMA = 0.10 s`).
- `expression.py` edits Kokoro's planned pitch curve before audio exists, keeping pace changes within ±12%.
- `kokoro.py` and `render.py` run the split Kokoro model (`plan` then `render`, one part at a time) and cache each line as FLAC keyed by phonemes, voice, delivery, and precision — so stop/resume is exact and changing one voice regenerates only that character's lines.

## 6. Strong emotion (`src/fullcast/speech/strong_emotion.py`)
Uses `onnx-community/chatterbox-ONNX` (`q4` LM) in **Fast mode only** (because `conditional_decoder.onnx` alone peaks at 813.8 MB, exceeding the 700 MB Low Memory limit). Reference clips come strictly from the character's own Kokoro voice, `resemble-perth` implicit watermarking is always enforced, and `select_best_take()` falls back to Phase 5 audio if no take passes word and voice-similarity checks.

## 7. Quality control & export (`src/fullcast/qc/`, `src/fullcast/export/`)
- `repair.py` removes isolated amplitude spikes (clicks) and evens out active-speech RMS loudness toward `-20 dB`.
- `words.py` passes **16 kHz float32 arrays** to `faster-whisper` (`tiny.en`) and retries lines whose word error rate exceeds threshold.
- `consistency.py` compares each line's WeSpeaker embedding to the character's centroid to flag voice drift.
- `audiobook.py` encodes 64 kbps mono MP3 chapters, `.m4b` audiobooks (with chapter markers, title, author, and PNG cover), and JSON line timings.

## 8. Local web app & public demo (`src/fullcast/app/`, `web/`, `demo/`)
- `server.py` is a stdlib `ThreadingHTTPServer` bound strictly to `127.0.0.1` (43 MB peak memory) with byte-range audio streaming.
- `web/` provides the 6-step studio UI (Import, Cast, Who said this?, Emotions, Generate, Listen & Export).
- `demo/` is a standalone static Vite site (`base: "/fullcast/"`) hosting 5 public-domain scenes (2.85 MB total MP3 audio) and a 20-clip blind listening test exporting `emotion-ratings.json`.
