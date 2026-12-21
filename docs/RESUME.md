# Resume Bullets (Measured Numbers Only)

## AI / NLP
- Built a CPU-only speaker-attribution pipeline (`Ettin-150m` ONNX + conversation-network decoding) achieving **76.1%** accuracy (95% CI 68.6–84.3%, given cast) and **72.0%** (own cast) on 8 novel-split PDNC test books, beating NovelGraph (**67.4%** / **57.5%**) and nearest-name (**47.2%**) baselines within **472–505 MB** peak RAM.
- Trained and quantised a context-aware `DeBERTa-v3` emotion model over 8 emotions with scene propagation, beating zero-shot DeBERTa (**47.0%**) and j-hartmann (**40.0%**) on 400 AI-labelled held-out novel lines (**58.3%** acc., **92.7%** invariance when swapping clear speech verbs to `"said"`), while honestly reporting a **62.2%** vs **64.4%** gap on held-out verbs.
- Implemented an automated casting optimiser over 122 measured synthetic voices using WeSpeaker ResNet34-LM distances, raising conversation-weighted within-scene voice distance by **+0.287** over 200 random casts per novel (**0.941** vs **0.654**) across 4 validation novels.

## Speech / Audio Engineering
- Replaced GPL-3.0 `espeak-ng` with Apache-2.0 `misaki` plus a custom `g2p.onnx` model (**72.1%** word accuracy, **5.3%** sound error rate on 4,000 held-out words, trained on Kaggle) and abbreviation/pause normalization verified with phoneme and waveform silence tests.
- Split `Kokoro-82M` ONNX into `plan`/`render` subgraphs for pre-synthesis pitch shaping and stage-separated Low Memory execution (**490 MB** phonemize, **288 MB** `int8` / **431 MB** `fp32` synthesis), maintaining **0.729–0.855** own-voice cosine similarity across emotions vs **0.104–0.154** cross-character.
- Built a local QC and export pipeline (`faster-whisper tiny.en` on 16 kHz arrays, WeSpeaker consistency, click repair, RMS loudness leveling, `.m4b`/MP3/JSON export) achieving **93.1%** mean word accuracy and **0.886** mean voice consistency across 5 full public-domain chapters, plus Fast-mode-only `chatterbox-ONNX` q4 gating (**813.8 MB** peak) with verified `resemble-perth` watermarking (`det=1.0`).

## Full-Stack Engineering
- Engineered a local audiobook studio (`127.0.0.1` stdlib HTTP server at **43 MB** peak RAM + Vite/React/TypeScript/CSS frontend) with import, cast editing, keyboard-driven `"Who said this?"` review with neighbour propagation, content-addressed FLAC caching for exact stop/resume, byte-range audio streaming, and dark/light responsive layouts.
- Built a static GitHub Pages public demo (`demo/`, **2.85 MB** total across 30 MP3 files, < 50 MB budget) with 5 public-domain scenes, synced full-cast vs single-narrator switching, character filtering, and a 20-clip blind listening test exporting `emotion-ratings.json`.
- Maintained automated quality gates across Python and TypeScript: `pytest` (**151 passed** on Windows with 1 documented laptop-specific failure), `ruff`, strict `mypy`, Playwright E2E tests on desktop & phone viewports, and multi-OS GitHub Actions CI.
