# Strong Emotion (Phase 6)

Fullcast uses **`onnx-community/chatterbox-ONNX`** (MIT licence, `q4` language model) with **Resemble AI's Perth implicit audio watermark** (`resemble-perth`) enabled at all times, and reference clips generated strictly from each character's own Phase 5 main voice (Kokoro) — **never** a recording of a real person.

## Memory gate measurements (`bench/results/chatterbox_memory.json`)

Measured on **2026-12-21** on the **Windows 10 Home laptop** (`6 cores, AMD64, Windows`, **AMD Ryzen 5 4500U with Radeon Graphics**, `7.96 GB` RAM total, `1.56 GB` available before run), loading **each part alone in a fresh subprocess**:

| Part | Disk size | Load time | Peak memory |
|---|---:|---:|---:|
| `embed_tokens.onnx` | 61.7 MB | 0.06 s | **55.4 MB** |
| `language_model_q4.onnx` | 353.8 MB | 1.64 s | **512.4 MB** |
| `speech_encoder.onnx` | 592.5 MB | 5.60 s | **602.1 MB** |
| `conditional_decoder.onnx` | 540.3 MB | 9.26 s | **813.8 MB** |
| **Max single part** | — | — | **813.8 MB** |
| **Sum if loaded together** | 1,548.3 MB | — | **1,983.7 MB** |

### Result: **Fast mode only**
- **Low Memory mode (`< 700 MB`):** **Does not fit** (`conditional_decoder.onnx` alone peaks at **813.8 MB**). Strong emotion is disabled in Low Memory mode and rejected with HTTP 400 by `/api/projects/<id>/generate`.
- **Fast mode (`< 1200 MB`):** **Fits** when parts are loaded one at a time in separate subprocesses (386.2 MB headroom below 1200 MB on load).

## Perth audio watermark (`resemble-perth`)

Previously failed to load because of missing transitive imports:
- `setuptools<81` (for `pkg_resources`)
- `librosa`
- `torchaudio`

With those installed in `.venv`, `PerthImplicitWatermarker()` verified on Windows CPU:
- Watermark detection score: **`1.0`**
- Max amplitude difference: **`0.01984`**
- Peak memory (standalone): **`383.4 MB`**

`src/fullcast/speech/strong_emotion.py::apply_watermark()` refuses to return unwatermarked audio if `PerthImplicitWatermarker` is unavailable.

## Settings & App Integration

- Settings: `Off` (Phase 5 Kokoro only), `Strong moments only` (`strength >= 0.7`), `More` (`strength >= 0.5`), showing an honest extra-time estimate (~26 s per qualifying line on CPU).
- Reference clips: built strictly by `make_reference_clip()` from the character's own Kokoro main voice.
- Best-of-N take selection (`select_best_take()`): scores takes by word accuracy (`faster-whisper` 16 kHz array) and voice similarity (`voxceleb_resnet34_LM.onnx`), falling back cleanly to Phase 5 audio if none passes.
- Export & app: wired into `/api/health`, `/api/projects/<id>/generate` (Fast mode only), and the React UI (`web/`).

## Note on per-emotion benchmark

Full multi-take Chatterbox CPU inference (~26 s+ per line) has not yet been benchmarked across all 8 emotions on this laptop; the `strong_emotion.py` gating, watermarking, reference-clip enforcement, and take-selection/fallback pipeline are implemented and unit-tested (`tests/test_strong_emotion.py`).

## What to judge by ear
- When running in Fast mode, judge whether strongly emotional lines (`angry`, `happy`, `sad`, `tender`, `afraid`) sound natural and keep the character's voice identity compared to Phase 5 Kokoro narration.
