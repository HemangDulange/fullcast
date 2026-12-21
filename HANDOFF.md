# Handoff

For the next coding agent, or a person, taking over Fullcast. Written 18 December 2026.

Read in this order: this file, [SPEC.md](SPEC.md) (the full brief and its standing rules), [PROGRESS.md](PROGRESS.md), [DECISIONS.md](DECISIONS.md).

## Where things stand

| Phase | State |
|---|---|
| 1. Books and data | **Finished** |
| 2. Who said it | **Finished.** The test novels have been scored once. Never tune against that result |
| 3. How they feel | **Finished.** Scored once on the Windows laptop (`bench/results/phase3_test.json`, AI-made labels). Beat both baselines on held-out novels and no-verb lines; missed accuracy vs DeBERTa on held-out verbs (62.2% vs 64.4%). Never tune against that result |
| 4. Casting | **Finished.** 122-voice bank measured (`src/fullcast/casting/voice_bank.json`), tested (`tests/test_casting.py`), `fullcast cast` CLI added, benchmarked on validation novels (`bench/results/phase4_casting.json`) |
| 5. Narration | **Finished.** g2p trained on Kaggle, all 4 cut Kokoro files ready, `PronunciationDictionary`, pause/cache/stop-resume tests, voice similarity (`bench/results/phase5_voice_similarity.json`), Low Memory & Fast memory tests (`bench/results/narration_memory.json`), `docs/NARRATION.md` |
| 6. Strong emotion | **Implemented (Fast mode only).** `chatterbox-ONNX` q4 measured (`bench/results/chatterbox_memory.json`: max part `813.8 MB` > `700 MB` Low Memory limit, fits `< 1200 MB` Fast mode). `resemble-perth` watermark fixed and verified (`det=1.0`, `383.4 MB`). Wired into `src/fullcast/speech/strong_emotion.py` and the app |
| 7. Quality control and export | **Finished.** QC (`qc/repair.py`, `qc/words.py`, `qc/consistency.py`), export (`export/audiobook.py`), broken-audio tests (`tests/test_qc_export.py`), 5-book report (`bench/results/phase7_qc.json`), `docs/QC_EXPORT.md` |
| 8. App | **Finished.** Local server (`src/fullcast/app/server.py`, `fullcast app`), Vite + React + TS + CSS UI (`web/`), Phase 6 marked unavailable, Playwright E2E + screenshots passed, 43 MB server peak (`bench/results/app_memory.json`), `docs/APP.md` |
| 9. Public demo | **Finished.** Static site (`demo/`, `base: "/fullcast/"`), 5 public-domain scenes (full-cast ↔ single-narrator), 20-clip blind listening test (`emotion-ratings.json`), **2.85 MB** total MP3 audio (< 50 MB), Playwright E2E + screenshots passed, `docs/DEMO.md` |
| 10. Finish | **Finished.** MIT `LICENSE`, `fullcast fetch models`, `README.md`, `docs/INTERNALS.md`, `docs/INTERVIEW.md`, `docs/RESUME.md`, `.github/workflows/{ci,pages,release}.yml`, spotless git-history audit. Stopped before `v1.0.0` tag/upload |

What works today: `fullcast import BOOK`, `fullcast speakers BOOK`, `fullcast emotions BOOK`, `fullcast cast BOOK`, `fullcast fetch models`, `fullcast app` (`http://127.0.0.1:8765`), and the static demo site (`demo/`). GitHub Actions CI, Pages, and Release workflows are in place. Ready for `v1.0.0` review.

### Measured results

| What | Result | Source |
|---|---|---|
| Quote detection, 8 test novels | 99.7% recall, 96.4% precision (overlap) | `bench/results/phase1.json` |
| Speaker accuracy, 8 test novels, annotated cast given | **76.1%** (95% interval 68.6 to 84.3) | `bench/results/phase2_test.json` |
| Same, cast found by Fullcast | 72.0% | same file |
| NovelGraph, cast given / own cast | 67.4% / 57.5% | same file |
| Nearest name | 47.2% | same file |
| Peak memory, speaker detection on two whole novels | 472 MB and 505 MB | `bench/results/attribution_memory.json` |
| Emotion, **held-out novels (400 lines, AI-made labels)** | **58.3%** accuracy (95% CI 51.5 to 64.9%), 0.533 macro F1 vs 47.0% DeBERTa and 40.0% j-hartmann | `bench/results/phase3_test.json` (Windows laptop) |
| Emotion, **held-out verbs (90 lines, AI-made labels)** | **62.2%** accuracy (0.587 macro F1) vs 64.4% DeBERTa and 47.8% j-hartmann | `bench/results/phase3_test.json` (Windows laptop) |
| Emotion, **peak memory on two whole novels** | 653 MB and 654 MB | `bench/results/emotion_memory.json` (Windows laptop) |
| Casting, **within-scene voice distance (4 validation novels)** | **0.941** vs **0.654** random (**+0.287** mean delta) | `bench/results/phase4_casting.json` (Windows laptop) |
| Spelling-to-sound (`models/g2p/g2p.json`, **4,000 held-out test words**) | **72.1%** words right (`0.7212`), **5.3%** sound error rate (`0.0527`) | `models/g2p/g2p.json` (trained on Kaggle, epoch 8, 113.6 min) |
| Narration, **voice similarity across emotions (4 voices)** | Own mean **0.729–0.855** vs other **0.104–0.154** (all closest to self) | `bench/results/phase5_voice_similarity.json` (Windows laptop) |
| Narration, **peak memory (stage-separated subprocesses)** | Phonemize **490 MB**; synthesis **288 MB** (`int8`) / **431 MB** (`fp32`) | `bench/results/narration_memory.json` (Windows laptop) |
| QC & export, **5 full public-domain chapters** | **93.1%** mean word accuracy (`tiny.en`), **0.886** mean voice consistency, **-19.72 to -19.93 dB** loudness | `bench/results/phase7_qc.json` (Windows laptop) |
| App server, **peak memory** | **43 MB** (limit 700 MB) | `bench/results/app_memory.json` (Windows laptop) |
| Strong emotion (`chatterbox-ONNX` q4), **max single part** | **813.8 MB** (`conditional_decoder.onnx`) — **Fast mode only** | `bench/results/chatterbox_memory.json` (Windows laptop) |
| Emotion, **253 tuning lines** | 71.9% accuracy, 0.681 macro F1 (Linux tuning) | `bench/results/phase3_tuning.json` |

The emotion figure is from the lines the settings were chosen on, so it is too optimistic. Do not quote it as the result. Those figures were measured on a 2-core Linux machine.

Windows now works on the target laptop (Windows 10 Home, AMD Ryzen 5 4500U with Radeon Graphics, no GPU, 8 GB RAM). Measured there with `bench/laptop_check.py` (saved in `bench/results/windows_check.json`, same model `b88a0cd7`):

| Validation novel | Windows laptop | Committed (Linux) |
|---|---|---|
| `ARoomWithAView` | 70.6% | 70.3% |
| `Persuasion` | 77.0% | 79.3% |
| `PrideAndPrejudice` | 74.2% | 75.5% |
| `WhereAngelsFearToTread` | 83.2% | 83.5% |

On average (macro) the speaker model scores about 0.9 point lower on this laptop (76.3% vs 77.1%; micro 75.2% vs 75.8%). The cause is not confirmed.

## Set up on Windows 10 (PowerShell)

These commands were written for Windows but could only be tested in their Linux form. Run them in order in a normal PowerShell window.

Install Git and Python 3.12 if they are missing, then close PowerShell and open it again:

```powershell
winget install --id Git.Git -e
winget install --id Python.Python.3.12 -e
```

Get the code and install it:

```powershell
cd $HOME
git clone https://github.com/HemangDulange/fullcast.git
cd $HOME\fullcast
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev,speakers]"
$env:PYTHONUTF8 = "1"
```

Set `$env:PYTHONUTF8 = "1"` again in each new window. It makes Python use UTF-8 for every file.

### Put the models in place

The models are not in git. Hemang has them as downloads. With the two zips in the Downloads folder:

```powershell
cd $HOME\fullcast
Get-FileHash $HOME\Downloads\fullcast-speaker-model.zip, $HOME\Downloads\fullcast-emotion-model.zip | Format-List
Expand-Archive $HOME\Downloads\fullcast-speaker-model.zip -DestinationPath $HOME\fullcast -Force
Expand-Archive $HOME\Downloads\fullcast-emotion-model.zip -DestinationPath $HOME\fullcast -Force
Get-ChildItem models -Recurse -File | Select-Object FullName, Length
```

| Zip | Goes to | SHA-256 of the zip |
|---|---|---|
| `fullcast-speaker-model.zip` (125 MB) | `models\speaker\` | `e91e4ae14843d69e239e57e3aeafbb25517207456155cbea165bc320ac24c591` |
| `fullcast-emotion-model.zip` (199 MB) | `models\emotion\` | `dd2ba96bbdad0b0a33ffeda136d847ab397e0845358a1eae39f5c855fdc0611a` |

Each folder should then hold an `.onnx` file, a `.json` file and `tokenizer.json`. To keep models elsewhere, set `FULLCAST_MODELS` to the folder that contains `speaker` and `emotion`.

**Full-precision copies (optional).** Needed only to retrain, to export again, or if the 8-bit files misbehave on the laptop. Each is one zip cut into three parts:

```powershell
cd $HOME\Downloads
cmd /c "copy /b fullcast-speaker-full-precision.zip.001+fullcast-speaker-full-precision.zip.002+fullcast-speaker-full-precision.zip.003 fullcast-speaker-full-precision.zip"
cmd /c "copy /b fullcast-emotion-full-precision.zip.001+fullcast-emotion-full-precision.zip.002+fullcast-emotion-full-precision.zip.003 fullcast-emotion-full-precision.zip"
Get-FileHash fullcast-speaker-full-precision.zip, fullcast-emotion-full-precision.zip | Format-List
Expand-Archive fullcast-speaker-full-precision.zip -DestinationPath $HOME\fullcast -Force
Expand-Archive fullcast-emotion-full-precision.zip -DestinationPath $HOME\fullcast -Force
```

| Joined zip | SHA-256 |
|---|---|
| `fullcast-speaker-full-precision.zip` | `7d7eff60ea4ae89b8dc5e8665e3271daa2ed8fcef5e68673024986f1f24182d3` |
| `fullcast-emotion-full-precision.zip` | `f7e192d2bed1643d66725d4e059e562cc12a5c72a2a6fe3a2c58025e84d51719` |

The PyTorch checkpoints are gone with the workspace. The weights survive in the full-precision ONNX files.

### Test

```powershell
cd $HOME\fullcast
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\fullcast.exe fetch pdnc
.\.venv\Scripts\pytest.exe
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
.\.venv\Scripts\mypy.exe
```

Expected with PDNC and both models in place: **117 passed** on Linux, lint and types clean. On the Windows laptop, **116 passed and 1 failed** (`tests/test_scene_chapter20.py::test_the_known_mistakes_are_gone` is a known failure there; cause not confirmed). Without PDNC or the models, the tests that need them are skipped and say why.

Try it on a book (this downloads Pride and Prejudice):

```powershell
Invoke-WebRequest https://www.gutenberg.org/cache/epub/1342/pg1342.txt -OutFile $HOME\Downloads\pride.txt
.\.venv\Scripts\fullcast.exe import $HOME\Downloads\pride.txt
.\.venv\Scripts\fullcast.exe speakers $HOME\Downloads\pride.txt
```

The result is `pride.speakers.csv` in Downloads. A whole novel took 4 to 8 minutes on the Linux machine.

### Extra files for phases 4 and 5

Downloads for the voice model and the voice-similarity model:

```powershell
cd $HOME\fullcast
New-Item -ItemType Directory -Force models\kokoro, models\judge | Out-Null
$k = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
curl.exe -L -o models\kokoro\kokoro-v1.0.int8.onnx "$k/kokoro-v1.0.int8.onnx"
curl.exe -L -o models\kokoro\kokoro-v1.0.onnx "$k/kokoro-v1.0.onnx"
curl.exe -L -o models\kokoro\voices-v1.0.bin "$k/voices-v1.0.bin"
curl.exe -L -o models\judge\voxceleb_resnet34_LM.onnx https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/main/voxceleb_resnet34_LM.onnx
.\.venv\Scripts\python.exe -m pip install -e ".[training]" misaki num2words spacy soundfile pyworld kaldi-native-fbank faster-whisper
.\.venv\Scripts\python.exe -m spacy download en_core_web_sm
```

`speech/kokoro.py` also needs the cut model files (`plan-int8.onnx`, `render-int8.onnx` and the `fp32` pair) and Kokoro's `config.json`. `speech/split_model.py` makes the cut files; `config.json` comes from the Kokoro-82M page on Hugging Face. These packages are not declared in `pyproject.toml` yet: phase 5 should add a `speech` group.

## Known problems

1. **Windows now works, with a small speaker-score drop.** On the target laptop (Windows 10 Home, AMD Ryzen 5 4500U with Radeon Graphics), `pytest` gives 116 passed and 1 failed, `ruff` and `mypy` are clean, and `bench/results/windows_check.json` shows the speaker model scoring about 1 point lower on average (macro 76.3% vs 77.1% committed on Linux; micro 75.2% vs 75.8%). `tests/test_scene_chapter20.py::test_the_known_mistakes_are_gone` is a known failure on this laptop. The cause is not confirmed.
2. **8-bit models on the laptop.** Measured for the speaker model only (`bench/results/windows_check.json`). The emotion model has not yet been checked on this laptop. If you want to compare full-precision files later, do not overwrite the committed results or tune against test sets.
3. **The three known emotion failures pass, but that is weak evidence.** "You came back!" still failed after the first training run. The rule for hugs was then corrected, and 64 hand-written lines were added, some of them close to that sentence (`training/contrast_lines.txt`). Only the held-out lines can show whether the model generalises.
4. **The retrained emotion model is a trade.** On tuning lines it is slightly worse than the first one line by line (68.4% against 69.2%) and better with the scene step (71.9% against 70.4%). It was kept because it passes all three known failures. With 253 lines these differences are small.
5. **Emotion labels were made by an AI** (Claude), not by people. The docs must say so wherever emotion results appear.
6. **The emotion model's memory is close to the limit.** Measured on the Windows laptop (`bench/results/emotion_memory.json`): 653 MB (`WhereAngelsFearToTread`) and 654 MB (`PrideAndPrejudice`), both under the 700 MB Low Memory limit with modest headroom.
7. **Speaker weak spots:** unattributed lines (67.2%), and a character with two unrelated names can become two people.
8. **Training needs memory.** It was killed several times on 8 GB until the word table and lowest layers were frozen. Do not run anything else beside it. On the laptop, use a free cloud notebook instead.
9. **Trained models have no home yet.** The plan is to attach the zips to a GitHub release and add `fullcast fetch models`.
10. **No `LICENSE` file yet.** It belongs to phase 10 (MIT, Hemang Dulange, own code only).

## Rules that are easy to break

- Test novels may only be opened by `bench/phase1.py` and `bench/phase2_final.py`; a test scans for this. `phase2_final.py` refuses to run twice.
- `docs/BENCHMARKS.md` is generated by `python bench/report.py`. Do not edit it by hand.
- Never skip or weaken a test, and never write a number that no committed result file supports.
- Never say that audio sounds good. Report measurements and list what a person must judge.
- Only the voice model's own voices and blends of them. No cloning of real people.
- Never commit models, datasets or whole audiobooks. `.gitignore` covers the usual folders.
- After changing the emotion model, delete `work/emotion_outputs_*.npz`, or old answers are reused.

## Task list

### Phase 3. How they feel (finished)

- [x] Run `.\.venv\Scripts\python.exe bench\phase3_final.py --rehearse`. Passed with no errors.
- [x] Commit, so the model and settings are frozen. Then run `bench\phase3_final.py` **once**. Wrote `bench/results/phase3_test.json`.
- [x] Compared against `bench/results/emotion_baselines.json`: beat both on held-out novels (58.3% vs 47.0% DeBERTa, 40.0% j-hartmann) and no-verb lines (70.1% vs 39.1%, 33.3%); **missed** accuracy vs DeBERTa on held-out verbs (62.2% vs 64.4%).
- [x] Added emotion section to `bench/report.py` and regenerated `docs/BENCHMARKS.md`.
- [x] Wrote `docs/EMOTION.md`, with the AI labelling and Windows measurement stated clearly.
- [x] Added a memory test for the emotion model (`bench/emotion_memory.py`, `bench/results/emotion_memory.json`, `tests/test_memory.py`) and the `emotions` CLI command.

To retrain from nothing: download the 101 Gutenberg books in `training/gutenberg_ids.txt` with `fullcast.data.gutenberg.fetch`, put GoEmotions' "simplified" `train.parquet` in `external/goemotions/`, then run `train_emotion.py --out work/emotion --epochs 2`, then `train_emotion.py --out work/emotion2 --epochs 1 --lr 1e-5 --thin 3 --start-from work/emotion/best`, then `export_emotion.py work/emotion2/best models/emotion`, then `bench/phase3_tune.py`.

### Phase 4. Casting (finished)

- [x] Ran `bench/measure_voices.py` and wrote `src/fullcast/casting/voice_bank.json` (122 voices, 280 KB: 27 base + 95 blends).
- [x] Tested `traits.py`, `voices.py`, and `cast.py` in `tests/test_casting.py` (repeatability, saved cast immutability, sequel carryover, big-role uniqueness, optimiser vs random).
- [x] Benchmarked voice distance within scenes against 200 random casts on the 4 validation novels (`bench/results/phase4_casting.json`: mean **0.941** vs **0.654** random, **+0.287** delta).
- [x] Added `fullcast cast BOOK` command (reuses existing `cast.json` unless `--earlier` is given) and wrote `docs/CASTING.md`.

### Phase 5. Narration (finished)

Written: `speech/spoken.py`, `phonemes.py`, `dictionary.py`, `script.py`, `expression.py`, `kokoro.py`, `split_model.py`, `render.py`, `training/train_g2p.py`.

- [x] `models/g2p` trained on **Kaggle**: **72.1%** words right (`0.7212`), **5.3%** sound error rate (`0.0527`) on 4,000 test words (`models/g2p/g2p.json`).
- [x] Split Kokoro `int8` and `fp32` files ready and `speech` group added to `pyproject.toml`.
- [x] Narrated *Pride and Prejudice* Chapter 1 end-to-end (`work/pride_ch1.flac`, 264.2 s audio).
- [x] Pause tests (`tests/test_speech_pauses.py`), stop/resume & single-character voice-change cache tests (`tests/test_speech_render.py`), and per-book `PronunciationDictionary` (`src/fullcast/speech/dictionary.py`).
- [x] Voice similarity benchmark (`bench/results/phase5_voice_similarity.json`) and Low Memory / Fast mode memory tests (`bench/results/narration_memory.json`, `tests/test_memory.py`).
- [x] Documented in `docs/NARRATION.md` and `docs/BENCHMARKS.md`.

### Phase 6. Strong emotion

- [ ] Run `onnx-community/chatterbox-ONNX` part by part with the q4 language model. If it does not fit in 700 MB, offer it in Fast mode only.
- [ ] Make reference clips only from the character's own main voice.
- [ ] Get the perth watermark working and keep it on. It failed to load in Hemang's own test.
- [ ] Choose the best of several takes by words, voice and emotion; fall back to phase 5.
- [ ] Settings Off, Strong moments only, More, with the extra time shown.
- [ ] Report every emotion against phase 5. Expect sad, tender and afraid to be hard.

### Phase 7. Quality control and export (finished; Phase 6 postponed)

- [x] Transcribe with `faster-whisper` (16 kHz float32 array) and retry bad lines (`src/fullcast/qc/words.py`).
- [x] Voice consistency (`src/fullcast/qc/consistency.py`), loudness evening, and click repair (`src/fullcast/qc/repair.py`).
- [x] Export `.m4b` with chapters, title, author and cover; MP3 chapters; JSON timings (`src/fullcast/export/audiobook.py`).
- [x] Tests with deliberately broken audio (`tests/test_qc_export.py`) and 5-book full-chapter report (`bench/results/phase7_qc.json`, `docs/QC_EXPORT.md`).

### Phase 8. App (finished; Phase 6 shown as unavailable)

- [x] Local server on `127.0.0.1` (`src/fullcast/app/server.py`, `fullcast app`) with Vite, React, TypeScript, and hand-written CSS (`web/`).
- [x] Import, cast, "Who said this?" keyboard review with propagation, emotion editing, global expressiveness, generation with progress/ETA/stop/resume, listen & export view, dark/light themes, phone layout.
- [x] Playwright E2E tests (`web/e2e/app.spec.ts`), desktop & phone screenshots inspected and polished, server memory test (`bench/results/app_memory.json`: 43 MB peak).
- [x] Documented in `docs/APP.md`.

### Phase 9. Public demo (finished; Phase 6 noted as not implemented)

- [x] Static site in `demo/` (`base: "/fullcast/"`) with 5 public-domain scenes, full-cast ↔ single-narrator switch synced at the same line, character filter, emotion/strength/confidence/verb chips, and same-verb different-emotion contrasts.
- [x] 20-clip blind listening test page covering all 8 emotions, hiding intended emotions until `emotion-ratings.json` is exported.
- [x] Total committed audio: **2.85 MB** across 30 MP3 files (`tests/test_demo.py` enforces `< 50 MB`).
- [x] Playwright E2E tests (`demo/e2e/demo.spec.ts`), desktop & phone screenshots inspected, documented in `docs/DEMO.md`.

### Phase 10. Finish (finished — stopped before `v1.0.0` tag and model upload)

- [x] README with Mermaid architecture diagram and measured results table; `docs/INTERNALS.md`, `docs/INTERVIEW.md` (25 Q&A tied to files), `docs/RESUME.md`.
- [x] MIT `LICENSE`, `docs/LICENSES.md` updated, `fullcast fetch models` CLI (`src/fullcast/data/models.py`).
- [x] GitHub Actions CI (Linux + Windows), Pages (`base: "/fullcast/"`), and Windows release zip workflow (`.github/workflows/`).
- [x] Git history audit spotless (`0` forbidden files, `0` blobs > 500 KB, `0` secrets) and fresh clone check following only `README.md`.
- [ ] Pending owner approval: create tag `v1.0.0` and upload model zip assets to the GitHub release.
