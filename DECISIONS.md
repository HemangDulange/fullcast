# Decisions

One line each, newest at the bottom of its phase.

## Phase 1

- **Queued "Continue" prompts count as one phase each** - they all arrived while phase 1 was running; phases are still done and bundled one at a time, and nothing is pushed before all ten are finished.
- **Split drawn by a seeded script, not by hand** - `make_split` reproduces `splits.json`, so it can be checked that no easy novels were picked for the test set.
- **Test novels come only from authors with a single PDNC novel** - no test author is seen in training, so the score is for new authors as well as new books.
- **Pride and Prejudice is fixed in validation** - the spec wants one of its scenes as a regression test, which is looked at constantly, so it cannot be a test novel.
- **The test part is opened with purpose "final-test" by named benchmark files only** - the loader refuses anything else, and a test scans `src`, `bench` and `training` for leaks.
- **Disclosure: a little test text was seen before the split existed** - while learning PDNC's file format, summary counts of all 28 novels and a handful of raw quote samples from The Sign of the Four, The Man Who Was Thursday and Winnie-the-Pooh were printed. No rule was written from them.
- **PDNC is treated as CC-BY 4.0** - its README says so, although the spec says it has no licence; it is still never committed.
- **Baselines get the annotated cast and the same alias table** - this compares speaker rules, not name lists; NovelGraph is also scored with the cast it finds itself.
- **NovelGraph's per-book overrides are switched off** - they were written by hand for its own ten novels and would not exist for a new book.
- **Quotes spoken by a group or an unknown speaker are left out of accuracy** - no single character is right for them.
- **Intervals resample novels, then quotes** - quotes in one book are not independent, so resampling quotes alone would look too certain.
- **Single-quote books are scored on re-typeset PDNC novels** - PDNC only has double quotes, so there is no other annotated British-style text.
- **No bulk crawl of Project Gutenberg** - an attempt to collect a longer book list from its search pages was blocked and dropped; the 101 novels already downloaded by number are used.

## Phase 2

- **One pass scores many lines** - the model reads about 500 tokens with a numbered cast list and scores every line in them, which is several times cheaper than one pass per line and fits a laptop CPU.
- **Ettin-150m as the starting model** - MIT licence, trained on plain text, fast enough to train on two CPU cores.
- **Word table and two lowest layers frozen** - halves training memory; before that the trainer was killed for lack of memory.
- **Trained on the lines Fullcast finds, not on PDNC's spans** - the app only ever sees its own lines. Matching the two limits the best possible score to 99.0 percent on training and validation novels.
- **Feed-forward output layers quantised block by block** - ordinary 8-bit conversion of those layers lost about 4 points on a validation novel.
- **Direct clues are weighed again in the conversation step** - a "said Tom" tag with a known verb is right on 99 percent of validation lines where it exists, more than the ranker alone.
- **Third training pass with renamed characters** - the ranker was overconfident on new books; it is kept only if validation improves.
- **The final benchmark refuses to run twice** - a rehearsal mode on validation novels is used to find bugs first.
- **Two scores for a cast found in the text** - one accepts a character found as two people, the stricter one does not, because in an audiobook that character would change voice.
- **tokenizers is held below version 1** - 1.0 removed calls the speaker model uses; the fresh-clone check caught it.

## Phase 3 (unfinished)

- **Started from a model trained to judge whether a statement follows from a text** - it was the better of the two off-the-shelf models in the brief, and its licence is MIT.
- **Training lines labelled by the narrator** - lines whose narration says how they were spoken ("with a sob") are labelled by rules and need no hand labels; GoEmotions adds lines without narration.
- **The test lines were labelled by an AI (Claude) before any tuning** - the docs must say so.
- **All layers of the emotion model are quantised block by block** - ordinary 8-bit conversion changed its answers.
- **The rule for hugs was corrected and 64 contrast lines were written** - "You came back!" was read as tender; a short second training run fixed it. Some contrast lines resemble that sentence, so the known-failure tests alone prove little.
- **The second model was kept** - 71.9 against 70.4 percent on tuning lines with the scene step, and all three known failures pass. The best save is from step 800 of 1748.
- **Memory is read from this process only** - the old reading also counted the program that started it, so the memory test failed when run after the emotion tests.
- **Held-out emotion score taken once on the Windows laptop and kept as-is** - `bench/results/phase3_test.json` (AI-made labels). Beat both baselines on held-out novels (58.3% vs 47.0% DeBERTa, 40.0% j-hartmann) and no-verb lines (70.1% vs 39.1%, 33.3%), and missed accuracy vs DeBERTa on held-out verbs (62.2% vs 64.4%; macro F1 0.587 vs 0.578). Not retuned.
- **`fullcast emotions BOOK` runs speaker attribution when the speaker model is available** - lets the scene step track speakers; falls back to unset speakers if the speaker model is absent.
- **Emotion memory measured in a fresh process per book via `bench/emotion_memory.py`** - matches the speaker memory benchmark pattern; both whole books fit under 700 MB (653 MB and 654 MB).

## Phase 4

- **Measured voice bank committed at `src/fullcast/casting/voice_bank.json`** - 280 KB JSON containing pitch, pace, and WeSpeaker voiceprints for 122 Kokoro synthetic voices and blends (no real-person recordings or model weights).
- **Split Kokoro int8 ONNX into `plan-int8.onnx` and `render-int8.onnx` locally** - required by `speech/kokoro.py` and `bench/measure_voices.py`; `split_model.py` succeeded without node-name changes.
- **`fullcast cast` reuses an existing `cast.json` when `--earlier` is omitted** - enforces the spec rule that a saved cast never changes by itself.
- **Casting benchmark uses PDNC validation novels and 200 seeded random casts per novel** - never opens test novels; reports conversation-weighted WeSpeaker distance and unique major voices (`bench/results/phase4_casting.json`).

## Phase 5 (first half, in progress)

- **Used existing `models/g2p` trained on Kaggle instead of retraining** - `models/g2p/g2p.json` reports 72.1% words right and 5.3% sound error rate on 4,000 held-out words (epoch 8, 113.6 min).
- **Split Kokoro `fp32` ONNX into `plan-fp32.onnx` and `render-fp32.onnx` locally** - completes all four cut model files for Low Memory (`int8`) and Fast (`fp32`) modes.
- **Added `g2p_model` and `kokoro_model` pytest markers in `tests/conftest.py`** - lets pause tests run when local models are present and skip cleanly with instructions when absent.
- **Saved first end-to-end chapter render to `work/pride_ch1.flac` (gitignored)** - keeps generated audio out of git while letting the user listen locally; Phase 5 stays unchecked until the second half is done.
- **Fixed leading quote-mark bug in `speech/script.py` tag pause detection** - `y.text[:1].islower()` saw the closing quote mark `”` instead of the first letter of tags like `"Wait!" she cried.`, so it now strips leading quote marks and spaces first.
- **Stripped punctuation inside `Phonemizer._fallback`** - prevents words like `"Oh!"` from reaching `g2p.onnx` with `!` attached.
- **Added `PronunciationDictionary` (`src/fullcast/speech/dictionary.py`)** - keeps reader overrides separate from newly detected fallback words so edits are never overwritten.
- **Measured narration memory with separate phonemize and synthesis subprocesses** - running `Phonemizer` (490 MB) and `Kokoro int8` (194–288 MB) in one process hit 708 MB (8 MB over the 700 MB limit); separate stage subprocesses peak at 490 MB (Low Memory `int8`: 288 MB synthesis) and 490 MB (Fast `fp32`: 431 MB synthesis).

## Phase 7 (Phase 6 postponed)

- **Phase 6 (Strong emotion) postponed** - per user instruction, Phase 6 is not started; Phase 7 runs directly on Phase 5 Kokoro `int8` output and Phase 8 shows strong emotion as unavailable.
- **Installed `imageio-ffmpeg` into `.venv` for local `ffmpeg`** - avoids modifying system PATH outside this folder while giving real MP3 and `.m4b` export with chapters and cover.
- **Pure-stdlib PNG cover fallback in `export/audiobook.py`** - creates a minimal cover image for `.m4b` metadata without adding a Pillow dependency.
- **5-book QC report uses PDNC `validation` and `train` chapters only** - never opens test novels; `faster-whisper tiny.en` receives a 16 kHz float32 numpy array (never a file path).

## Phase 8 (App)

- **Python stdlib `ThreadingHTTPServer` bound strictly to `127.0.0.1`** - zero new runtime backend dependencies and only 43 MB peak memory (`bench/results/app_memory.json`).
- **Strong emotion (Phase 6) explicitly shown as unavailable and disabled** - `/api/health` reports `strong_emotion_available: false`, `/api/projects/<id>/generate` rejects `strong_emotion: true` with HTTP 400, and the UI checkbox is disabled.
- **Playwright runs against installed Google Chrome (`channel: "chrome"`)** - avoids downloading another browser binary.

## Phase 9 (Public demo)

- **Built standalone static site in `demo/` with `base: "/fullcast/"`** - ready for GitHub Pages in Phase 10 with zero runtime backend dependency.
- **Disclosed Phase 6 status plainly in `scenes.json` and the UI banner** - all demo audio uses Phase 5 Kokoro `int8` narration.
- **Kept total committed demo audio at 2.85 MB across 30 MP3s** - well under the 50 MB limit, enforced by `tests/test_demo.py`.

## Phase 6 (Strong emotion — Fast mode only)

- **Enabled Chatterbox ONNX (q4 LM) in Fast mode only** - `bench/results/chatterbox_memory.json` measured `conditional_decoder.onnx` alone at 813.8 MB (> 700 MB Low Memory limit, < 1200 MB Fast mode limit when loaded one part at a time in subprocesses).
- **Fixed and required `resemble-perth` implicit watermarking** - root causes of the earlier load failure were missing `pkg_resources` (`setuptools<81`), `librosa`, and `torchaudio`. Verified `det=1.0` at 383.4 MB peak; `apply_watermark()` refuses to emit unwatermarked audio.
- **Reference clips strictly use each character's own Kokoro main voice** - no real-person recordings.

## Phase 10 (Finish)

- **MIT `LICENSE` covers original Fullcast code only** - third-party models/datasets remain under their own licences in `docs/LICENSES.md`.
- **Added `fullcast fetch models` with SHA-256 verification** - downloads speaker and emotion zips from GitHub Releases and deletes corrupt archives automatically.
- **Stopped before tagging `v1.0.0` or uploading model files** - per user instruction, presenting the release plan first.

## Handoff

- **Pushed before phase 10** - Hemang asked for it because his plan was ending; this replaces the earlier no-push rule.
- **Held-out emotion score left untaken** - he asked for nothing new to be started, and that score can only be taken once.
- **Windows laptop check recorded as-is** - Windows 10 Home (AMD Ryzen 5 4500U with Radeon Graphics) runs the suite with 116 passed and 1 known failure (`tests/test_scene_chapter20.py::test_the_known_mistakes_are_gone`), and scores about 1 point lower on average on validation novels (`bench/results/windows_check.json`, macro 76.3% vs 77.1% committed). Cause is not confirmed; speaker model, `chain.json`, committed results, and the failing test are left unchanged.
- **Added `AGENTS.md` with Windows/laptop standing rules** - supersedes conflicting `SPEC.md` rules for this workspace.
