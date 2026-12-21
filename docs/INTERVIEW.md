# Interview Questions & Answers (25)

Every answer is tied to specific files and measured results in this repository.

1. **Why is the PDNC dataset split by novel instead of by quote?**
   Quotes inside the same novel share character names, writing style, and scenes. Splitting by quote would leak book-specific clues from training into test and inflate accuracy. Fullcast splits by novel with test authors excluded from training (`src/fullcast/data/split.py`, `DECISIONS.md`).
2. **How do you prevent accidental tuning against the test set?**
   `src/fullcast/data/pdnc.py` requires `purpose="final-test"` for test novels, only named benchmark scripts (`bench/phase1.py`, `bench/phase2_final.py`) may open them, and `tests/test_report.py` asserts every test novel was opened exactly twice (`bench/results/test_access.jsonl`).
3. **Why did you keep Pride and Prejudice in validation instead of test?**
   Chapter 20 is used continuously as a regression test (`tests/test_scene_chapter20.py`), so it cannot remain an untouched test novel (`DECISIONS.md`).
4. **How does the speaker model score a whole book on a CPU within 700 MB?**
   `src/fullcast/speakers/model.py` scores many lines per ~500-token window with a numbered cast list, using an 8-bit ONNX `Ettin-150m` encoder with block-wise quantisation of feed-forward output layers. Whole-book peak memory is 472–505 MB (`bench/results/attribution_memory.json`).
5. **Why quantise feed-forward output layers block by block instead of standard int8?**
   Ordinary 8-bit conversion lost about 4 accuracy points on a validation novel (`DECISIONS.md`).
6. **How much does the conversation-level step improve speaker detection?**
   On the 8 test novels, Fullcast with the annotated cast achieves **76.1%** accuracy vs **67.4%** for NovelGraph and **47.2%** for nearest name (`bench/results/phase2_test.json`).
7. **What are the speaker model's biggest remaining weaknesses?**
   Unattributed lines and cases where indirect descriptors (`"his lady"`, `"his wife"`) aren't linked back to a character — for example, in *Pride and Prejudice* ch 1, Mrs. Bennet's lines were split across other characters. Also `tests/test_scene_chapter20.py::test_the_known_mistakes_are_gone` fails on the Windows Ryzen 5 laptop (cause unconfirmed).
8. **Why do you evaluate speaker accuracy on both "given cast" and "own cast"?**
   "Given cast" isolates speaker attribution quality; "own cast" measures real end-to-end performance when Fullcast discovers characters itself (**72.0%** vs **76.1%**).
9. **How does emotion detection handle the same speech verb with different emotions?**
   `src/fullcast/emotion/context.py` passes the spoken words, surrounding narration/actions, and prior lines to `DeBERTa-v3`, and `bench/phase3_final.py` runs a `"said"` verb-swap test: Fullcast kept the same answer on **85.8%** of 346 lines and **92.7%** of 247 clear lines (`bench/results/phase3_test.json`).
10. **Did the emotion model meet all of its targets?**
    No. It beat both baselines on held-out novels (**58.3%** vs 47.0% DeBERTa, 40.0% j-hartmann) and no-verb lines (**70.1%** vs 39.1%, 33.3%), but **missed accuracy vs DeBERTa on held-out verbs** (**62.2%** vs **64.4%**, macro F1 **0.587** vs **0.578**) (`docs/EMOTION.md`).
11. **What is the biggest caveat in the Phase 3 emotion benchmark?**
    The labels in `bench/data/emotion_lines.jsonl` were created by an AI (Claude) before tuning, not by human annotators. The docs disclose this everywhere emotion figures appear.
12. **Why did the emotion scene step help tuning lines but hurt held-out novels?**
    Tuning lines improved from 69.2% to 72.3% on rehearsal, while held-out novels dropped slightly from 59.8% (line alone) to 58.3% (`bench/results/phase3_test.json`), showing mild overfitting of the scene weights (`src/fullcast/emotion/scene.json`).
13. **How do you measure confidence calibration?**
    `src/fullcast/eval/calibration.py` computes Expected Calibration Error (ECE) and Brier score. On held-out novels, the emotion model's ECE is **14.4 points** (`0.1435`), indicating overconfidence at the top end (`bench/results/phase3_test.json`).
14. **How does casting ensure frequent dialogue partners sound distinct?**
    `src/fullcast/casting/cast.py` minimises `fit_cost + sum(talk_weight * voice_similarity)` using WeSpeaker ResNet34 distances over 122 Kokoro voices and blends (`src/fullcast/casting/voice_bank.json`). On 4 validation novels it beat 200 random casts by **+0.287** mean distance (`0.941` vs `0.654`, `bench/results/phase4_casting.json`).
15. **How do sequels keep consistent voices?**
    `make_cast(..., earlier=Cast.load(prequel_cast))` fixes every previously assigned voice and preserves absent prequel characters with `active=False, lines=0` (`tests/test_casting.py`).
16. **Why did you avoid `espeak-ng`?**
    `espeak-ng` is GPL-3.0. Fullcast uses Apache-2.0 `misaki` plus a custom `g2p.onnx` model trained on Kaggle (**72.1%** words right, **5.3%** sound error rate on 4,000 test words in `models/g2p/g2p.json`).
17. **How do you prevent false pauses on `"Mr. Bennet"`?**
    `src/fullcast/speech/spoken.py` expands titles, initials, phrases, decimals, and times before phonemisation. `tests/test_speech_pauses.py` checks both phoneme full-stop counts and rendered audio silence (`> 350 ms`).
18. **What bug did your pause tests catch?**
    In `src/fullcast/speech/script.py`, `y.text[:1].islower()` inspected the leading closing quote mark `”` instead of the first letter of tags like `"Wait!" she cried.`, giving them a full sentence pause instead of `AFTER_TAG_COMMA` (`0.10 s`).
19. **Why is Kokoro split into `plan` and `render` ONNX files?**
    `src/fullcast/speech/split_model.py` cuts the model so only one part sits in memory at a time (`one_part=True`) and so `src/fullcast/speech/expression.py` can edit the planned pitch curve before audio is generated.
20. **How did you keep Low Memory narration under 700 MB?**
    Running `Phonemizer` (spaCy + misaki + `g2p.onnx`: **490 MB**) and `Kokoro int8` (**288 MB** synthesis) in one process hit **708 MB** peak (8 MB over). Running them in separate subprocesses keeps Low Memory mode at **490 MB** (`bench/results/narration_memory.json`).
21. **How do stop/resume and single-character voice-change regeneration work?**
    `src/fullcast/speech/render.py` caches each FLAC keyed by SHA-256 of `(version, precision, phonemes, voice.parts, delivery)`. Changing one character's voice changes only that character's cache keys (`tests/test_speech_render.py`).
22. **Why is Phase 6 (Chatterbox strong emotion) restricted to Fast mode?**
    `bench/chatterbox_memory.py` measured `conditional_decoder.onnx` alone at **813.8 MB** on load — above the 700 MB Low Memory limit, but below the 1200 MB Fast mode limit (`bench/results/chatterbox_memory.json`).
23. **How did you fix Resemble Perth watermarking?**
    `perth.PerthImplicitWatermarker` silently became `None` due to missing `pkg_resources` (`setuptools<81`), `librosa`, and `torchaudio`. After installing them, detection scored `1.0` at **383.4 MB** peak (`docs/STRONG_EMOTION.md`).
24. **How do you run `faster-whisper` reliably in QC?**
    `src/fullcast/qc/words.py` resamples audio to a **16 kHz float32 numpy array** instead of passing a file path. Across 5 full public-domain chapters, `tiny.en` measured **93.1%** mean word accuracy (`bench/results/phase7_qc.json`).
25. **Why did you choose Python stdlib `ThreadingHTTPServer` for the local web app?**
    It adds zero backend runtime dependencies, binds strictly to `127.0.0.1`, supports HTTP byte-range audio streaming, and peaks at just **43 MB** RAM (`bench/results/app_memory.json`).
