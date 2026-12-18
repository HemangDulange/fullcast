# Progress

- [x] Phase 1. Books and data
- [ ] Phase 2. Who said it
- [ ] Phase 3. How they feel
- [ ] Phase 4. Casting
- [ ] Phase 5. Narration
- [ ] Phase 6. Strong emotion
- [ ] Phase 7. Quality control and export
- [ ] Phase 8. App
- [ ] Phase 9. Public demo
- [ ] Phase 10. Finish

## Notes for next session

Nothing has been pushed. The "Ship it" prompt arrived while only phase 1 was done, so shipping waits until phase 10.

Work for later phases is committed but **unfinished and mostly untested**. Finish and test it in its own phase:

- Phase 2: `speakers/` has the evidence, token windows, conversation decoding, ONNX runner and character finder.
  `training/train_speaker.py` trains the ranker (about 1.2 seconds per window on 2 AMX cores, so plan hours; it saves every
  10 minutes and resumes) but **has never been run**. Still missing: `bench/phase2_validate.py`, `bench/phase2_final.py`,
  ONNX export, calibration, memory test, Pride and Prejudice chapter 20 regression test.
- Phase 3: `bench/data/emotion_lines.jsonl` holds 693 lines from 20 novels, labelled by an AI (Claude) before any tuning.
  `training/pick_emotion_lines.py`, `emotion_data.py`, `goemotions.py` and `train_emotion.py` are written; the model
  **has never been trained** and `bench/emotion_baselines.py` has not been run.
- Phase 5: `speech/split_model.py` cuts Kokoro into a planning and a rendering part. One sentence came out identical to the
  uncut model, for both the int8 and the full version. There are no tests yet.
- The workspace stops long jobs when a turn ends. Start training in the background and keep the turn open until it saves.
- Environments: `../venv` (Fullcast) and `../venv_ng` (NovelGraph baseline, set NOVELGRAPH_PYTHON to its python).
