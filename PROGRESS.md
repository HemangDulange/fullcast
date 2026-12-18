# Progress

- [x] Phase 1. Books and data
- [x] Phase 2. Who said it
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

- Phase 2 is done. The trained files are in `models/speaker/` (not committed); checkpoints in `work/speaker*/`.
  The test novels have been scored once (`bench/results/phase2_test.json`). Never tune against that result.
- Phase 4: `casting/` and `bench/measure_voices.py` are written but not run or tested yet.
- Phase 3: `bench/data/emotion_lines.jsonl` holds 693 lines from 20 novels, labelled by an AI (Claude) before any tuning.
  `training/pick_emotion_lines.py`, `emotion_data.py`, `goemotions.py` and `train_emotion.py` are written; the model
  **has never been trained** and `bench/emotion_baselines.py` has not been run.
- Phase 5: `speech/spoken.py` (text to spoken words) is written and tested; `speech/kokoro.py` is untested.
  `speech/split_model.py` cuts Kokoro into a planning and a rendering part. One sentence came out identical to the
  uncut model, for both the int8 and the full version. There are no tests yet.
- The workspace stops long jobs when a turn ends. Start training in the background and keep the turn open until it saves.
- Environments: `../venv` (Fullcast) and `../venv_ng` (NovelGraph baseline, set NOVELGRAPH_PYTHON to its python).
