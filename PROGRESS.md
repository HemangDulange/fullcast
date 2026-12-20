# Progress

- [x] Phase 1. Books and data
- [x] Phase 2. Who said it
- [x] Phase 3. How they feel - **finished** (measured on Windows laptop; missed accuracy target vs DeBERTa on held-out verbs: 62.2% vs 64.4%)
- [x] Phase 4. Casting - **finished** (122-voice bank measured, `cast` CLI added, tested, benchmarked on Windows laptop: +0.287 mean within-scene voice distance over random)
- [ ] Phase 5. Narration - **in progress (first half done)**: g2p score recorded (Kaggle), Kokoro `fp32` split files created, `speech` group added to `pyproject.toml`, *Pride and Prejudice* ch 1 narrated end-to-end (`work/pride_ch1.flac`, 264.2 s), pause tests added; second half remains (pronunciation dict, stop/resume & voice-change cache tests, voice similarity, memory tests in both modes)
- [ ] Phase 6. Strong emotion - not started
- [ ] Phase 7. Quality control and export - not started
- [ ] Phase 8. App - not started
- [ ] Phase 9. Public demo - not started
- [ ] Phase 10. Finish - not started

## Notes for next session

Work stopped here on purpose and was handed over. [HANDOFF.md](HANDOFF.md) has the setup, the known problems and a task list for each phase.

- The test novels have been scored once (`bench/results/phase2_test.json`). Never tune against that result.
- The held-out emotion lines have been scored once (`bench/results/phase3_test.json`, Windows 10 laptop, AI-made labels). Never retrain or retune against that result.
- Fullcast beat both baselines on held-out novels (58.3% vs 47.0% DeBERTa and 40.0% j-hartmann) and no-verb lines (70.1% vs 39.1% and 33.3%), and missed accuracy on held-out verbs vs DeBERTa (62.2% vs 64.4%; macro F1 0.587 vs 0.578).
- Emotion peak memory measured on Windows laptop (`bench/results/emotion_memory.json`): 653 MB and 654 MB (under 700 MB limit).
- Next: finish the second half of Phase 5 (Narration). Note from the first end-to-end chapter run: running all 4 models sequentially in one Python process peaked at 795 MB (above the 700 MB Low Memory limit), so separate worker subprocesses will be needed for Low Memory mode.
