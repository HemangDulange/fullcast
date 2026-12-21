# Progress

- [x] Phase 1. Books and data
- [x] Phase 2. Who said it
- [x] Phase 3. How they feel - **finished** (measured on Windows laptop; missed accuracy target vs DeBERTa on held-out verbs: 62.2% vs 64.4%)
- [x] Phase 4. Casting - **finished** (122-voice bank measured, `cast` CLI added, tested, benchmarked on Windows laptop: +0.287 mean within-scene voice distance over random)
- [x] Phase 5. Narration - **finished** (g2p Kaggle score recorded, pronunciation dictionary, stop/resume & voice-change cache tests, pause tests, voice similarity, and Low Memory / Fast mode memory tests measured on Windows laptop)
- [x] Phase 6. Strong emotion - **implemented (Fast mode only)** (`conditional_decoder` peaks at 813.8 MB > 700 MB Low Memory limit; fits < 1200 MB Fast mode one part at a time; `resemble-perth` watermark verified at `det=1.0`, `383.4 MB` peak)
- [x] Phase 7. Quality control and export - **finished** (ASR word check, voice consistency, loudness evening, click repair, MP3/M4B/timings export, broken-audio tests, 5-book full-chapter report on Windows laptop: 93.1% mean word accuracy, 0.886 mean voice consistency)
- [x] Phase 8. App - **finished** (local server on `127.0.0.1` + Vite/React/TS/CSS frontend, Phase 6 marked unavailable, Playwright E2E + screenshots passed, 43 MB server peak memory)
- [x] Phase 9. Public demo - **finished** (5 public-domain scenes with full-cast/single toggle, 20-clip blind listening test exporting `emotion-ratings.json`, 2.85 MB total MP3 audio < 50 MB, Playwright E2E + screenshots passed)
- [x] Phase 10. Finish - **finished** (MIT `LICENSE`, `fullcast fetch models`, README with diagram & measured results, `INTERNALS.md`, `INTERVIEW.md`, `RESUME.md`, GitHub Actions CI/Pages/Release, git history audit spotless, fresh clone check passed; stopped before tagging `v1.0.0`)

## Notes for next session

Work stopped here on purpose and was handed over. [HANDOFF.md](HANDOFF.md) has the setup, the known problems and a task list for each phase.

- The test novels have been scored once (`bench/results/phase2_test.json`). Never tune against that result.
- The held-out emotion lines have been scored once (`bench/results/phase3_test.json`, Windows 10 laptop, AI-made labels). Never retrain or retune against that result.
- Fullcast beat both baselines on held-out novels (58.3% vs 47.0% DeBERTa and 40.0% j-hartmann) and no-verb lines (70.1% vs 39.1% and 33.3%), and missed accuracy on held-out verbs vs DeBERTa (62.2% vs 64.4%; macro F1 0.587 vs 0.578).
- Emotion peak memory measured on Windows laptop (`bench/results/emotion_memory.json`): 653 MB and 654 MB (under 700 MB limit).
- All 10 phases are finished! Stopped before creating tag `v1.0.0` or uploading model zips pending Hemang's review.
