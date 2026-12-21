# Public Demo & Blind Listening Test (Phase 9)

Static Vite + React + TypeScript + CSS site (`demo/`, configured with `base: "/fullcast/"` for GitHub Pages) featuring:
- **5 public-domain scenes** with line-by-line highlighted text in each character's colour, emotion/strength/confidence/verb chips, character filtering, and synced **Full cast ↔ Single narrator** switching at the same line.
- **Same-verb, different-emotion contrasts** across `cried`, `whispered`, `laughed`, and `said`.
- **20-clip blind listening test** covering all 8 emotions (`neutral`, `angry`, `sad`, `happy`, `afraid`, `surprised`, `tender`, `sarcastic`) with intended emotions hidden until the listener exports `emotion-ratings.json`.

> **Disclosures:** Strong emotion (Phase 6) has **not been implemented yet**; all demo audio uses **Phase 5 Kokoro `int8` narration** with Kokoro's own English voices (no real-person cloning). Emotion evaluation in Phase 3 used AI-made labels (Claude), not human annotators.

## Audio budget
All **30 committed MP3 files** (5 full-cast scenes + 5 single-narrator scenes + 20 listening-test clips) total **2.85 MB** (well under the 50 MB limit), enforced by `tests/test_demo.py`.

## The 5 full-cast MP3 scenes
- `demo/public/audio/pride-and-prejudice/fullcast.mp3` (and `single.mp3`)
- `demo/public/audio/persuasion/fullcast.mp3` (and `single.mp3`)
- `demo/public/audio/a-room-with-a-view/fullcast.mp3` (and `single.mp3`)
- `demo/public/audio/where-angels-fear-to-tread/fullcast.mp3` (and `single.mp3`)
- `demo/public/audio/alice-in-wonderland/fullcast.mp3` (and `single.mp3`)

## Run locally
```powershell
Set-Location demo
npm run build
npm run preview
```
Then open `http://127.0.0.1:4173/fullcast/`.

## What to judge by ear
Use the **Listening Test (20 clips)** page to rate each emotion blind and export `emotion-ratings.json`. In particular, judge whether `sad`, `afraid`, `tender`, and `sarcastic` come through clearly on Phase 5 Kokoro narration alone.
