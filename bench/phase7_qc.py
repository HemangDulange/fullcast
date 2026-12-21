"""Phase 7 QC and export report across 1 full chapter from each of 5 public-domain books.

Uses PDNC validation and train novels only (never test novels). Saves progress after each book under
work/phase7_progress.json so it can resume cleanly.
usage: python bench/phase7_qc.py
Writes bench/results/phase7_qc.json and sample exports under work/phase7_exports/.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
PROGRESS = WORK / "phase7_progress.json"
EXPORTS = WORK / "phase7_exports"
OUT = ROOT / "bench/results/phase7_qc.json"

BOOKS = [
    ("PrideAndPrejudice", "Jane Austen"),
    ("Persuasion", "Jane Austen"),
    ("ARoomWithAView", "E. M. Forster"),
    ("WhereAngelsFearToTread", "E. M. Forster"),
    ("AlicesAdventuresInWonderland", "Lewis Carroll"),
]


def _pick_chapter(book) -> int:  # type: ignore[no-untyped-def]
    """Pick the shortest real chapter (at least 1,200 characters) so all 5 are full chapters."""
    candidates = [
        (c.end - c.start, c.index)
        for c in book.chapters
        if c.title not in ("Opening", "Full text") and (c.end - c.start) >= 1200
    ]
    if not candidates:
        candidates = [(c.end - c.start, c.index) for c in book.chapters]
    return min(candidates)[1]


def _run_book(name: str, author: str) -> dict[str, object]:
    from fullcast.casting.voices import voice_bank
    from fullcast.data.pdnc import load_novel
    from fullcast.export.audiobook import ChapterAudio, export_chapter_mp3, export_m4b, write_timings
    from fullcast.judge.voiceprint import VoicePrint
    from fullcast.qc.consistency import check_voice_consistency
    from fullcast.qc.repair import loudness_db, normalise_loudness, remove_clicks
    from fullcast.qc.words import WhisperChecker, check_and_retry
    from fullcast.speech.kokoro import RATE, Kokoro
    from fullcast.speech.phonemes import Phonemizer
    from fullcast.speech.render import AudioCache, join, make_jobs, speak
    from fullcast.speech.script import make_script
    from fullcast.text.importers import build_book

    t0 = time.time()
    novel = load_novel(name, "tuning")
    book = build_book(novel.text, name, author)
    ch_idx = _pick_chapter(book)
    ch_title = book.chapters[ch_idx].title or f"Chapter {ch_idx + 1}"

    # Assign two distinct voices from the bank (narrator + quote alternation) without reloading the speaker model.
    bank = voice_bank()
    narrator_voice = bank["bm_george"]
    quote_voices = [bank["bf_emma"], bank["am_adam"]]
    ch_quotes = [q.index for q in book.quotes if q.chapter == ch_idx and q.kind != "mention"]
    speakers_map = {q: (i % 2) for i, q in enumerate(ch_quotes)}

    def voice_of(pid: int | None):  # type: ignore[no-untyped-def]
        return narrator_voice if pid is None else quote_voices[pid]

    pieces = make_script(book, speakers_map, chapters=[ch_idx])
    ph = Phonemizer(ROOT / "models/g2p")
    phonemes = [ph(p.text, british=voice_of(p.speaker).accent == "british") for p in pieces]
    del ph

    cache = AudioCache(WORK / "phase7_cache")
    jobs = make_jobs(pieces, phonemes, voice_of, expressiveness=1.0)
    tts = Kokoro(ROOT / "models/kokoro", "int8", one_part=True)
    speak(jobs, tts, cache)

    # QC 1: click repair + loudness evening on every cached piece before joining.
    clicks_repaired = 0
    piece_levels_before: list[float] = []
    piece_levels_after: list[float] = []
    audio_by_speaker: dict[str, list[np.ndarray]] = {}
    for j in jobs:
        key = j.key("int8")
        clip = cache.read(key)
        piece_levels_before.append(loudness_db(clip))
        clip, n_clicks = remove_clicks(clip)
        clicks_repaired += n_clicks
        clip = normalise_loudness(clip, target_db=-20.0)
        piece_levels_after.append(loudness_db(clip))
        cache.write(key, clip)
        label = "Narrator" if j.piece.speaker is None else f"Char{j.piece.speaker}"
        audio_by_speaker.setdefault(label, []).append(clip)

    # QC 2: faster-whisper word accuracy check (16 kHz array) with retry.
    checker = WhisperChecker("tiny.en")
    word_res = check_and_retry(jobs, cache, tts, checker, max_wer=0.35, retries=1)
    del tts
    del checker

    # QC 3: voice consistency across each character's lines.
    vp = VoicePrint(ROOT / "models/judge/voxceleb_resnet34_LM.onnx")
    cons = check_voice_consistency(audio_by_speaker, vp, rate=RATE, threshold=0.55)
    del vp

    # Export: joined FLAC, MP3 chapter, .m4b with chapter/title/cover, and JSON timings.
    book_dir = EXPORTS / name
    book_dir.mkdir(parents=True, exist_ok=True)
    flac_path = book_dir / "chapter.flac"
    timings = join(jobs, "int8", cache, flac_path)
    duration = timings[-1].end if timings else 0.0
    final_audio, _ = sf.read(str(flac_path), dtype="float32")
    write_timings(timings, book_dir / "timings.json")
    mp3_path = export_chapter_mp3(flac_path, book_dir / "chapter.mp3", title=ch_title, author=author)
    m4b_path = export_m4b(
        [ChapterAudio(ch_title, flac_path, duration)], book_dir / "book.m4b", title=name, author=author
    )

    mean_cons = float(np.mean([c.mean_similarity for c in cons.values()])) if cons else 0.0
    min_cons = float(np.min([c.min_similarity for c in cons.values()])) if cons else 0.0
    return {
        "book": name,
        "author": author,
        "chapter_index": ch_idx,
        "chapter_title": ch_title,
        "pieces": len(jobs),
        "audio_seconds": round(duration, 1),
        "word_accuracy": round(1.0 - word_res.mean_wer, 4),
        "mean_wer": word_res.mean_wer,
        "flagged_lines": word_res.flagged,
        "retried_lines": word_res.retried,
        "improved_lines": word_res.improved,
        "voice_consistency_mean": round(mean_cons, 4),
        "voice_consistency_min": round(min_cons, 4),
        "loudness_db_final": round(loudness_db(np.asarray(final_audio, dtype=np.float32)), 2),
        "piece_loudness_spread_before_db": round(
            float(np.max(piece_levels_before) - np.min(piece_levels_before)) if piece_levels_before else 0.0,
            2,
        ),
        "piece_loudness_spread_after_db": round(
            float(np.max(piece_levels_after) - np.min(piece_levels_after)) if piece_levels_after else 0.0,
            2,
        ),
        "clicks_repaired": clicks_repaired,
        "mp3_bytes": mp3_path.stat().st_size,
        "m4b_bytes": m4b_path.stat().st_size,
        "seconds": round(time.time() - t0, 1),
    }


def main() -> None:
    if len(sys.argv) > 2:
        print(json.dumps(_run_book(sys.argv[1], sys.argv[2])))
        return
    WORK.mkdir(exist_ok=True)
    done: dict[str, dict[str, object]] = (
        json.loads(PROGRESS.read_text(encoding="utf-8")) if PROGRESS.exists() else {}
    )
    for name, author in BOOKS:
        if name in done:
            print(f"Skipping {name} (cached)", flush=True)
            continue
        print(f"Running {name}...", flush=True)
        proc = subprocess.run(
            [sys.executable, __file__, name, author], check=True, capture_output=True, text=True
        )
        row = json.loads(proc.stdout.strip().splitlines()[-1])
        done[name] = row
        PROGRESS.write_text(json.dumps(done, indent=1) + "\n", encoding="utf-8")
        print(name, row, flush=True)

    rows = [done[n] for n, _ in BOOKS]
    out = {
        "date": time.strftime("%Y-%m-%d"),
        "machine": f"{os.cpu_count()} cores, {platform.machine()}, {platform.system()} ({platform.processor()})",
        "phase6_status": "postponed (Phase 7 run on Phase 5 Kokoro int8 output only)",
        "whisper_model": "tiny.en (int8, 16 kHz numpy array)",
        "mean_word_accuracy": round(float(np.mean([r["word_accuracy"] for r in rows])), 4),  # type: ignore[arg-type]
        "mean_voice_consistency": round(float(np.mean([r["voice_consistency_mean"] for r in rows])), 4),  # type: ignore[arg-type]
        "books": done,
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
