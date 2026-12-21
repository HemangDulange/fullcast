"""Verify the Phase 9 public demo stays under 50 MB of audio and has valid data files."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO_PUBLIC = ROOT / "demo" / "public"
LIMIT_BYTES = 50 * 1024 * 1024


def test_demo_audio_is_under_50_mb():
    audio_dir = DEMO_PUBLIC / "audio"
    files = list(audio_dir.rglob("*.mp3"))
    assert len(files) == 30  # 5 fullcast + 5 single + 20 test clips
    total = sum(p.stat().st_size for p in files)
    assert total < LIMIT_BYTES, f"demo audio is {total / 1e6:.2f} MB (limit 50 MB)"


def test_demo_scenes_and_listening_test_metadata():
    scenes_data = json.loads((DEMO_PUBLIC / "data" / "scenes.json").read_text(encoding="utf-8"))
    assert len(scenes_data["scenes"]) == 5
    assert "Phase 6" in scenes_data["phase6_note"]
    for sc in scenes_data["scenes"]:
        assert (DEMO_PUBLIC / sc["fullcast_audio"]).exists()
        assert (DEMO_PUBLIC / sc["single_audio"]).exists()

    test_data = json.loads((DEMO_PUBLIC / "data" / "listening_test.json").read_text(encoding="utf-8"))
    assert len(test_data["clips"]) == 20
    emotions = {c["intended_emotion"] for c in test_data["clips"]}
    assert emotions == {"neutral", "angry", "sad", "happy", "afraid", "surprised", "tender", "sarcastic"}
    for c in test_data["clips"]:
        assert (DEMO_PUBLIC / c["audio"]).exists()
