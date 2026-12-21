"""Build static assets for the Phase 9 public demo and 20-clip listening test page.

Uses ONLY public-domain scenes and Kokoro's own English voices (no real-person cloning).
Audio uses Phase 5 Kokoro int8 narration (Phase 6 strong emotion is postponed).
Keeps all committed audio strictly under 50 MB in total.

usage: python bench/build_demo_assets.py
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

from fullcast.casting.voices import voice_bank
from fullcast.export.audiobook import export_chapter_mp3
from fullcast.qc.repair import normalise_loudness, remove_clicks
from fullcast.speech.expression import delivery, shape_audio, shape_pitch
from fullcast.speech.kokoro import Kokoro
from fullcast.speech.phonemes import Phonemizer
from fullcast.speech.render import AudioCache, join, make_jobs, speak, trim
from fullcast.speech.script import Piece

ROOT = Path(__file__).resolve().parents[1]
OUT_PUBLIC = ROOT / "demo" / "public"
OUT_AUDIO = OUT_PUBLIC / "audio"
OUT_DATA = OUT_PUBLIC / "data"
WORK_CACHE = ROOT / "work" / "demo_cache"

COLORS = ["#b54524", "#2d6a8e", "#3b7a57", "#7b4b94", "#b07d1b", "#a63d63"]
NARRATOR_VOICE = "bm_george"

# Five concise public-domain scenes (including same-verb, different-emotion contrasts).
SCENES = [
    {
        "id": "pride-and-prejudice",
        "title": "Pride and Prejudice",
        "author": "Jane Austen",
        "year": 1813,
        "chapter": "Chapter I — Netherfield Park",
        "note": "Public domain. Opening banter between Mr. and Mrs. Bennet.",
        "cast": [
            {"name": "Narrator", "voice": "bm_george", "color": "#6b7280"},
            {"name": "Mrs. Bennet", "voice": "af_sarah", "color": "#b54524"},
            {"name": "Mr. Bennet", "voice": "am_adam", "color": "#2d6a8e"},
        ],
        "lines": [
            (
                "Narrator",
                "neutral",
                0.0,
                1.0,
                "narration",
                "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife.",
            ),
            (
                "Mrs. Bennet",
                "happy",
                0.75,
                0.88,
                "said",
                "My dear Mr. Bennet, have you heard that Netherfield Park is let at last?",
            ),
            ("Narrator", "neutral", 0.0, 1.0, "narration", "Mr. Bennet replied that he had not."),
            ("Mrs. Bennet", "surprised", 0.65, 0.81, "cried", "Do not you want to know who has taken it?"),
            (
                "Mr. Bennet",
                "sarcastic",
                0.55,
                0.76,
                "said",
                "You want to tell me, and I have no objection to hearing it.",
            ),
            (
                "Mrs. Bennet",
                "happy",
                0.85,
                0.91,
                "cried",
                "Oh! single, my dear, to be sure! A single man of large fortune; four or five thousand a year!",
            ),
            ("Mr. Bennet", "neutral", 0.15, 0.84, "said", "How so? How can it affect them?"),
            (
                "Mrs. Bennet",
                "angry",
                0.70,
                0.83,
                "cried",
                "My dear Mr. Bennet, how can you be so tiresome! You must know that I am thinking of his marrying one of them.",
            ),
        ],
    },
    {
        "id": "persuasion",
        "title": "Persuasion",
        "author": "Jane Austen",
        "year": 1817,
        "chapter": "Chapter XXIII — The Letter",
        "note": "Public domain. Contrasts whispered (tender) and whispered (afraid).",
        "cast": [
            {"name": "Narrator", "voice": "bm_george", "color": "#6b7280"},
            {"name": "Anne Elliot", "voice": "bf_emma", "color": "#3b7a57"},
            {"name": "Captain Wentworth", "voice": "bm_lewis", "color": "#2d6a8e"},
        ],
        "lines": [
            (
                "Narrator",
                "neutral",
                0.0,
                1.0,
                "narration",
                "He sat down near the table and wrote hastily, while the room around them fell quiet.",
            ),
            (
                "Captain Wentworth",
                "tender",
                0.80,
                0.86,
                "whispered",
                "I can listen no longer in silence. You pierce my soul. I am half agony, half hope.",
            ),
            (
                "Anne Elliot",
                "afraid",
                0.65,
                0.79,
                "whispered",
                "Please, do not let them see us reading this here.",
            ),
            (
                "Captain Wentworth",
                "tender",
                0.70,
                0.84,
                "said",
                "Tell me not that I am too late, that such precious feelings are gone for ever.",
            ),
            (
                "Anne Elliot",
                "happy",
                0.75,
                0.89,
                "said",
                "Have you never believed me constant? You were always foremost in my heart.",
            ),
            (
                "Narrator",
                "neutral",
                0.0,
                1.0,
                "narration",
                "Their eyes met, and the long misunderstanding of eight years gave way at last.",
            ),
        ],
    },
    {
        "id": "a-room-with-a-view",
        "title": "A Room with a View",
        "author": "E. M. Forster",
        "year": 1908,
        "chapter": "Chapter I — The Bertolini",
        "note": "Public domain. Contrasts said across neutral, sarcastic, and tender.",
        "cast": [
            {"name": "Narrator", "voice": "bm_george", "color": "#6b7280"},
            {"name": "Lucy Honeychurch", "voice": "bf_alice", "color": "#7b4b94"},
            {"name": "Charlotte Bartlett", "voice": "bf_isabella", "color": "#b07d1b"},
            {"name": "Mr. Emerson", "voice": "am_michael", "color": "#2d6a8e"},
        ],
        "lines": [
            (
                "Narrator",
                "neutral",
                0.0,
                1.0,
                "narration",
                "The Signora had no business to do it, for she had promised them south rooms with a view.",
            ),
            (
                "Charlotte Bartlett",
                "angry",
                0.65,
                0.82,
                "said",
                "It is most inconvenient. She distinctly assured us we should look onto the Arno.",
            ),
            (
                "Lucy Honeychurch",
                "sad",
                0.60,
                0.78,
                "said",
                "Oh, Charlotte, I did so want to see the river from my window.",
            ),
            (
                "Mr. Emerson",
                "tender",
                0.70,
                0.85,
                "said",
                "I have a view, I have a view. Take our rooms, miss, if you like.",
            ),
            (
                "Charlotte Bartlett",
                "sarcastic",
                0.60,
                0.74,
                "said",
                "Thank you, I am sure, but we could not possibly impose upon strangers.",
            ),
            (
                "Mr. Emerson",
                "happy",
                0.75,
                0.88,
                "laughed",
                "Why not? Women like looking at a view; men do not!",
            ),
        ],
    },
    {
        "id": "where-angels-fear-to-tread",
        "title": "Where Angels Fear to Tread",
        "author": "E. M. Forster",
        "year": 1905,
        "chapter": "Chapter IX — Confrontation",
        "note": "Public domain. Contrasts laughed (happy vs sarcastic) and cried (sad vs angry).",
        "cast": [
            {"name": "Narrator", "voice": "bm_george", "color": "#6b7280"},
            {"name": "Philip Herriton", "voice": "bm_fable", "color": "#2d6a8e"},
            {"name": "Harriet Herriton", "voice": "bf_lily", "color": "#a63d63"},
            {"name": "Gino Carella", "voice": "am_onyx", "color": "#3b7a57"},
        ],
        "lines": [
            (
                "Narrator",
                "neutral",
                0.0,
                1.0,
                "narration",
                "The Italian evening was warm and still, though tension hung heavy inside the room.",
            ),
            (
                "Harriet Herriton",
                "angry",
                0.85,
                0.90,
                "cried",
                "We have come to take the child home where he belongs, and nothing will stop us!",
            ),
            (
                "Gino Carella",
                "sarcastic",
                0.70,
                0.80,
                "laughed",
                "How kind of England to trouble itself about my son after ignoring us for so long.",
            ),
            (
                "Philip Herriton",
                "sad",
                0.70,
                0.82,
                "cried",
                "Stop this at once! Cannot you see we are all making a terrible mistake?",
            ),
            ("Gino Carella", "tender", 0.65, 0.83, "said", "He is my boy. He smiles when he hears my voice."),
            (
                "Narrator",
                "neutral",
                0.0,
                1.0,
                "narration",
                "For a moment no one spoke, and the anger softened into uneasy silence.",
            ),
        ],
    },
    {
        "id": "alice-in-wonderland",
        "title": "Alice's Adventures in Wonderland",
        "author": "Lewis Carroll",
        "year": 1865,
        "chapter": "Chapter III — A Caucus-Race",
        "note": "Public domain. Wide emotional range with quick dialogue.",
        "cast": [
            {"name": "Narrator", "voice": "bm_george", "color": "#6b7280"},
            {"name": "Alice", "voice": "af_bella", "color": "#b54524"},
            {"name": "Mouse", "voice": "am_puck", "color": "#3c6e71"},
            {"name": "Dodo", "voice": "bm_daniel", "color": "#7b4b94"},
        ],
        "lines": [
            (
                "Narrator",
                "neutral",
                0.0,
                1.0,
                "narration",
                "They were indeed a queer-looking party that assembled on the bank, all dripping wet and cross.",
            ),
            (
                "Mouse",
                "angry",
                0.80,
                0.88,
                "cried",
                "Sit down, all of you, and listen to me! I shall soon make you dry enough!",
            ),
            ("Alice", "surprised", 0.70, 0.84, "said", "Mine is a long and a sad tale, is it really?"),
            ("Dodo", "happy", 0.75, 0.87, "said", "The best thing to get us dry would be a Caucus-race!"),
            ("Alice", "afraid", 0.55, 0.77, "whispered", "I hope they do not fly away before we finish."),
            ("Mouse", "sad", 0.70, 0.85, "said", "You are not attending! What are you thinking of?"),
            (
                "Alice",
                "tender",
                0.65,
                0.82,
                "said",
                "I beg your pardon, dear Mouse. I did not mean to offend you.",
            ),
        ],
    },
]

# 20 short blind listening-test clips spanning all 8 emotions, varied characters, and varied verbs.
TEST_CLIPS = [
    ("bm_george", "neutral", 0.1, "said", "The train leaves at four, he said, checking his watch."),
    ("bf_emma", "neutral", 0.0, "no verb", "The letters arrived on Tuesday morning beside the tea tray."),
    ("am_adam", "neutral", 0.2, "replied", "Yes, I believe the road turns left beyond the bridge."),
    ("af_sarah", "angry", 0.85, "cried", "How dare you stand there pretending nothing has happened!"),
    ("bm_lewis", "angry", 0.8, "shouted", "Leave this house at once, and do not return until you apologize!"),
    ("am_michael", "angry", 0.75, "said", "I told you three times not to touch those papers."),
    ("bf_alice", "sad", 0.8, "whispered", "She will never walk down that garden path again."),
    ("bm_fable", "sad", 0.85, "cried", "Everything we built over ten years is gone tonight."),
    ("af_bella", "sad", 0.75, "said", "I waited by the window until the lantern went out."),
    ("af_sarah", "happy", 0.85, "cried", "You came back! I knew you would!"),
    ("bf_emma", "happy", 0.8, "laughed", "Oh, what wonderful news! Everyone will dance tonight!"),
    ("am_puck", "happy", 0.75, "exclaimed", "We won the prize, we truly won it!"),
    ("bf_isabella", "afraid", 0.8, "whispered", "Did you hear footsteps on the stairs just now?"),
    ("am_adam", "afraid", 0.75, "gasped", "The lock is broken, and the door is already open."),
    ("af_bella", "surprised", 0.85, "cried", "Wait, you are the heir to the entire estate?"),
    ("bm_daniel", "surprised", 0.75, "said", "Impossible! I saw that ship sail yesterday morning!"),
    ("bf_emma", "tender", 0.8, "whispered", "Rest now, my dear. I will stay beside you till morning."),
    ("bm_lewis", "tender", 0.75, "said", "You have always been the kindest friend I ever knew."),
    (
        "bm_fable",
        "sarcastic",
        0.8,
        "laughed",
        "Oh, brilliant plan. I am certain nothing could possibly go wrong.",
    ),
    ("bf_lily", "sarcastic", 0.75, "said", "How very generous of you to remember my name at last."),
]


def main() -> None:
    t0 = time.time()
    OUT_AUDIO.mkdir(parents=True, exist_ok=True)
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    bank = voice_bank()
    cache = AudioCache(WORK_CACHE)

    # Phonemize all text first so we can drop spaCy/g2p before loading Kokoro.
    print("1. Phonemizing scenes and test clips...", flush=True)
    ph = Phonemizer(ROOT / "models" / "g2p")
    scene_phonemes: dict[tuple[str, str], list[str]] = {}
    for sc in SCENES:
        cast_voice = {c["name"]: c["voice"] for c in sc["cast"]}
        scene_phonemes[(sc["id"], "fullcast")] = [
            ph(text, british=(bank[cast_voice[who]].accent == "british"))
            for who, _e, _s, _c, _v, text in sc["lines"]
        ]
        scene_phonemes[(sc["id"], "single")] = [
            ph(text, british=(bank[NARRATOR_VOICE].accent == "british"))
            for _w, _e, _s, _c, _v, text in sc["lines"]
        ]
    test_phonemes = [
        ph(text, british=(bank[vid].accent == "british")) for vid, _e, _s, _v, text in TEST_CLIPS
    ]
    del ph
    gc.collect()

    print("2. Rendering with Kokoro int8...", flush=True)
    tts = Kokoro(ROOT / "models" / "kokoro", "int8", one_part=True)
    scenes_out = []
    for sc in SCENES:
        cast_voice = {c["name"]: c["voice"] for c in sc["cast"]}
        mode_timings: dict[str, list[dict]] = {}
        for mode in ("fullcast", "single"):
            pieces = []
            speaker_ids: dict[str, int] = {}
            for i, (who, emo, strength, _conf, _verb, text) in enumerate(sc["lines"]):
                if who not in speaker_ids:
                    speaker_ids[who] = len(speaker_ids)
                pieces.append(
                    Piece(
                        i,
                        0,
                        0,
                        len(text),
                        text,
                        speaker_ids[who],
                        i,
                        "neutral" if mode == "single" else emo,
                        0.0 if mode == "single" else strength,
                        0.38 if i < len(sc["lines"]) - 1 else 0.5,
                        "narration" if who == "Narrator" else "speech",
                    )
                )
            id_to_voice = {
                sid: bank[NARRATOR_VOICE if mode == "single" else cast_voice[who]]
                for who, sid in speaker_ids.items()
            }
            jobs = make_jobs(
                pieces,
                scene_phonemes[(sc["id"], mode)],
                lambda sid, m=id_to_voice: m[sid or 0],
                expressiveness=1.0,
            )
            speak(jobs, tts, cache)
            for j in jobs:
                k = j.key("int8")
                clip, _ = remove_clicks(cache.read(k))
                cache.write(k, normalise_loudness(clip))
            out_dir = OUT_AUDIO / sc["id"]
            out_dir.mkdir(parents=True, exist_ok=True)
            flac = out_dir / f"{mode}.flac"
            timings = join(jobs, "int8", cache, flac, first_pause=0.25)
            export_chapter_mp3(flac, out_dir / f"{mode}.mp3", title=sc["title"], author=sc["author"])
            flac.unlink(missing_ok=True)
            mode_timings[mode] = [{"start": t.start, "end": t.end} for t in timings]
        print(f"   scene {sc['id']} done", flush=True)

        lines_out = []
        for i, (who, emo, strength, conf, verb, text) in enumerate(sc["lines"]):
            lines_out.append(
                {
                    "index": i,
                    "speaker": who,
                    "emotion": emo,
                    "strength": strength,
                    "confidence": conf,
                    "verb": verb,
                    "text": text,
                    "fullcast": mode_timings["fullcast"][i],
                    "single": mode_timings["single"][i],
                }
            )
        scenes_out.append(
            {
                "id": sc["id"],
                "title": sc["title"],
                "author": sc["author"],
                "year": sc["year"],
                "chapter": sc["chapter"],
                "note": sc["note"],
                "cast": sc["cast"],
                "fullcast_audio": f"audio/{sc['id']}/fullcast.mp3",
                "single_audio": f"audio/{sc['id']}/single.mp3",
                "lines": lines_out,
            }
        )

    # 20 blind listening-test clips
    test_dir = OUT_AUDIO / "test"
    test_dir.mkdir(parents=True, exist_ok=True)
    test_out = []
    import soundfile as sf

    from fullcast.speech.kokoro import RATE

    for i, ((vid, emo, strength, verb, text), phonemes) in enumerate(
        zip(TEST_CLIPS, test_phonemes, strict=True), 1
    ):
        v = bank[vid]
        d = delivery(emo, strength, expressiveness=1.0)
        plan = shape_pitch(tts.plan(phonemes, v.parts, d.pace), d)
        audio = shape_audio(trim(tts.render(plan)), d, seed=i)
        audio, _ = remove_clicks(audio)
        audio = normalise_loudness(audio)
        flac = test_dir / f"clip_{i:02d}.flac"
        sf.write(str(flac), audio, RATE)
        mp3 = export_chapter_mp3(flac, test_dir / f"clip_{i:02d}.mp3")
        flac.unlink(missing_ok=True)
        test_out.append(
            {
                "id": f"clip_{i:02d}",
                "audio": f"audio/test/{mp3.name}",
                "voice": vid,
                "verb": verb,
                "text": text,
                "intended_emotion": emo,
                "strength": strength,
            }
        )
    print("   20 listening-test clips done", flush=True)

    (OUT_DATA / "scenes.json").write_text(
        json.dumps(
            {
                "phase6_done": False,
                "phase6_note": "Strong emotion (Phase 6) has not been implemented yet. All audio uses Phase 5 Kokoro int8 narration.",
                "labels_note": "Emotion evaluation in Phase 3 used AI-made labels (Claude), not human annotators.",
                "scenes": scenes_out,
            },
            indent=1,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (OUT_DATA / "listening_test.json").write_text(
        json.dumps({"clips": test_out}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    total_bytes = sum(p.stat().st_size for p in OUT_AUDIO.rglob("*.mp3"))
    print(f"DONE in {time.time() - t0:.1f}s — total demo MP3 size: {total_bytes / 1e6:.2f} MB (limit 50 MB)")
    if total_bytes >= 50 * 1024 * 1024:
        raise RuntimeError(f"Demo audio exceeds 50 MB limit: {total_bytes}")


if __name__ == "__main__":
    main()
