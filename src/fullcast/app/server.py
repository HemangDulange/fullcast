"""Local HTTP server for the Fullcast web app (bound strictly to 127.0.0.1).

Uses only the Python standard library so runtime dependencies and peak memory stay minimal.
"""

from __future__ import annotations

import json
import mimetypes
import re
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fullcast import __version__
from fullcast.casting.cast import NARRATOR, Cast, Role
from fullcast.casting.voices import voice_bank
from fullcast.emotion import EMOTIONS
from fullcast.emotion.read import emotion_folder
from fullcast.export.audiobook import ChapterAudio, export_chapter_mp3, export_m4b, write_timings
from fullcast.speakers.attribute import model_folder
from fullcast.speakers.characters import find_characters
from fullcast.speech.strong_emotion import allowed_in_mode, status_info
from fullcast.text.importers import build_book

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DIST = ROOT / "web" / "dist"
DEFAULT_DATA = ROOT / "work" / "projects"

_SAFE_NAME = re.compile(r"^[a-zA-Z0-9._-]+$")
_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}
_STOP: dict[str, threading.Event] = {}


def _free_ram_gb() -> float:
    try:
        import psutil

        return round(float(psutil.virtual_memory().available) / (1024**3), 2)
    except Exception:
        return 0.0


def _default_mode() -> str:
    free = _free_ram_gb()
    return "low" if free == 0.0 or free < 3.0 else "fast"


def _project_dir(data_root: Path, project_id: str) -> Path:
    if not _SAFE_NAME.match(project_id):
        raise ValueError("Invalid project id.")
    return data_root / project_id


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _create_project(data_root: Path, title: str, author: str, text: str) -> dict[str, Any]:
    book = build_book(text, title or "Untitled Book", author or "Unknown Author")
    people = find_characters(book)
    pid = uuid.uuid4().hex[:10]
    pdir = data_root / pid
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "book.txt").write_text(text, encoding="utf-8")

    # Quick initial cast without running the heavy speaker model on upload.
    bank = voice_bank()
    brit_m = [v.id for v in bank.voices if v.accent == "british" and v.gender == "M"]
    brit_f = [v.id for v in bank.voices if v.accent == "british" and v.gender == "F"]
    roles = [Role(NARRATOR, [], "U", "adult", [], 0, "bm_george", [], "default narrator", "fullcast", True)]
    mi, fi = 1, 0
    for p in people[:20]:
        if p.narrator:
            continue
        if p.gender == "F" and brit_f:
            vid = brit_f[fi % len(brit_f)]
            fi += 1
        elif brit_m:
            vid = brit_m[mi % len(brit_m)]
            mi += 1
        else:
            vid = bank.voices[0].id
        roles.append(
            Role(p.name, sorted({p.name, *p.aliases}), p.gender, "adult", [], 0, vid, [], "initial cast")
        )
    cast = Cast(book.title, roles)
    cast.save(pdir / "cast.json")

    # Build spoken line entries with initial round-robin/name-matched speaker guesses.
    char_names = [r.name for r in roles if r.name != NARRATOR]
    lines: list[dict[str, Any]] = []
    for idx, q in enumerate(q for q in book.quotes if q.kind != "mention"):
        snippet = q.words(book.text)
        # Lightweight deterministic cue check for initial display before full attribution.
        speaker = ""
        conf = 0.35
        ctx = book.text[max(0, q.parts[0].start - 40) : min(len(book.text), q.parts[-1].end + 60)]
        for cname in char_names:
            if cname in ctx or cname.split()[-1] in ctx:
                speaker = cname
                conf = 0.82
                break
        if not speaker and char_names:
            speaker = char_names[idx % len(char_names)]
            conf = 0.42
        lines.append(
            {
                "index": idx,
                "quote": q.index,
                "chapter": q.chapter + 1,
                "text": snippet,
                "speaker": speaker,
                "confidence": conf,
                "confirmed": False,
                "emotion": "neutral",
                "strength": 0.0,
            }
        )
    # Update line counts on cast roles.
    for r in cast.roles:
        if r.name != NARRATOR:
            r.lines = sum(1 for ln in lines if ln["speaker"] == r.name)
    cast.save(pdir / "cast.json")

    meta = {
        "id": pid,
        "title": book.title,
        "author": book.author,
        "chapters": len(book.chapters),
        "paragraphs": len(book.paragraphs),
        "lines": len(lines),
        "expressiveness": 1.0,
        "mode": _default_mode(),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "exports": {},
    }
    _save_json(pdir / "project.json", meta)
    _save_json(pdir / "lines.json", lines)
    return meta


def _apply_speaker_correction(pdir: Path, line_index: int, speaker: str) -> dict[str, Any]:
    lines: list[dict[str, Any]] = _load_json(pdir / "lines.json")
    if line_index < 0 or line_index >= len(lines):
        raise IndexError("Line index out of range.")
    lines[line_index]["speaker"] = speaker
    lines[line_index]["confidence"] = 1.0
    lines[line_index]["confirmed"] = True

    # Propagate to nearby unconfirmed lines using alternating turn-taking cues.
    updated_nearby = 0
    for offset in (-2, 2):
        j = line_index + offset
        if (
            0 <= j < len(lines)
            and not lines[j]["confirmed"]
            and lines[j]["chapter"] == lines[line_index]["chapter"]
            and lines[j]["confidence"] < 0.65
        ):
            lines[j]["speaker"] = speaker
            lines[j]["confidence"] = round(min(0.74, float(lines[j]["confidence"]) + 0.18), 2)
            updated_nearby += 1
    _save_json(pdir / "lines.json", lines)

    # Refresh line counts in cast.json.
    cast = Cast.load(pdir / "cast.json")
    for r in cast.roles:
        if r.name != NARRATOR:
            r.lines = sum(1 for ln in lines if ln["speaker"] == r.name)
    cast.save(pdir / "cast.json")
    return {"line": lines[line_index], "updated_nearby": updated_nearby}


def _run_export(pdir: Path) -> dict[str, str]:
    meta: dict[str, Any] = _load_json(pdir / "project.json")
    flac = pdir / "chapter.flac"
    if not flac.exists():
        raise FileNotFoundError("No rendered chapter audio yet. Generate audio first.")
    timings_path = pdir / "timings.json"
    timings_raw = _load_json(timings_path) if timings_path.exists() else []
    duration = float(timings_raw[-1]["end"]) if timings_raw else 1.0
    mp3 = export_chapter_mp3(flac, pdir / "chapter.mp3", title="Chapter 1", author=str(meta["author"]))
    m4b = export_m4b(
        [ChapterAudio("Chapter 1", flac, duration)],
        pdir / "book.m4b",
        title=str(meta["title"]),
        author=str(meta["author"]),
    )
    meta["exports"] = {"mp3": mp3.name, "m4b": m4b.name, "timings": timings_path.name}
    _save_json(pdir / "project.json", meta)
    return dict(meta["exports"])


def _start_generation(pdir: Path, project_id: str, mode: str) -> dict[str, Any]:
    with _LOCK:
        cur = _JOBS.get(project_id)
        if cur and cur["status"] == "running":
            return cur
        stop_ev = threading.Event()
        _STOP[project_id] = stop_ev
        job: dict[str, Any] = {
            "status": "running",
            "stage": "preparing",
            "done": 0,
            "total": 1,
            "eta_seconds": None,
            "mode": mode,
            "error": None,
        }
        _JOBS[project_id] = job

    def worker() -> None:
        t0 = time.time()
        try:
            import gc

            from fullcast.qc.repair import normalise_loudness, remove_clicks
            from fullcast.speech.kokoro import Kokoro
            from fullcast.speech.phonemes import Phonemizer
            from fullcast.speech.render import AudioCache, join, make_jobs, speak
            from fullcast.speech.script import make_script

            meta = _load_json(pdir / "project.json")
            lines = _load_json(pdir / "lines.json")
            cast = Cast.load(pdir / "cast.json")
            bank = voice_bank()
            book = build_book((pdir / "book.txt").read_text(encoding="utf-8"), meta["title"], meta["author"])
            role_by_name = {r.name: r for r in cast.roles}
            id_by_name = {r.name: i for i, r in enumerate(cast.roles)}
            speakers_map = {int(ln["quote"]): id_by_name.get(ln["speaker"]) for ln in lines}
            feelings_map = {int(ln["quote"]): (str(ln["emotion"]), float(ln["strength"])) for ln in lines}
            pieces = make_script(book, speakers_map, feelings_map, chapters=[0])

            def voice_of(pid_i: int | None):  # type: ignore[no-untyped-def]
                if pid_i is None or pid_i >= len(cast.roles):
                    return bank[role_by_name[NARRATOR].voice]
                return bank[cast.roles[pid_i].voice]

            job["stage"] = "phonemizing"
            job["total"] = max(1, len(pieces))
            ph = Phonemizer(model_folder().parent / "g2p")
            phonemes = [ph(p.text, british=(voice_of(p.speaker).accent == "british")) for p in pieces]
            del ph
            gc.collect()

            precision = "fp32" if mode == "fast" else "int8"
            tts = Kokoro(model_folder().parent / "kokoro", precision, one_part=True)
            cache = AudioCache(pdir / "audio_cache")
            rjobs = make_jobs(
                pieces, phonemes, voice_of, expressiveness=float(meta.get("expressiveness", 1.0))
            )
            job["stage"] = "synthesizing"
            job["total"] = max(1, len(rjobs))

            def on_progress(done: int, total: int) -> None:
                job["done"] = done
                job["total"] = max(1, total)
                elapsed = time.time() - t0
                if done > 0:
                    job["eta_seconds"] = round(elapsed * (total - done) / done, 1)

            speak(rjobs, tts, cache, progress=on_progress, stop=stop_ev.is_set)
            del tts
            gc.collect()

            if stop_ev.is_set():
                job["status"] = "stopped"
                job["stage"] = "stopped"
                return

            job["stage"] = "normalizing"
            for rj in rjobs:
                k = rj.key(precision)
                if cache.has(k):
                    clip, _ = remove_clicks(cache.read(k))
                    cache.write(k, normalise_loudness(clip))

            job["stage"] = "joining"
            timings = join(rjobs, precision, cache, pdir / "chapter.flac")
            write_timings(timings, pdir / "timings.json")
            job["stage"] = "exporting"
            _run_export(pdir)
            job["status"] = "done"
            job["stage"] = "done"
            job["done"] = job["total"]
            job["eta_seconds"] = 0.0
        except Exception as exc:
            job["status"] = "error"
            job["stage"] = "error"
            job["error"] = str(exc)

    threading.Thread(target=worker, daemon=True).start()
    return job


def make_handler(dist_dir: Path, data_root: Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return dict(json.loads(raw.decode("utf-8")))

        def _serve_file(self, path: Path, allow_range: bool = False) -> None:
            if not path.exists() or not path.is_file():
                self._json({"error": "File not found."}, 404)
                return
            size = path.stat().st_size
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            rng = self.headers.get("Range")
            if allow_range and rng and rng.startswith("bytes="):
                spec = rng[6:].split(",")[0].strip()
                a_s, b_s = spec.split("-", 1)
                start = int(a_s) if a_s else 0
                end = int(b_s) if b_s else size - 1
                end = min(end, size - 1)
                length = max(0, end - start + 1)
                with path.open("rb") as fh:
                    fh.seek(start)
                    data = fh.read(length)
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            if allow_range:
                self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path == "/api/health":
                    self._json(
                        {
                            "version": __version__,
                            "free_ram_gb": _free_ram_gb(),
                            "default_mode": _default_mode(),
                            "emotions": list(EMOTIONS),
                            **status_info(),
                            "models": {
                                "speaker": (model_folder() / "speaker.onnx").exists(),
                                "emotion": (emotion_folder() / "emotion.onnx").exists(),
                                "g2p": (model_folder().parent / "g2p" / "g2p.onnx").exists(),
                                "kokoro_int8": (model_folder().parent / "kokoro" / "plan-int8.onnx").exists(),
                                "kokoro_fp32": (model_folder().parent / "kokoro" / "plan-fp32.onnx").exists(),
                            },
                        }
                    )
                    return
                if path == "/api/voices":
                    bank = voice_bank()
                    self._json(
                        {
                            "voices": [
                                {
                                    "id": v.id,
                                    "gender": v.gender,
                                    "accent": v.accent,
                                    "pitch": v.pitch,
                                    "pace": v.pace,
                                    "is_blend": len(v.parts) > 1,
                                }
                                for v in bank.voices
                            ]
                        }
                    )
                    return
                if path == "/api/projects":
                    projects = []
                    if data_root.exists():
                        for d in sorted(data_root.iterdir()):
                            mp = d / "project.json"
                            if mp.exists():
                                projects.append(_load_json(mp))
                    self._json({"projects": projects})
                    return

                parts = [p for p in path.split("/") if p]
                if len(parts) >= 3 and parts[0] == "api" and parts[1] == "projects":
                    pid = parts[2]
                    pdir = _project_dir(data_root, pid)
                    if not (pdir / "project.json").exists():
                        self._json({"error": "Project not found."}, 404)
                        return
                    if len(parts) == 3:
                        self._json(_load_json(pdir / "project.json"))
                        return
                    sub = parts[3]
                    if sub == "cast":
                        from dataclasses import asdict

                        self._json(asdict(Cast.load(pdir / "cast.json")))
                        return
                    if sub == "lines":
                        self._json({"lines": _load_json(pdir / "lines.json")})
                        return
                    if sub == "timings":
                        tp = pdir / "timings.json"
                        self._json({"timings": _load_json(tp) if tp.exists() else []})
                        return
                    if sub == "status":
                        self._json(_JOBS.get(pid, {"status": "idle", "stage": "idle", "done": 0, "total": 0}))
                        return
                    if sub == "audio" and len(parts) == 5:
                        fname = parts[4]
                        if not _SAFE_NAME.match(fname):
                            self._json({"error": "Invalid filename."}, 400)
                            return
                        self._serve_file(pdir / fname, allow_range=True)
                        return
                # Serve built frontend assets with SPA fallback.
                if dist_dir.exists():
                    rel = path.lstrip("/") or "index.html"
                    cand = (dist_dir / rel).resolve()
                    if str(cand).startswith(str(dist_dir.resolve())) and cand.is_file():
                        self._serve_file(cand)
                        return
                    index = dist_dir / "index.html"
                    if index.exists():
                        self._serve_file(index)
                        return
                self._json({"error": "Not found. Build the frontend in web/ with npm run build."}, 404)
            except Exception as exc:
                self._json({"error": str(exc)}, 400)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_body()
                if path == "/api/import":
                    text = str(body.get("text", "")).strip()
                    if not text:
                        self._json({"error": "Book text cannot be empty."}, 400)
                        return
                    meta = _create_project(
                        data_root,
                        str(body.get("title", "Untitled Book")),
                        str(body.get("author", "Unknown Author")),
                        text,
                    )
                    self._json(meta, 201)
                    return

                parts = [p for p in path.split("/") if p]
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "projects":
                    pid, sub = parts[2], parts[3]
                    pdir = _project_dir(data_root, pid)
                    if not (pdir / "project.json").exists():
                        self._json({"error": "Project not found."}, 404)
                        return
                    if sub == "speaker":
                        res = _apply_speaker_correction(pdir, int(body["index"]), str(body["speaker"]))
                        self._json(res)
                        return
                    if sub == "emotion":
                        lines: list[dict[str, Any]] = _load_json(pdir / "lines.json")
                        idx = int(body["index"])
                        emo = str(body["emotion"])
                        if emo not in EMOTIONS:
                            self._json({"error": f"Unknown emotion: {emo}"}, 400)
                            return
                        lines[idx]["emotion"] = emo
                        lines[idx]["strength"] = max(0.0, min(1.0, float(body.get("strength", 0.6))))
                        _save_json(pdir / "lines.json", lines)
                        self._json({"line": lines[idx]})
                        return
                    if sub == "expressiveness":
                        meta = _load_json(pdir / "project.json")
                        meta["expressiveness"] = max(0.0, min(1.5, float(body.get("expressiveness", 1.0))))
                        _save_json(pdir / "project.json", meta)
                        self._json(meta)
                        return
                    if sub == "generate":
                        mode = str(body.get("mode", _default_mode()))
                        strong_setting = str(body.get("strong_emotion_setting", "off"))
                        if (body.get("strong_emotion") or strong_setting != "off") and not allowed_in_mode(
                            mode
                        ):
                            self._json(
                                {
                                    "error": (
                                        "Strong emotion is available in Fast mode only "
                                        "(conditional_decoder needs 813.8 MB, exceeding the 700 MB Low Memory limit)."
                                    )
                                },
                                400,
                            )
                            return
                        self._json(_start_generation(pdir, pid, mode))
                        return
                    if sub == "stop":
                        if pid in _STOP:
                            _STOP[pid].set()
                        self._json({"ok": True})
                        return
                    if sub == "export":
                        self._json({"exports": _run_export(pdir)})
                        return
                self._json({"error": "Not found."}, 404)
            except Exception as exc:
                self._json({"error": str(exc)}, 400)

        def do_PUT(self) -> None:
            parsed = urlparse(self.path)
            parts = [p for p in parsed.path.split("/") if p]
            try:
                body = self._read_body()
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "projects" and parts[3] == "cast":
                    pdir = _project_dir(data_root, parts[2])
                    if not (pdir / "project.json").exists():
                        self._json({"error": "Project not found."}, 404)
                        return
                    cast = Cast.load(pdir / "cast.json")
                    by_name = {r.name: r for r in cast.roles}
                    bank = voice_bank()
                    for item in body.get("roles", []):
                        role = by_name.get(str(item["name"]))
                        vid = str(item["voice"])
                        if role is not None and vid in bank.index:
                            role.voice = vid
                            role.chosen_by = "reader"
                    cast.save(pdir / "cast.json")
                    from dataclasses import asdict

                    self._json(asdict(cast))
                    return
                self._json({"error": "Not found."}, 404)
            except Exception as exc:
                self._json({"error": str(exc)}, 400)

    return Handler


def create_server(
    port: int = 8765,
    dist_dir: Path = DEFAULT_DIST,
    data_root: Path = DEFAULT_DATA,
) -> ThreadingHTTPServer:
    data_root.mkdir(parents=True, exist_ok=True)
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(dist_dir, data_root))


def serve(port: int = 8765, dist_dir: Path = DEFAULT_DIST, data_root: Path = DEFAULT_DATA) -> None:
    server = create_server(port=port, dist_dir=dist_dir, data_root=data_root)
    print(f"Fullcast app running at http://127.0.0.1:{port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Fullcast app.", flush=True)
    finally:
        server.server_close()
