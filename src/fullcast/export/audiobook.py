"""Export finished chapters as MP3 files, an .m4b audiobook with chapters/cover, and JSON timings."""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import tempfile
import zlib
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from fullcast.speech.render import Timing


@dataclass(slots=True)
class ChapterAudio:
    title: str
    audio_path: Path
    duration_seconds: float


def find_ffmpeg() -> str:
    """Locate ``ffmpeg`` on PATH or fall back to ``imageio-ffmpeg`` inside the venv."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except ImportError as exc:
        raise RuntimeError(
            "ffmpeg is not installed. Install imageio-ffmpeg in .venv or add ffmpeg to PATH."
        ) from exc


def write_timings(timings: Sequence[Timing], target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps([asdict(t) for t in timings], indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return target


def make_cover_png(target: Path, width: int = 320, height: int = 320) -> Path:
    """Generate a clean minimal solid-gradient PNG cover using pure stdlib (no Pillow required)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # filter type 0 (None)
        t = y / max(1, height - 1)
        r = int(28 + 30 * t)
        g = int(34 + 26 * (1 - t))
        b = int(52 + 38 * (1 - t))
        rows.extend(bytes((r, g, b)) * width)

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(rows)))
        + chunk(b"IEND", b"")
    )
    target.write_bytes(png)
    return target


def _escape_meta(value: str) -> str:
    return value.replace("\\", "\\\\").replace("=", "\\=").replace(";", "\\;").replace("#", "\\#")


def _ffmetadata(title: str, author: str, chapters: Sequence[ChapterAudio]) -> str:
    lines = [
        ";FFMETADATA1",
        f"title={_escape_meta(title)}",
        f"artist={_escape_meta(author)}",
        f"album={_escape_meta(title)}",
    ]
    start_ms = 0
    for ch in chapters:
        end_ms = start_ms + max(1, round(ch.duration_seconds * 1000))
        lines += [
            "",
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={start_ms}",
            f"END={end_ms}",
            f"title={_escape_meta(ch.title)}",
        ]
        start_ms = end_ms
    return "\n".join(lines) + "\n"


def export_chapter_mp3(source: Path, target: Path, title: str = "", author: str = "") -> Path:
    """Encode a single chapter audio file as 64 kbps mono 24 kHz MP3."""
    ffmpeg = find_ffmpeg()
    target.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(source)]
    if title:
        cmd += ["-metadata", f"title={title}"]
    if author:
        cmd += ["-metadata", f"artist={author}"]
    cmd += ["-codec:a", "libmp3lame", "-b:a", "64k", "-ar", "24000", "-ac", "1", str(target)]
    subprocess.run(cmd, check=True)
    return target


def export_m4b(
    chapters: Sequence[ChapterAudio],
    target: Path,
    title: str,
    author: str,
    cover_png: Path | None = None,
) -> Path:
    """Combine chapter audio files into one ``.m4b`` with chapter markers, title, author, and cover."""
    if not chapters:
        raise ValueError("At least one chapter is required to export an .m4b audiobook.")
    ffmpeg = find_ffmpeg()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        cover = (
            cover_png
            if cover_png is not None and cover_png.exists()
            else make_cover_png(tmp_dir / "cover.png")
        )
        concat_file = tmp_dir / "concat.txt"
        concat_lines = [
            f"file '{str(ch.audio_path.resolve()).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
            for ch in chapters
        ]
        concat_file.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
        meta_file = tmp_dir / "metadata.txt"
        meta_file.write_text(_ffmetadata(title, author, chapters), encoding="utf-8")
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-i",
            str(meta_file),
            "-i",
            str(cover),
            "-map",
            "0:a",
            "-map",
            "2:v",
            "-map_metadata",
            "1",
            "-map_chapters",
            "1",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-c:v",
            "png",
            "-disposition:v:0",
            "attached_pic",
            "-movflags",
            "+faststart",
            str(target),
        ]
        subprocess.run(cmd, check=True)
    return target
