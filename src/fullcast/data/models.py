"""Download and verify pre-trained Fullcast model archives from GitHub Releases."""

from __future__ import annotations

import hashlib
import os
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

RELEASE_BASE = "https://github.com/HemangDulange/fullcast/releases/latest/download"
MODELS: tuple[tuple[str, str, str], ...] = (
    (
        "speaker",
        "fullcast-speaker-model.zip",
        "e91e4ae14843d69e239e57e3aeafbb25517207456155cbea165bc320ac24c591",
    ),
    (
        "emotion",
        "fullcast-emotion-model.zip",
        "dd2ba96bbdad0b0a33ffeda136d847ab397e0845358a1eae39f5c855fdc0611a",
    ),
)


def models_root() -> Path:
    return Path(os.environ.get("FULLCAST_MODELS", Path(__file__).resolve().parents[3] / "models"))


def verify_sha256(path: Path, expected: str) -> bool:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower() == expected.lower()


def fetch_models(dest: Path | None = None, base_url: str = RELEASE_BASE) -> list[str]:
    """Download and unpack speaker & emotion model zips into ``dest`` (default ``models/``)."""
    target_root = dest if dest is not None else models_root()
    target_root.mkdir(parents=True, exist_ok=True)
    fetched: list[str] = []
    for name, filename, expected_sha in MODELS:
        url = f"{base_url}/{filename}"
        archive = target_root / filename
        try:
            urllib.request.urlretrieve(url, str(archive))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(
                f"Could not download {filename} from {url} (HTTP {exc.code}). "
                "The release assets may not be uploaded yet; see HANDOFF.md for manual placement."
            ) from exc
        if not verify_sha256(archive, expected_sha):
            archive.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch for {filename}; deleted corrupt download.")
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(
                target_root.parent if name in {p.split("/")[0] for p in zf.namelist()} else target_root
            )
        archive.unlink(missing_ok=True)
        fetched.append(name)
    return fetched
