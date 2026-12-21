"""API tests for the local Fullcast web app server (bound to 127.0.0.1)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

from fullcast.app.server import create_server


@pytest.fixture
def app_url(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html><body>Fullcast</body></html>", encoding="utf-8")
    server = create_server(port=0, dist_dir=dist, data_root=tmp_path / "projects")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


def _req(url: str, method: str = "GET", body: dict | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_health_reports_strong_emotion_fast_mode_only(app_url):
    status, data = _req(f"{app_url}/api/health")
    assert status == 200
    assert "strong_emotion_available" in data
    assert "strong_emotion_modes" in data
    if data["strong_emotion_available"]:
        assert data["strong_emotion_modes"] == ["fast"]
    assert data["default_mode"] in ("low", "fast")


def test_import_review_propagate_emotion_and_cast_flow(app_url):
    sample = (
        "CHAPTER I\n\n"
        "“Hello there,” said Alice.\n\n"
        "“Good morning,” said Bob.\n\n"
        "“How are you?”\n\n"
        "“Very well, thank you.”\n"
    )
    status, proj = _req(
        f"{app_url}/api/import",
        method="POST",
        body={"title": "Test Story", "author": "Tester", "text": sample},
    )
    assert status == 201
    pid = proj["id"]
    assert proj["lines"] == 4

    # Edit cast voice.
    _, cast = _req(f"{app_url}/api/projects/{pid}/cast")
    assert cast["roles"][0]["name"] == "Narrator"
    cast["roles"][0]["voice"] = "bm_lewis"
    _, updated_cast = _req(f"{app_url}/api/projects/{pid}/cast", method="PUT", body={"roles": cast["roles"]})
    assert updated_cast["roles"][0]["voice"] == "bm_lewis"
    assert updated_cast["roles"][0]["chosen_by"] == "reader"

    # Confirm line 0 speaker -> propagates to unconfirmed line 2 if uncertain.
    _, corr = _req(
        f"{app_url}/api/projects/{pid}/speaker",
        method="POST",
        body={"index": 0, "speaker": "Alice"},
    )
    assert corr["line"]["confirmed"] is True
    assert corr["line"]["speaker"] == "Alice"

    # Edit emotion.
    _, emo = _req(
        f"{app_url}/api/projects/{pid}/emotion",
        method="POST",
        body={"index": 0, "emotion": "happy", "strength": 0.8},
    )
    assert emo["line"]["emotion"] == "happy"
    assert emo["line"]["strength"] == 0.8

    # Reject strong_emotion in Low Memory mode honestly.
    with pytest.raises(urllib.error.HTTPError) as exc:
        _req(
            f"{app_url}/api/projects/{pid}/generate",
            method="POST",
            body={"mode": "low", "strong_emotion_setting": "strong"},
        )
    assert exc.value.code == 400
