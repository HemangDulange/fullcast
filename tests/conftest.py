import pytest

from fullcast.data import pdnc
from fullcast.speakers.attribute import model_folder


def pytest_collection_modifyitems(items):
    """Tests that need a download run when it is there. The reason says how to get it."""
    have = {
        "pdnc": pdnc.available(),
        "models": (model_folder() / "speaker.onnx").exists(),
        "emotion_model": (model_folder().parent / "emotion" / "emotion.onnx").exists(),
    }
    how = {
        "pdnc": "PDNC is not downloaded: run `fullcast fetch pdnc`",
        "models": "the speaker model is not in the models folder: see HANDOFF.md",
        "emotion_model": "the emotion model is not in the models folder: see HANDOFF.md",
    }
    for item in items:
        for need, there in have.items():
            if need in item.keywords and not there:
                item.add_marker(pytest.mark.skip(reason=how[need]))
