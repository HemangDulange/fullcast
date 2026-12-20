import pytest

from fullcast.data import pdnc
from fullcast.speakers.attribute import model_folder


def pytest_collection_modifyitems(items):
    """Tests that need a download run when it is there. The reason says how to get it."""
    have = {
        "pdnc": pdnc.available(),
        "models": (model_folder() / "speaker.onnx").exists(),
        "emotion_model": (model_folder().parent / "emotion" / "emotion.onnx").exists(),
        "g2p_model": (model_folder().parent / "g2p" / "g2p.onnx").exists(),
        "kokoro_model": (model_folder().parent / "kokoro" / "plan-int8.onnx").exists()
        and (model_folder().parent / "kokoro" / "render-int8.onnx").exists(),
    }
    how = {
        "pdnc": "PDNC is not downloaded: run `fullcast fetch pdnc`",
        "models": "the speaker model is not in the models folder: see HANDOFF.md",
        "emotion_model": "the emotion model is not in the models folder: see HANDOFF.md",
        "g2p_model": "the g2p model is not in models/g2p: see HANDOFF.md",
        "kokoro_model": "the split Kokoro model files are not in models/kokoro: see HANDOFF.md",
    }
    for item in items:
        for need, there in have.items():
            if need in item.keywords and not there:
                item.add_marker(pytest.mark.skip(reason=how[need]))
