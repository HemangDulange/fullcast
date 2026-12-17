import pytest

from fullcast.data import pdnc


def pytest_collection_modifyitems(items):
    """Tests that need a download run when it is there. CI downloads PDNC, so nothing is skipped there."""
    if pdnc.available():
        return
    missing = pytest.mark.skip(reason="PDNC is not downloaded: run `fullcast fetch pdnc`")
    for item in items:
        if "pdnc" in item.keywords:
            item.add_marker(missing)
