"""Recording regressions require an explicit opt-in and fail if the data is missing."""

import cv2
import numpy as np
import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--recordings", action="store_true", help="Include local video regressions"
    )


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--recordings"):
        local = pytest.mark.skip(
            reason="Requires the local match library (--recordings)"
        )
        for item in items:
            if "recordings" in item.keywords:
                item.add_marker(local)


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import server
    from volley import engine

    monkeypatch.setattr(server, "WORK", tmp_path)
    monkeypatch.setattr(engine, "WORK", tmp_path)
    monkeypatch.setattr(server, "jobs", {})
    monkeypatch.setattr(server, "drafts", {})
    monkeypatch.setattr(server, "in_use", set())
    with TestClient(server.app) as http:
        yield http


@pytest.fixture
def numbered_clip(tmp_path):
    """Each image encodes its original frame number in its intensity."""
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (1280, 720)
    )
    assert writer.isOpened()
    try:
        for k in range(24):
            writer.write(np.full((720, 1280, 3), 10 * k, dtype=np.uint8))
    finally:
        writer.release()
    return path
