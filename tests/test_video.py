from unittest.mock import DEFAULT, Mock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import server
from volley import engine
from volley.ball import multi_ball
from volley.video import frame_index, open_video


def test_30hz_reference_follows_the_24hz_decoder_at_half_frames():
    assert [frame_index(k / 24, 30) for k in range(9)] == [0, 1, 3, 4, 5, 6, 8, 9, 10]


@pytest.mark.parametrize("fps,expected", [(24, [1, 2, 3, 4, 5]), (12, [1, 3, 5, 7, 9])])
def test_half_frame_start_has_consistent_timing(numbered_clip, fps, expected):
    with open_video(numbered_clip) as clip:
        frames = list(clip.frames(1 / 48, 5, fps))
        sparse = list(clip.frames(1 / 48, 5, fps, needed={0, 4}))
        assert [round(f.mean() / 10) for f in frames] == expected
        assert [i for i, f in enumerate(sparse) if f is not None] == [0, 4]
        for i in [0, 4]:
            np.testing.assert_array_equal(frames[i], sparse[i])
            np.testing.assert_array_equal(frames[i], clip.at(1 / 48 + i / fps))


@pytest.mark.parametrize(
    "operation,failure,expected",
    [
        ("read", (False, None), [None, 3, 5]),
        ("grab", False, [1, 3, 5]),
        ("set", False, [None, 3, 5]),
    ],
)
def test_stalled_decoder_does_not_shift_later_frames(
    numbered_clip, operation, failure, expected
):
    with open_video(numbered_clip) as clip:
        clip.cap = Mock(wraps=clip.cap)
        getattr(clip.cap, operation).side_effect = [failure, DEFAULT, DEFAULT]
        frames = clip.frames(1 / 24, 3, 12)
        assert [None if f is None else round(f.mean() / 10) for f in frames] == expected


def test_rounding_can_request_the_same_frame_twice(numbered_clip):
    with open_video(numbered_clip) as clip:
        clip.rate = 23.9995
        frames = clip.frames(0.50001 / clip.rate, 4, 24)
        assert [round(f.mean() / 10) for f in frames] == [1, 1, 2, 3]


def test_failed_seek_does_not_return_stale_preview(numbered_clip):
    with open_video(numbered_clip) as clip:
        clip.cap = Mock(wraps=clip.cap)
        clip.cap.set.return_value = False
        assert clip.at(5 / 24) is None


def test_failed_calibration_releases_video(monkeypatch):
    cap = Mock()
    cap.get.side_effect = {
        cv2.CAP_PROP_FPS: 24,
        cv2.CAP_PROP_FRAME_COUNT: 20,
    }.__getitem__
    cap.read.return_value = (True, np.zeros((48, 64, 3), dtype=np.uint8))
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: cap)
    with pytest.raises(ValueError, match="repères"):
        engine.analyze_view(dict(key="clip", ref=0, points=[]), 5, 24, None, None, 1)
    cap.release.assert_called_once()


@pytest.mark.parametrize("time", ["nan", "inf", "-inf"])
def test_invalid_seek_rejected_before_decode(time):
    with TestClient(server.app) as client:
        assert client.get("/api/frame/clip", params={"t": time}).status_code == 422


def test_missing_observations_keep_their_slot_but_truncated_views_fail():
    gap = [None] * 4
    assert multi_ball([gap, gap], [gap, gap]) == gap
    with pytest.raises(ValueError):
        multi_ball([gap, gap], [gap, gap[:-1]])
    with pytest.raises(ValueError):
        multi_ball([gap], [gap, gap])


def test_prepare_failure_cleans_both_files(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "WORK", tmp_path)

    def convert(source, dest, **kwargs):
        dest.write_bytes(source.read_bytes())

    def fail(_):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(server, "transcode", convert)
    monkeypatch.setattr(server, "prepare", fail)
    with (
        TestClient(server.app) as client,
        pytest.raises(RuntimeError, match="interrupted"),
    ):
        client.post(
            "/api/upload",
            files={"file": ("clip.mp4", b"sample")},
            headers={"X-Volley": "local"},
        )
    assert not list(tmp_path.iterdir())
