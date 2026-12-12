import numpy as np
import pytest

from benchmarks.sync import camera
from volley import engine
from volley.foot_filter import reject_shoes
from volley.geometry import Camera, landmarks, project
from volley.image_tracks import assign
from volley.tracks import remove_stationary_officials


def test_official_filter_respects_moving_players_and_short_clips():
    # Simple elevated, oblique projection. The stand appears inside the court
    # when projected directly onto the floor.
    P = np.array([[30, 0, 50, 640], [0, 30, -32, 320], [0, 0, 0, 1.0]])
    cam = Camera(P[:, [0, 1, 3]], P, 0, False)
    stationary = [np.array([11.0, 4.8]), np.array([2.5, 4.2])]
    centre = np.array([4.0, 0.0])
    frames = [
        [*stationary, centre, np.array([-10.0 - k * 0.045, -4.2])] for k in range(90)
    ]
    assert remove_stationary_officials(frames[:30], [cam] * 30, 24) == 0
    assert remove_stationary_officials(frames, [cam] * 90, 24) == 180
    assert all(len(row) == 2 and row[0] is centre for row in frames)


def person(x):
    return (0.9, np.array([x, 405]), 120, np.array([40, 100, 160]))


def test_image_tracker_compensates_pan_and_never_joins_cuts():
    prev = {0: person(30), 1: person(430)}
    now = [person(625), person(228)]
    transform = np.array([[1, 0, 200], [0, 1, 0], [0, 0, 1]])
    result = assign(prev, now, transform, 24)
    assert result[0] is now[1] and result[1] is now[0]
    assert not (assign(prev, now, None, 24).keys() & prev.keys())
    assert 0 not in assign(prev, [person(1210)], np.eye(3), 24)


def test_slow_shoe_discarded_after_fast_exit():
    # A true low ball passes in front of one foot, then leaves the shot.
    flight = [[240 - k * 28, 460 - 12 * k + k * k, 0.71] for k in range(9)]
    shoe = [[720 + k * 3, 440, 0.9] for k in range(13)]
    targets = [[[124, 425, 100], [733, 440, 120]] for _ in range(22)]
    view = {"ball": flight + shoe}
    reject_shoes(view, 24, targets=targets)
    assert view["ball"] == flight + [None] * 13
    assert view["rejectedNearFeet"] == 13


def test_ground_targets_perspective_and_no_projection():
    player = {"path": [[1, 2, 1]] * 10}
    projection = [[50, 0, 0, 640], [0, 20, -60, 400], [0, 0, 0, 1]]
    view = {"ball": [[690, 440, 0.95]] * 10, "matrices": [None] * 10}
    reject_shoes(view, 24, players=[player])
    assert all(view["ball"])
    view["matrices"] = [projection] * 10
    reject_shoes(view, 24, players=[player])
    assert not any(view["ball"])


def test_confirmed_requires_independent_consistent_corners(monkeypatch):
    monkeypatch.setattr(engine, "features", lambda img: img)
    monkeypatch.setattr(engine, "warp", lambda a, b: np.eye(3))

    def sample(t, offset):
        h = np.array([[35, 0, 600 + offset], [0, 35, 350], [0, 0, 1]])
        return (dict(ref=t, score=0.83), None, Camera(h, None, 2, False))

    first = sample(0, 0)
    assert engine.confirmed([first, sample(0, 0)]) is None
    assert engine.confirmed([first, sample(1, 85)]) is None
    assert engine.confirmed([first, sample(1, 4)]) == first[0]


class FixtureDetector:
    provider = "simulated"

    def __call__(self, frame, quality):
        return np.array([[400, 200, 80, 110, 0.9]]), []


@pytest.mark.parametrize("auto", [False, True], ids=["pixels", "automatic-fallback"])
def test_uncalibrated_never_exports_fake_metrics(numbered_clip, monkeypatch, auto):
    monkeypatch.setattr(engine, "WORK", numbered_clip.parent)
    # A blank court has no image features, even with valid initial landmarks.
    points = project(camera([0, -18, 8]).H, landmarks()).tolist() if auto else []
    view = dict(key=numbered_clip.stem, start=0, ref=0, points=points)
    progress = []
    data = engine.analyze(
        [view],
        "Test",
        0.5,
        12,
        progress.append,
        detector=FixtureDetector(),
        image_only=not auto,
        automatic=auto,
    )
    assert data["imageOnly"]
    assert data["net"] is None
    assert data["views"][0]["matrices"] == data["ball"] == [None] * 6
    assert data["players"][0]["path"] == [[400, 255, 1]] * 6
    assert progress == sorted(progress)
    assert progress[-1] == 1
    engine.save(data, numbered_clip.with_suffix(".rally.json"))
    assert engine.matching_reference(numbered_clip, 0, 0.5) is None


def test_motion_note_keeps_screen_mode_explanation():
    result = engine.note_detectors(
        dict(notes="Pixels.", views=[dict(ballDetector="motion")])
    )
    assert (
        result["notes"].startswith("Pixels.")
        and "Mouvement et contraste" in result["notes"]
    )
