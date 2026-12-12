"""Player tracking through jumps and gaps in detections."""

import json
from contextlib import nullcontext
from itertools import repeat
from unittest.mock import Mock

import numpy as np
import pytest

from benchmarks.sync import camera
from volley import engine, tracks
from volley.geometry import Camera, landmarks, project
from volley.identity import crossing_checks


@pytest.mark.parametrize("fps", [12, 24])
def test_jump_and_out_and_back_run_with_identical_foot_pixels(fps, monkeypatch):
    cam = camera([0, -18, 6])
    image = np.zeros((720, 1280, 3), np.uint8)
    time = np.arange(-fps, fps) / fps
    z = np.maximum(0, 0.6 - 4.905 * time**2)
    xyz = np.column_stack((np.full(len(z), -0.7), np.zeros(len(z)), z))
    feet = project(cam.P, xyz)
    source = dict(
        key="jump", ref=0, fixed=True, points=project(cam.H, landmarks()).tolist()
    )
    clip = Mock(rate=fps)
    clip.at.return_value = image
    clip.frames.side_effect = lambda start, n, fps: repeat(image, n)
    monkeypatch.setattr(engine, "open_video", lambda path: nullcontext(clip))
    monkeypatch.setattr(engine, "candidates", lambda *_: [])

    def trace(positions, *, miss_apex=False):
        heads = project(cam.P, positions + [0, 0, 1.85])
        frames = []
        for (x, y), height in zip(feet, feet[:, 1] - heads[:, 1], strict=True):
            boxes = np.array([[x, y - height / 2, height / 4, height, 0.95]])
            frames.append((boxes, []))
        if miss_apex:
            frames[fps] = (np.empty((0, 5)), [])
        detector = Mock(provider="synthetic", side_effect=frames)
        result = engine.analyze([source], "Jump", len(z) / fps, fps, detector=detector)
        return result["players"][0]

    jumper = trace(xyz)
    takeoff, landing = np.flatnonzero(z > 0)[[0, -1]] + [0, 1]
    assert jumper["airborne"] == [[takeoff, landing]]
    assert trace(xyz, miss_apex=True)["airborne"] == jumper["airborne"]
    assert jumper["segments"] == [[0, takeoff], [landing, len(z)]]
    visible = np.array([p[:2] for p in jumper["path"] if p])
    assert np.ptp(visible, axis=0).max() < 0.01

    runner = trace(np.c_[cam.floor(feet), np.zeros(len(z))])
    assert runner["segments"] == [[0, len(z)]]
    assert runner["path"][fps][1] - runner["path"][0][1] > 1.5


def test_camera_at_stand_height_still_filters_stationary_corner_officials():
    # A horizontal camera at (0, -15, 1.5) cannot see the stand plane in perspective.
    P = np.array([[800, 640, 0, 9600], [0, 360, -800, 6600], [0, 1, 0, 15]], float)
    cam = Camera(P[:, [0, 1, 3]], P, 0, False)
    player, official = np.array([-3.0, 0]), np.array([-10.0, 4.0])
    frames = [[player, official] for _ in range(72)]
    assert tracks.remove_stationary_officials(frames, [cam] * 72, 24) == 72
    assert all(len(row) == 1 and row[0] is player for row in frames)


def lineup(side, x):
    return np.array([[side * x, y, 0.9, 0.2, 0.4, 0.6] for y in range(-3, 3)])


@pytest.mark.parametrize("fps", [6, 12, 15, 24])
def test_full_camps_restart_after_long_absence(fps):
    before = np.vstack([lineup(-1, 1), lineup(1, 1)])
    after = np.vstack([lineup(-1, 8), lineup(1, 8)])
    frames = [before] * fps + [np.empty((0, 6))] * (2 * fps) + [after] * fps
    result = tracks.track(frames, fps)
    assert sum(bool(p["path"][-1]) for p in result) == 12
    for player in result:
        assert player["segments"] == [[0, fps], [3 * fps, 4 * fps]]
        assert player["path"][fps : 3 * fps] == [None] * (2 * fps)
        assert all(abs(q[0]) == 1 and q[2] == 1 for q in player["path"][:fps])
        assert all(abs(q[0]) == 8 and q[2] == 1 for q in player["path"][3 * fps :])


def test_expiring_one_slot_preserves_active_teammates():
    full = lineup(-1, 1)
    partial = full[1:]
    returning = full.copy()
    returning[0, 0] = -8
    result = tracks.track([full] * 12 + [partial] * 15 + [returning[::-1]] * 12, 12)
    stable = [p for p in result if p["path"][16]]
    assert len(stable) == 5
    for p in stable:
        assert p["path"][0] == p["path"][-1]
        assert p["segments"] == [[0, 39]]
    recovered = [p for p in result if p["path"][-1] and not p["path"][16]]
    assert len(recovered) == 1
    assert recovered[0]["segments"] == [[0, 12], [27, 39]]
    assert recovered[0]["path"][-1][0] == -8
    assert all(p["segments"] == [] for p in result[6:])


def test_short_gap_and_noise_keep_segment_boundaries():
    frame = lineup(1, 2)[:1]
    missing = np.empty((0, 6))
    frames = [frame] * 5 + [missing] * 4 + [frame] * 5 + [missing] * 5 + [frame]
    player = tracks.track(frames, 12)[6]
    assert player["segments"] == [[0, 14]]
    assert all(p[2] == 0 for p in player["path"][5:9])
    assert player["path"][14:] == [None] * 6
    assert tracks.segments(player["path"][8:]) == [[0, 6]]


def test_recovery_is_independent_of_previous_velocity():
    # Opposite residual velocities would swap the two close observations.
    moving = [lineup(1, 1)[:2] for _ in range(10)]
    for k, frame in enumerate(moving):
        frame[:, 0] = [1 + 0.35 * k, 8 - 0.35 * k]
    close = lineup(1, 7)[:2]
    close[1, :2] = [7.5, -3]
    new = [close] * 8
    result = tracks.track(moving + [np.empty((0, 6))] * 12 + new, 12)
    fresh = tracks.track(new, 12)
    for old, new_track in zip(result, fresh, strict=True):
        assert old["path"][-8:] == new_track["path"]


@pytest.mark.parametrize("offset", [-0.02, 0.02])
def test_contested_detection_uses_recent_motion_and_keeps_review(offset):
    def frame(a, b):
        points = [(4, a), (4, b), (7, 3), (7, -3), (1, -3), (1, 3)]
        return np.array([[x, y, 0.9, 0.4, 0.4, 0.4] for x, y in points])

    # One displaced foot makes both players bid for the lower observation.
    # A small calibration difference changes which prediction is closest.
    steady = frame(-0.6, 0.6)
    frames = [steady] * 8 + [frame(-0.6, -0.15), frame(-0.41 + offset, 0.8)]
    players = tracks.track(frames + [steady] * 12, 24)
    lower, upper = players[6:8]
    assert lower["path"][9][2] == 1
    assert upper["path"][9][2] == 0
    assert lower["path"][-1][1] == -0.6
    assert upper["path"][-1][1] == 0.6
    # The smoothed paths never meet. Reopening the file must still expose
    # the original ambiguity at the frame where a detection went missing.
    reopened = json.loads(json.dumps(players))
    assert crossing_checks(reopened, 24) == [{"frame": 9, "ids": ["B1", "B2"]}]


@pytest.mark.parametrize("fps", [6, 12, 24])
@pytest.mark.parametrize("turn", [True, False])
def test_crossing_and_simultaneous_turns_preserve_lanes(fps, turn):
    frames = []
    for k in range(-fps, fps + 1):
        t = k / fps
        distance = np.hypot(1.5 * t, 0.5) - 0.3 if turn else 1.5 * t
        points = [
            [-3 + sign * 0.1, sign * distance, 0.9, 0.4, 0.4, 0.4]
            for sign in (-1, 1)
            if sign == 1 or abs(t) > 0.07
        ]
        frames.append(np.array(points if k <= 0 else points[::-1]))

    players = tracks.track(frames, fps)
    for player in players[:2]:
        start, end = player["path"][0], player["path"][-1]
        assert start[0] == end[0]
        assert (start[1] * end[1] > 0) == turn


def test_segments_handle_empty_missing_and_cropped_paths():
    assert tracks.segments([]) == []
    assert tracks.segments([None, None]) == []
    obs = [1.0, 2.0, 1]
    assert tracks.segments([None, obs, obs, None, obs]) == [[1, 3], [4, 5]]
