import cv2
import numpy as np
import pytest

from volley import adaptive
from volley.ball import select_path
from volley.ball_motion import motion_path
from volley.geometry import project

N = 24


def clip(colour, radius=5, background=(74, 81, 93), kind="ball", missing=()):
    """Artificial scene at the same half scale as the motion detector."""
    frames, centres = [], []
    for k in range(N):
        x = 26 + 9 * k
        y = 55 if kind == "linear" else round(37 + 0.3 * (k - 12) ** 2)
        frame = np.full((125, 260, 3), background, dtype=np.uint8)
        cv2.line(frame, (80, 0), (100, 125), (211, 210, 200), 3)
        if kind == "jersey":
            cv2.rectangle(frame, (x - 16, y - 25), (x + 16, y + 25), colour, -1)
        elif kind == "flash":
            if k % 5 == 0:
                frame.fill(210)
        elif k not in missing and colour is not None:
            cv2.circle(frame, (x, y), radius, colour, -1, cv2.LINE_AA)
        centres.append(np.array([2 * x + 0.5, 2 * y + 0.5]))
        frames.append(frame)
    return frames, centres


def aligned(frames):
    for k, frame in enumerate(frames):
        near = [frames[i] for i in (k - 2, k + 2) if 0 <= i < len(frames)]
        yield frame, near, np.eye(3)


@pytest.mark.parametrize(
    "colour, radius, background",
    [
        ((238, 238, 238), 2, (50, 50, 50)),  # small white ball
        ((20, 20, 25), 9, (197, 200, 201)),  # dark, close to the camera
        ((180, 90, 45), 5, (45, 90, 96)),  # nearly equal luminance
        ((144, 144, 144), 4, (115, 115, 115)),  # low contrast
    ],
)
def test_motion_detects_flights_without_yellow(colour, radius, background):
    frames, centres = clip(colour, radius, background, missing=[11])
    path = motion_path(aligned(frames), 24)
    assert len(path) == N
    assert path[11] is None
    assert sum(map(bool, path)) >= 15
    assert all(
        np.linalg.norm(point[:2] - centre) < 4
        for point, centre in zip(path, centres, strict=True)
        if point
    )


@pytest.mark.parametrize("kind", ["static", "flash", "linear", "jersey"])
def test_motion_abstains_without_a_compact_flight(kind):
    colour = None if kind == "static" else (230, 230, 230)
    frames, _ = clip(colour, kind=kind)
    assert not any(motion_path(aligned(frames), 24))


def test_rolling_ball_does_not_hide_a_dimmer_flight():
    frames, centres = clip((145, 145, 145))
    for k, frame in enumerate(frames):
        cv2.circle(frame, (235 - 11 * k, 106), 5, (255, 255, 255), -1, cv2.LINE_AA)
    path = motion_path(aligned(frames), 24)
    errors = [
        np.linalg.norm(p[:2] - xy) for p, xy in zip(path, centres, strict=True) if p
    ]
    assert len(errors) >= 15 and max(errors) < 4


def test_flight_away_from_camera_can_slow_down_in_the_image():
    frames = []
    for k in range(15):
        depth = 1 + 0.06 * k
        x = round(20 + 48 * k / depth)
        y = round(20 + 0.8 * k**2 / depth)
        frame = np.full((125, 440, 3), 70, np.uint8)
        cv2.circle(frame, (x, y), 5, (235, 235, 235), -1, cv2.LINE_AA)
        frames.append(frame)
    assert sum(map(bool, motion_path(aligned(frames), 24))) >= 9


def test_motion_abstains_on_unrelated_noisy_frames():
    rng = np.random.default_rng(42)
    frames = rng.integers(0, 256, (N, 125, 260, 3), dtype=np.uint8)
    assert not any(motion_path(aligned(frames), 24))


def test_camera_movement_alone_cannot_validate_a_flight():
    frames, centres = clip((237, 237, 237))
    samples = []
    for (current, near, transform), centre in zip(
        aligned(frames), centres, strict=True
    ):
        transform[:2, 2] = centre - centres[0]
        samples.append((current, near, transform))
    assert not any(motion_path(samples, 24))


def test_short_tracks_cannot_confirm_each_other_across_failed_alignment():
    choices = [[[20 * k, 70, 0.9]] for k in range(5)]
    choices[2] = []
    transforms = [np.eye(3)] * 5
    assert sum(map(bool, select_path(choices, transforms, 24))) == 4
    transforms[2] = None
    assert not any(select_path(choices, transforms, 24))


def test_motion_requires_a_full_flight_on_one_side_of_a_camera_cut():
    frames, _ = clip((237, 237, 237))
    samples = list(aligned(frames[:15]))
    samples[7] = (frames[7], [], None)
    assert not any(motion_path(samples, 24))


def test_motion_used_only_after_two_inconclusive_detectors(monkeypatch):
    frames, _ = clip((200, 200, 200))
    empty = [None] * N
    monkeypatch.setattr(adaptive, "adaptive_path", lambda *args: (0, empty, empty))
    monkeypatch.setattr(adaptive, "_aligned", lambda *a, **kw: aligned(frames))
    view = {"ball": empty, "matrices": [np.eye(3, 4).tolist()] * N}
    out = adaptive.select_detector(None, view, 24)
    assert out["ballDetector"] == "motion"
    assert sum(map(bool, out["ball"])) >= 15
    assert not any(view["ball"])
    assert adaptive.select_detector(None, view, 12)["ballDetector"] == "standard"

    stable = [[100 + 12 * i, 80, 0.9] for i in range(14)] + [None] * (N - 14)
    baseline = dict(view, ball=stable)
    assert adaptive.select_detector(None, baseline, 24)["ball"] == stable
    monkeypatch.setattr(adaptive, "adaptive_path", lambda *args: (55, stable, stable))
    assert adaptive.select_detector(None, view, 24)["ballDetector"] == "adaptive"


def test_monocular_flight_can_outweigh_a_longer_jersey_track(monkeypatch):
    camera = np.array([[800, 640, 0, 9600], [0, 360, -800, 7800], [0, 1, 0, 15]])
    view = dict(ball=[None] * 36, matrices=[camera.tolist()] * 36, weak=False)
    feet = [[-6 + 0.15 * k, 0, 1] for k in range(36)]
    players = [dict(path=feet)]
    jersey = [[320 + 8 * k, 465, 0.9] for k in range(36)]
    t = np.arange(25) / 24
    xyz = np.c_[-5 + 10 * t, np.zeros_like(t), 1.85 + 4.905 * t * (1 - t)]
    arc = [[*p, 0.8] for p in project(camera, xyz)] + [None] * 11

    def choose(path, **options):
        monkeypatch.setattr(
            adaptive, "adaptive_path", lambda *a, **kw: (55, path, path)
        )
        return adaptive.select_detector(None, view, 24, players=players, **options)

    monkeypatch.setattr(adaptive, "motion_path", lambda *a, **kw: arc)
    result = choose(jersey, single=True)
    assert result["ballDetector"] == "motion" and result["ball"] == arc
    assert not any(view["ball"])
    dense = dict(view, ball=jersey)
    assert (
        adaptive.select_detector(None, dense, 24, players=players, single=True)["ball"]
        == arc
    )

    # A vertical toss also has ambiguous depth but doesn't follow a shirt.
    t = np.arange(36) / 24
    z = 1.85 + 4.905 * t * (t[-1] - t)
    toss = [[*p, 0.9] for p in project(camera, np.c_[0 * t, 0 * t, z])]
    assert choose(toss, single=True)["ball"] == toss

    # With no verifiable depth on either track retain the original winner.
    monkeypatch.setattr(
        adaptive, "motion_path", lambda *a, **kw: jersey[:25] + [None] * 11
    )
    assert choose(jersey, single=True)["ball"] == jersey

    def unexpected(*args, **kwargs):
        pytest.fail("No extra video pass needed")

    monkeypatch.setattr(adaptive, "motion_path", unexpected)
    assert choose(jersey)["ball"] == jersey
    assert choose(jersey, single=True, candidate=(55, jersey))["ball"] == jersey
    assert choose(arc, single=True)["ball"] == arc
    view["weak"] = True
    assert choose(jersey, single=True)["ball"] == jersey
