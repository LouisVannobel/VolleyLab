import numpy as np
import pytest

from volley import adaptive
from volley.ball_support import _arc_observations, later_arc, supplement
from volley.flight import _ray_start, fit_view
from volley.geometry import project


def point(k):
    return [100 + 16 * k, 75 + 0.5 * (k - 5) ** 2, 0.79]


def scene():
    motion = [point(k) for k in range(10)] + [None] * 14
    colour = [point(k) for k in range(6)] + [None] * 18
    evidence = dict(
        transforms=[np.eye(3)] * 24,
        colours=[[p] if p else [] for p in colour],
        features=[[] for _ in motion],
        weak=[[] for _ in motion],
    )
    return colour, motion, evidence


def test_fusion_requires_actual_peaks_and_keeps_agreement():
    path, motion, ev = scene()
    path[2] = [path[2][0] + 2, path[2][1], 0.76]
    path[6] = [900, 600, 0.78]
    ev["weak"][10] = [point(10)]
    joined, changed = supplement(path, motion, **ev)
    assert changed == [6, 7, 8, 9]
    assert joined[2] == path[2] and joined[6] == motion[6]
    assert joined[10] is None
    ev["weak"][11] = [point(11)]
    joined, changed = supplement(path, motion, **ev)
    assert changed == list(range(6, 12))
    assert joined[10:12] == [point(10), point(11)]
    assert not any(joined[12:]) and not any(path[7:])


@pytest.mark.parametrize("reason", ["cut", "camera", "colours", "jump"])
def test_fusion_refuses_insufficient_or_incompatible_measurements(reason):
    path, motion, ev = scene()
    if reason == "cut":
        ev["transforms"][5] = None
    elif reason == "camera":
        ev["transforms"] = [
            np.array([[1.0, 0.0, 16 * k], [0, 1, 0], [0, 0, 1]]) for k in range(24)
        ]
    elif reason == "colours":
        ev["colours"][0:2] = [[], []]
    else:
        for i in [10, 11, 12, 14, 15]:
            path[i] = [980 + i, 610, 0.9]
    assert supplement(path, motion, **ev) == (path, [])


def test_toss_removes_interior_match_only_on_confirmed_return():
    path, motion, ev = scene()
    path[:10] = (
        [[200, 65, 0.9], [200, 40, 0.9], [200, 15, 0.9]]
        + [None] * 2
        + [[180, 486, 0.69]] * 3
        + [None] * 2
    )
    motion = (
        [None] * 10 + [[270 + 4 * i, 8 + 16 * i, 0.75] for i in range(10)] + [None] * 4
    )
    ev["colours"] = [[p] if p else [] for p in motion]
    joined, changed = supplement(path, motion, **ev)
    assert changed == list(range(10, 20))
    assert not any(joined[3:10]) and joined[0:3] == path[0:3]
    ev["transforms"][4] = None
    joined, _ = supplement(path, motion, **ev)
    assert joined[7] == path[7]


def test_arc_recheck_requires_two_compact_peaks_before_extending():
    _, _, ev = scene()
    track = [(k, np.array(point(k)[:2])) for k in range(5, 16)]
    fit = np.array([point(15)[:2], [16.0, 10.0], [0.0, 1.0]])
    choices, weak = ev["features"], ev["weak"]
    choices[2] = [point(2)]
    weak[4] = [point(4)]
    weak[6] = [[950, 710, 0.8]]
    weak[11] = [point(11)]
    args = (track, 0, fit, ev["transforms"], choices, weak)
    assert _arc_observations(*args) == {11: point(11)}
    choices[3] = [point(3)]
    assert _arc_observations(*args) == {k: point(k) for k in (2, 3, 4, 11)}


def test_slow_arc_requires_a_recent_position_and_a_visible_apex():
    p, m, ev = scene()
    m[9] = [190, 180, 0.7]
    options = ev["features"]
    for k in range(11):
        options[k + 12] = [[200 + 5 * k, 140 + 0.6 * (k - 5) ** 2, 0.9]]
    t = ev["transforms"]
    assert set(later_arc(options, t, m)) == set(range(12, 23))
    assert not later_arc(options, t, [None] * len(p))
    t[11] = None
    assert not later_arc(options, t, m)
    t[11] = np.eye(3)
    for k in range(11):
        options[k + 12][0][1] = 140 + 2 * k
    assert not later_arc(options, t, m)


def test_single_only_and_no_standard_overwrite(monkeypatch):
    path, motion, ev = scene()

    def colour(*args, evidence=None):
        if evidence is not None:
            evidence["colours"] = ev["colours"]
        return 40, path, path

    def moving(*args, evidence=None, **kwargs):
        if evidence is not None:
            evidence.update(ev)
        return motion

    monkeypatch.setattr(adaptive, "adaptive_path", colour)
    monkeypatch.setattr(adaptive, "motion_path", moving)
    view = dict(ball=[None] * 24, matrices=[np.eye(3).tolist()] * 24)
    result = adaptive.select_detector(None, view, 24, single=True)
    assert result["ballFusion"] and result["ballSearch"] == [6, 7, 8, 9]
    assert result["ball"] == motion and not any(view["ball"])
    assert "ballFusion" not in adaptive.select_detector(None, view, 24)
    assert (
        adaptive.select_detector(None, view, 12, single=True)["ballDetector"]
        == "standard"
    )

    def fail(*args, **kwargs):
        raise ValueError

    monkeypatch.setattr(adaptive, "motion_path", fail)
    fallback = adaptive.select_detector(None, view, 24, single=True)
    assert fallback["ballFallbackUnavailable"]


def test_high_toss_and_gap_in_single_camera_fit():
    # Camera at (0,-15,3) looking horizontally towards the net.
    P = np.array([[800, 640, 0, 9600], [0, 360, -800, 7800], [0, 1, 0, 15]], float)
    for pixel in ([650, 160], [640, 360]):
        initial = _ray_start(P, pixel, 1.85)
        assert (P @ np.r_[initial, 1])[2] > 0
        assert np.allclose(project(P, initial)[0], pixel)
    xyz = np.array(
        [[-5 + 10 * i / 24, 0, 1.85 + 4.905 * i * (24 - i) / 24**2] for i in range(25)]
    )
    points = [[*p, 0.8] for p in project(P, xyz)]
    points[11] = None
    points[14] = [780, 480, 0.8]
    v = dict(ball=points, matrices=[P.tolist()] * 25, ballFusion=True)
    result, _, _ = fit_view(v, 24, [[(0, 1.85, None), (24, 1.85, None)]])
    assert sum(map(bool, result)) == 23
    assert not result[11] and not result[14]
    assert all(not p or p[3] == "model" for p in result)
