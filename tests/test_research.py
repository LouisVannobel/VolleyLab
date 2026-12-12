import numpy as np
import pytest

from benchmarks.sync import camera, estimate, shift, synthetic_rally
from volley.adaptive import filter_tracks, select_detector, support
from volley.geometry import project
from volley.multiview import combine
from volley.tracks import fuse, track


@pytest.mark.parametrize("delay", [-3, 0, 5])
def test_sync_and_sign(delay):
    a, b = camera([-14, 17, 7]), camera([13, 16, 7])
    pts = synthetic_rally()
    u, v = project(a.P, pts), project(b.P, pts)
    delayed = shift(v, delay)
    delayed[20:40] = np.nan
    assert estimate(a, b, u, delayed) == delay
    if delay < 0:
        assert np.isnan(delayed[delay:]).all()
    if delay > 0:
        assert np.isnan(delayed[:delay]).all()


def test_ambiguous_sync():
    a, b = camera([-14, 17, 7]), camera([13, 16, 7])
    pts = np.repeat([[0, 1.3, 2]], 100, axis=0)
    u, v = project(a.P, pts), project(b.P, pts)
    assert estimate(a, b, u, v) is None
    assert estimate(a, a, u, u) is None
    assert estimate(a, b, u[:15], v[:15]) is None


def test_remove_only_weak_segments():
    weak = [100, 50, 0.36]
    strong = [120, 65, 0.93]
    path = [weak, None, weak, None, None, weak, strong, None, weak]
    assert filter_tracks(path) == [None] * 5 + [weak, strong, None, weak]
    assert filter_tracks([None] * 3) == [None] * 3


def player(x):
    return np.array([x, 0.1, 0.8, 0.2, 0.3, 0.4])


def test_consensus_requires_different_cameras_and_same_camp():
    assert not len(
        combine([[player(-0.2), player(-0.25)], [player(0.25)]], require_consensus=True)
    )
    result = combine(
        [[player(-0.2), player(0.2)], [player(-0.22), player(0.23)]],
        require_consensus=True,
    )
    assert len(result) == 2
    assert result[0, 0] < 0 < result[1, 0]


def test_no_opponent_fusion_at_net():
    frame = fuse([[player(-0.2)], [player(0.2)]])
    assert len(frame) == 2
    assert set(frame[:, 0]) == {-0.2, 0.2}


def test_centerline_cannot_assign_a_team():
    frame = fuse([[player(-3), player(0), player(3)]])
    paths = [p["path"] for p in track([frame] * 8, 12)]
    for positions in zip(*paths, strict=True):
        assert sorted(p[0] for p in positions if p) == [-3, 3]


def test_static_world_point_is_not_ball_motion():
    frames = [
        np.array(
            [[1.0, 0.0, 12.0 * i, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
        ).tolist()
        for i in range(24)
    ]
    track = [[120 + 12 * i, 210, 0.8] for i in range(24)]
    assert support(track, frames) == 0
    track[6] = None
    assert support(track, [frames[0]] * 24) == 19


def test_ball_fallback_is_conservative_and_does_not_change_raw_data():
    frame = np.eye(3, 4).tolist()
    empty = [None] * 30
    shot = [[100 + 20 * i, 360, 0.9] for i in range(30)]
    v = {"ball": empty, "matrices": [frame] * 30}
    assert select_detector(None, v, 24, candidate=(80, shot))["ball"] == shot
    assert v["ball"] == empty
    assert select_detector(None, v, 12, candidate=(80, shot))["ball"] == empty
    assert select_detector(None, v, 24, candidate=(8, shot))["ball"] == empty
    assert select_detector(None, v, 24, candidate=(70, [shot[0]] * 30))["ball"] == empty
    dense = dict(v, ball=shot)
    assert select_detector(None, dense, 24)["ballDetector"] == "standard"
    missing = select_detector(
        None, dict(v, matrices=[None] * 30), 24, candidate=(60, shot)
    )
    assert missing["ball"] == empty


def test_cross_view_reference_does_not_use_tested_camera():
    from benchmarks.ball import other_views

    cams = [camera(x) for x in [[-13, 15, 7], [13, 15, 7], [13, -15, 7], [-13, -15, 7]]]
    points = np.array([project(c.P, [2, 1, 2.4]) for c in cams])
    expected = points[0, 0].copy()
    points[0, 0] = np.nan
    assert np.allclose(
        other_views(0, 240, cams, points, [0] * 4, first_frame=240), expected
    )
    points[1, 0] = np.nan
    assert other_views(0, 0, cams, points, [0] * 4) is None
