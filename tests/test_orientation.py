from unittest.mock import Mock

import numpy as np
import pytest

from benchmarks.sync import camera, synthetic_rally
from volley import engine
from volley.geometry import Camera, project
from volley.orientation import align_views

PLAYERS = np.array([[-7, 3], [-3, 0], [-1, 2], [1, 2], [2, -3], [6, 0]])
FPS = 12


def test_engine_aligns_opposed_views_before_checking_ball_timing(monkeypatch):
    fps = 24
    n = 2 * fps
    truth = synthetic_rally()[: n + 1]
    a, b = camera([-14, 12, 6]), camera([14, 12, 6])
    reversed_b = Camera(b.H * [-1, -1, 1], b.P * [-1, -1, 1, 1], 0, False)
    cams = [[a] * n, [reversed_b] * n, [None] * n]
    points = np.column_stack((PLAYERS, np.full((6, 4), 0.9)))
    raw = [[points] * n, [points * [-1, -1, 1, 1, 1, 1]] * n, [[]] * n]
    paths = [
        project(a.P, truth[:-1]).tolist(),
        project(b.P, truth[1:]).tolist(),
        [None] * n,
    ]
    cams[1][10], raw[1][10], paths[1][10] = None, [], None
    views = [
        dict(matrices=[c.P.tolist() if c else None for c in group], ball=path)
        for group, path in zip(cams, paths, strict=True)
    ]
    monkeypatch.setattr(
        engine, "analyze_view", Mock(side_effect=zip(raw, cams, views, strict=True))
    )

    result = engine.analyze(
        [{}, {}, {}], "Alignment", n / fps, fps, detector=Mock(provider="synthetic")
    )
    assert result["orientation"] == {"rotated": [2], "uncertain": [3]}
    (warning,) = result["syncWarnings"]
    assert warning["views"] == [1, 2] and warning["offsetFrames"] == -1
    assert result["ballGeometry"][0]["syncRisk"]
    assert result["ball"][10] is None
    assert views[1]["flip"] and views[1]["matrices"][10] is None
    np.testing.assert_allclose(raw[1][0], points)
    np.testing.assert_allclose(
        cams[1][-1].floor(project(b.H, PLAYERS)), PLAYERS, atol=1e-8
    )
    np.testing.assert_allclose(views[1]["matrices"][0], b.P, atol=1e-6)


@pytest.mark.parametrize("source", [{"flip": True}, {"autoOrient": False}])
def test_manual_orientation_is_preserved(source):
    frames = [[PLAYERS] * 24, [-PLAYERS] * 24]
    assert align_views(frames, [], [{}, {}], [{}, source], FPS) is None
    np.testing.assert_array_equal(frames[1][0], -PLAYERS)


def test_symmetric_positions_deliver_no_orientation_evidence():
    symmetric = np.vstack([PLAYERS[:3], -PLAYERS[:3]])
    frames = [[symmetric] * 24, [symmetric[::-1]] * 24]
    result = align_views(frames, [], [{}, {}], [{}, {}], FPS)
    assert result == {"rotated": [], "uncertain": [2]}


def test_occluding_opposite_back_rows_does_not_invert_the_court():
    left = np.array([[-7, -2], [-5, 0], [-6, 2.8], [-1, 2], [-1, 0.4], [-1.2, -2.8]])
    right = -left + [0.1, 0.05]
    frames = [[np.vstack([left, right[3:]])] * 24, [np.vstack([left[3:], right])] * 24]
    result = align_views(frames, [], [{}, {}], [{}, {}], FPS)
    assert result == {"rotated": [], "uncertain": [2]}


def test_inconsistent_pairs_do_not_rotate_cameras():
    # Each pair overlaps in a different interval. The third camera conflicts
    # with the agreement between the other two, so no orientation is safe.
    seen, missed = [PLAYERS] * 24, [[]] * 24
    raw = [seen + missed + seen, seen + seen + missed, missed + seen + [-PLAYERS] * 24]
    result = align_views(raw, [], [{}, {}, {}], [{}, {}, {}], FPS)
    assert result == {"rotated": [], "uncertain": [2, 3]}
