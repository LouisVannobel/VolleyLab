import json
from copy import deepcopy

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import server
from benchmarks.sync import camera, synthetic_rally
from volley.ball import multi_ball
from volley.depth import annotate, assess, sensitivity
from volley.extra_view import independent_peak, refit, strengthen
from volley.geometry import project, triangulate
from volley.timing import timing_warnings


def test_net_review_needs_two_adjacent_triangulations_between_the_sidelines():
    a = [-1, 0, 3, "multi"]
    b = [1, 0, 1, "guided"]

    def reviews(ball):
        views = []
        for eye in [[-3, -19, 7], [3, -19, 7]]:
            matrix = camera(eye).P
            pixels = [project(matrix, p[:3])[0].tolist() if p else None for p in ball]
            views.append(dict(matrices=[matrix.tolist()] * len(ball), ball=pixels))
        data = annotate(dict(views=views, ball=ball, fps=24, net=2.43))
        return data["netReviews"]

    assert reviews([a, b]) == [
        dict(frame=0.5, height=2.0, views=[1, 2], sameSide=False)
    ]
    for ball in (
        [a, None, b],
        [a, [1, 0, 2, "multi"]],
        [a, [1, 0, 1, "model"]],
        [a, [1, 10, 1, "multi"]],
    ):
        assert not reviews(ball)

    approach = [a, a, [-0.1, 0, 2, "multi"], [0.1, 0, 2, "multi"]]
    rebound = [[0.1, 0, 1.8, "multi"], [-0.1, 0, 1.6, "multi"], a, a]
    (review,) = reviews(approach + rebound)
    assert review["sameSide"] and review["frame"] == 4.5
    assert review["height"] == pytest.approx(1.7)
    assert len(reviews(approach + [None] + rebound)) == 2


def test_timing_warning_survives_legacy_geometry_without_changing_the_ball():
    cams = [camera([-3, -19, 7]), camera([3, -19, 7])]
    truth = synthetic_rally()
    n = len(truth) - 1
    pixels = [project(c.P, truth).tolist() for c in cams]
    views = [
        dict(matrices=[c.P.tolist()] * n, ball=uv[:n])
        for c, uv in zip(cams, pixels, strict=True)
    ]
    assert not timing_warnings(views)
    views[1]["ball"] = pixels[1][1:]
    ball = multi_ball([[c] * n for c in cams], [v["ball"] for v in views])
    original = deepcopy(ball)
    old = [assess(views, k, p) for k, p in enumerate(ball)]
    assert not any(g["fragile"] for g in old)
    data = annotate(dict(views=views, ball=ball, ballGeometry=old))
    (warning,) = data["syncWarnings"]
    assert warning["views"] == [1, 2] and warning["offsetFrames"] == -1
    assert warning["shiftedMedianPx"] == 0
    assert all(g["fragile"] and g["syncRisk"] for g in data["ballGeometry"])
    assert data["ball"] == original


def test_timing_compares_the_same_direct_observations_across_gaps():
    truth = synthetic_rally()
    views = []
    for eye, positions in [([-3, -19, 7], truth[1:]), ([3, -19, 7], truth[:-1])]:
        cam = camera(eye)
        path = project(cam.P, positions).tolist()
        views.append(dict(matrices=[cam.P.tolist()] * len(path), ball=path))
    for k in range(0, len(truth) - 1, 5):
        views[1]["ball"][k] = None
    (warning,) = timing_warnings(views)
    assert warning["offsetFrames"] == 1
    for p in views[0]["ball"][12:]:
        p.append("guided")
    assert not timing_warnings(views)


def fixture(x=0.0):
    cameras = [camera(eye) for eye in [[20, 0, 6], [20, 3.2, 6], [-5, 18, 8]]]
    target = [x, 0.0, 2.0]
    pixels = [project(c.P, target)[0] for c in cameras]
    pixels[0][0] += 3
    pair = list(zip(cameras[:2], pixels[:2], strict=True))
    point = triangulate(pair)
    return cameras, pixels, pair, point


def test_sensitivity_matches_individual_perturbations():
    cameras, pixels, pair, point = fixture()
    angle, shift = sensitivity([(cam.P, p) for cam, p in pair])
    assert 6 < angle < 12
    shifts = []
    for j in range(2):
        for axis in (0, 1):
            for step in (2, -2):
                variant = deepcopy(pair)
                variant[j][1][axis] += step
                shifts.append(np.linalg.norm(triangulate(variant) - point))
    assert shift == pytest.approx(max(shifts))
    new_angle, new_shift = sensitivity(
        [(cam.P, p) for cam, p in zip(cameras, pixels, strict=True)]
    )
    assert new_angle > 60 and new_shift < shift / 2


def test_no_geometry_for_missing_or_monocular_and_outlier_ignored():
    cameras, pixels, _, point = fixture()
    views = [
        dict(ball=[uv.tolist()], matrices=[c.P.tolist()])
        for c, uv in zip(cameras, pixels, strict=True)
    ]
    views[2]["ball"][0] = [0.0, 0.0]
    p = [*point, "multi"]
    record = assess(views, 0, p)
    assert record["views"] == [1, 2] and record["fragile"]
    assert not assess(views, 0, None)
    assert not assess(views, 0, [*point, "model"])
    views[0]["matrices"][0] = None
    assert not assess(views, 0, p)


def test_refit_requires_unanimity_and_improved_geometry():
    cams, pixels, pair, pt = fixture()
    shift = sensitivity([(c.P, p) for c, p in pair])[1]
    extra = [(cams[2], pixels[2])]
    accepted = refit(pair, extra, pt, shift)
    assert np.linalg.norm(np.subtract(accepted[:3], [0, 0, 2])) < 0.1
    assert not refit(pair, [], pt, shift)
    assert not refit(pair, [pair[0]], pt, shift)
    assert not refit(pair, extra + [(cams[0], [25, 25])], pt, shift)
    assert not refit(pair, extra, [0, 0, 4], shift)
    assert not refit(pair, extra, pt, 0.00001)


def test_extra_camera_requires_unique_transient():
    empty = np.zeros((100, 160, 3), np.uint8)
    frame = empty.copy()
    cv2.circle(frame, (75, 55), 3, (0, 250, 250), -1)
    assert independent_peak(frame, [empty, empty]) == [150.5, 110.5]
    assert not independent_peak(frame, [frame, frame])
    assert not independent_peak(frame, [empty])
    cv2.circle(frame, (117, 79), 3, (0, 240, 240), -1)
    assert not independent_peak(frame, [empty, empty])
    frame[:] = [0, 255, 255]
    assert not independent_peak(frame, [empty, empty])


def test_assist_preserves_pair_and_skips_cuts_and_guided_points(tmp_path, monkeypatch):
    cams, pixels, _, pt = fixture(x=-0.2)
    views = [
        dict(
            key=str(j),
            weak=False,
            matrices=[c.P.tolist()] * 7,
            ball=[uv.tolist() if j < 2 else None for _ in range(7)],
        )
        for j, (c, uv) in enumerate(zip(cams, pixels, strict=True))
    ]
    points = [None, None, [*pt, "multi"], [*pt, "guided"], [*pt, "multi"], None, None]
    initial = deepcopy(points)
    data = annotate(dict(views=views, ball=points, fps=24, net=2.43))
    assert not data["netReviews"]
    cameras = [[c] * 7 for c in cams]
    cameras[2][6] = None

    def frames(*args, **kwargs):
        assert kwargs["wanted"] == {2}
        yield from [(None, None, None)] * 7

    monkeypatch.setattr("volley.extra_view._aligned", frames)
    monkeypatch.setattr(
        "volley.extra_view.independent_peak", lambda *args: pixels[2].tolist()
    )
    data["syncWarnings"] = [{"views": [1, 3]}]
    strengthen(data, cameras, tmp_path)
    assert points == initial
    del data["syncWarnings"]
    strengthen(data, cameras, tmp_path)
    assert data["ballRefinements"][0]["previous"] == initial[2]
    assert data["ballRefinements"][0]["viewsAdded"] == [3]
    assert views[2]["ball"][2][2] == "extra"
    assert points[2] != initial[2] and points[3:] == initial[3:]
    assert not data["ballGeometry"][2]["fragile"]
    assert data["ballGeometry"][3]["fragile"] and data["ballGeometry"][4]["fragile"]
    (review,) = data["netReviews"]
    assert 2 < review["frame"] < 3 and review["views"] == [1, 2]


@pytest.mark.recordings
def test_diagnostics_for_legacy_samples_are_read_only():
    file = server.WORK / "volliqpoint.rally.json"
    original = file.read_bytes()
    archived = json.loads(original)
    with TestClient(server.app) as client:
        multi = client.get("/api/rally/volliqpoint")
        single = client.get("/api/rally/fakel67")
    assert single.status_code == 200
    assert "ballGeometry" not in single.json()
    assert multi.status_code == 200
    body = multi.json()
    assert body["ball"] == archived["ball"]
    assert {v["mediaFps"] for v in body["views"]} == {30}
    assert len(body["ballGeometry"]) == body["n"]
    assert sum(bool(g and g["fragile"]) for g in body["ballGeometry"]) == 5
    (review,) = body["netReviews"]
    assert review["sameSide"] and 127 < review["frame"] < 128
    assert review["height"] == pytest.approx(1.69, abs=0.01)
    assert file.read_bytes() == original
