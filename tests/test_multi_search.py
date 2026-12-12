import cv2
import numpy as np
import pytest

from benchmarks.sync import camera
from volley import engine
from volley.geometry import Camera, project
from volley.multi_search import fill, observation, reject_outliers, windows


def test_impossible_round_trip_across_a_gap_cannot_anchor_the_next_search():
    a = [4.8, 1, 1.8, "multi"]
    b = [5.2, 0.8, 2, "multi"]
    outlier = [-1.3, 4.5, 1.2, "multi"]
    path = [a, None, outlier, b]
    reject_outliers(path, 24)
    assert path == [a, None, None, b]
    assert list(windows(path, 24)) == [1, 2]
    for middle in ([4, 1.5, 1.8, "multi"], [5, 1, 1.7, "multi"]):
        path = [a, None, middle, b]
        reject_outliers(path, 24)
        assert path[2] == middle


def test_search_bounds_are_direct_short_and_physically_plausible():
    a = [-1, 0, 3, "multi"]
    b = [1, 0, 3, "multi"]
    guided = [0, 0, 3, "guided"]
    assert list(windows([None, a, None, b, None], 12)) == [2]
    assert not windows([a, None, b], 6)
    assert not windows([a, None, guided, None, b], 12)
    assert not windows([a, None, [7, 1, 2, "multi"]], 24)
    assert not windows([a, None, None, None, None, None, None, b], 24)


def test_colour_and_motion_reject_floods_and_static_objects():
    empty = np.zeros((360, 640, 3), np.uint8)
    flash = empty.copy()
    flash[:] = [0, 255, 255]
    patch = empty.copy()
    cv2.circle(patch, (320, 180), 3, (0, 255, 255), -1)
    assert observation(flash, [empty, empty], [640, 360]) is None
    assert observation(patch, [patch, patch], [640, 360]) is None
    assert observation(patch, [empty], [640, 360]) is None
    assert observation(patch, [empty, empty], [595, 360]) is None
    assert observation(patch, [empty, empty], [640, 360])[2] >= 10


def setup_views(folder, fps=24, color=(0, 240, 240), omit=False):
    # Images are 24 fps with 1/4 s of lead-in. Each camera pans differently.
    n = 7
    cameras = []
    views = []
    ball = [None] * n
    ball[2] = [-0.45, 0, 3, "multi"]
    ball[4] = [0.45, 0, 3, "multi"]
    # Contacts of equal height, one frame either side of the apex.
    # Compute the midpoint independently of the search code under test.
    expected = [0, 0, 3 + 9.81 / (2 * fps**2)]
    for j, c in enumerate([camera([12, 14, 8]), camera([-12, 15, 8])]):
        cams = []
        key = f"angle{j}"
        writer = cv2.VideoWriter(
            str(folder / (key + ".mp4")),
            cv2.VideoWriter_fourcc(*"mp4v"),
            24,
            (1280, 720),
        )
        assert writer.isOpened()
        for t in range(6 + n * 24 // fps):
            frame = np.full((720, 1280, 3), 28, np.uint8)
            if t >= 6 and (t - 6) % (24 // fps) == 0:
                k = len(cams)
                warp = np.array(
                    [[1, 0, (1 - 2 * j) * 10 * k], [0, 1, 3 * k], [0, 0, 1]]
                )
                cam = Camera(warp @ c.H, warp @ c.P, 0, False)
                cams.append(cam)
                if k == 3 and not (j == 1 and omit):
                    loc = np.rint(project(cam.P, expected)[0]).astype(int)
                    cv2.circle(frame, loc, 5, color, -1)
            writer.write(frame)
        writer.release()
        cameras.append(cams)
        points = [
            [*project(cam.P, p[:3])[0], 0.8] if p else None
            for cam, p in zip(cams, ball, strict=True)
        ]
        views.append(
            dict(
                key=key,
                start=0.25,
                weak=False,
                matrices=[cam.P.tolist() for cam in cams],
                ball=points,
            )
        )
    return ball, cameras, views, expected


@pytest.mark.parametrize("fps,color", [(24, (0, 240, 240)), (12, (210, 210, 210))])
def test_current_camera_pose_and_offset_are_used_in_the_import(
    tmp_path, monkeypatch, fps, color
):
    ball, cams, views, expected = setup_views(tmp_path, fps, color)
    direct = [*project(cams[0][3].P, expected)[0], 0.95]
    views[0]["ball"][3] = direct

    def fake_view(src, n, fps, det, callback, quality, *, single):
        i = int(src["key"][-1])
        callback(n)
        return [[] for _ in range(n)], cams[i], views[i]

    monkeypatch.setattr(engine, "analyze_view", fake_view)
    monkeypatch.setattr(engine, "WORK", tmp_path)
    progress = []
    out = engine.analyze(
        views,
        "essai",
        len(ball) / fps,
        fps,
        progress.append,
        detector=type("Detector", (), {"provider": "test"})(),
        adaptive_ball=True,
    )
    assert progress == sorted(progress)
    assert progress[-1] == 1.0
    recovered = out["ball"][3]
    assert recovered is not None, "The common observation at the apex was lost"
    assert recovered[3] == "guided"
    assert np.linalg.norm(np.subtract(recovered[:3], expected)) < 0.10
    assert out["ball"][2:5:2] == ball[2:5:2]
    assert out["views"][0]["ball"][3] == direct
    assert not out["views"][0].get("ballSearch")
    assert out["views"][1]["ballSearch"] == [3]
    assert sum(map(bool, out["ball"])) == 3


@pytest.mark.parametrize(
    "condition", ["weak", "missing", "parallel", "cut", "no-file", "conflict"]
)
def test_two_good_views_are_required_and_valid_data_survives(tmp_path, condition):
    ball, cams, views, _ = setup_views(tmp_path, omit=condition == "missing")
    if condition == "weak":
        views[1]["weak"] = True
        cams[1][3].weak = True
    elif condition == "parallel":
        cams[1] = cams[0]
        views[1] = views[0]
    elif condition == "cut":
        cams[1][2] = None
        views[1]["matrices"][2] = None
    elif condition == "no-file":
        views[1]["key"] = "nonexistent"
    elif condition == "conflict":
        views[1]["ball"][3] = [16, 28, 0.8]
    assert fill(ball, cams, views, 24, tmp_path) == ball
    assert all(not v.get("ballSearch") for v in views)
    assert views[0]["ball"][3] is None
    if condition == "no-file":
        assert views[1]["ballFallbackUnavailable"]
    if condition == "conflict":
        assert views[1]["ball"][3] == [16, 28, 0.8]
