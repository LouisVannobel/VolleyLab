import numpy as np
import pytest

from volley.ball import interpolate_impacts
from volley.flight import fit_view
from volley.geometry import Camera, calibrate, landmarks, project, triangulate


def camera(eye, f=1080):
    eye = np.array(eye, dtype=float)
    forward = -eye / np.linalg.norm(eye)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.array([right, down, forward])
    P = np.array([[f, 0, 640], [0, f, 360], [0, 0, 1]]) @ np.c_[R, -R @ eye]
    return Camera(P[:, [0, 1, 3]], P, 0, False)


@pytest.mark.parametrize("eye", [(-13, 15, 7), (14, -13, 4), (-18, 1, 4), (2, 25, 6)])
def test_partial_calibration(eye):
    c = camera(eye)
    uv = project(c.H, landmarks()).tolist()
    uv[0] = uv[2] = uv[3] = None
    estimated = calibrate(uv, 1280, 720)
    assert np.max(abs(estimated.center - eye)) < 0.01
    feet = np.array([[3, 2], [-7, -1], [0, 4]])
    assert np.max(abs(estimated.floor(project(c.H, feet)) - feet)) < 1e-4


def test_bad_points_are_rejected():
    with pytest.raises(ValueError):
        calibrate([[0, 0], [1, 1], [2, 2], [3, 3]], 1280, 720)


def test_distinct_landmarks_cannot_share_a_pixel():
    uv = project(camera((-24, 0, 4)).H, landmarks())
    uv[8] = uv[4]  # The attack line was clicked at the net.
    with pytest.raises(ValueError, match="même point"):
        calibrate(uv, 1280, 720)


def test_multiview_with_outlier():
    cams = [camera(p) for p in [(-14, 7, 5), (9, 18, 6), (15, 12, 10)]]
    rng = np.random.default_rng(59)
    for xyz in rng.uniform([-8, -4, 0.1], [8, 4, 7], size=(32, 3)):
        obs = [(cam, project(cam.P, xyz)[0]) for cam in cams]
        obs[-1][1][:] += 200
        assert np.linalg.norm(triangulate(obs) - xyz) < 1e-5
        assert triangulate(obs[:1]) is None
        assert triangulate([obs[0], obs[0]]) is None


def test_invalid_observations_do_not_discard_independent_views():
    xyz = [2.0, 1.5, 2.4]
    cams = [camera([15, -12, 6]), camera([-12, -8, 6])]
    valid = [(c, project(c.P, xyz)[0]) for c in cams]
    singular = Camera(np.eye(3), np.zeros((3, 4)), 0, True)
    invalid = [(cams[0], [np.nan, 150]), (singular, [350, 100])]
    np.testing.assert_allclose(triangulate(valid + invalid), xyz, atol=1e-8)
    assert triangulate(valid[:1] + invalid) is None


def test_ball_arc():
    ball = interpolate_impacts([[0, -5, 1, 1], [1, 3, 1, 1]], 13, 12)
    assert abs(ball[6][2] - 2.226) < 0.002
    assert ball[0][:3] == [-5, 1, 1]
    view = {"ball": [None] * 10, "matrices": [None] * 10}
    assert fit_view(view, 12)[0] == [None] * 10
