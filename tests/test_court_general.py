"""Automatic court fitting on novel views, with no imported video or landmark cache."""

import cv2
import numpy as np
import pytest

from volley.court import locate
from volley.geometry import calibrate, landmarks, project


def _scene(eye, floor, *, net=True, interior=True, margin=0):
    eye = np.asarray(eye, dtype=float)
    view = [0, 0, 1.5] - eye
    view /= np.linalg.norm(view)
    right = np.cross(view, [0, 0, 1])
    right /= np.linalg.norm(right)
    rot = np.array([right, np.cross(view, right), view])
    intrinsic = np.array([[1040, 0, 640], [0, 1040, 360], [0, 0, 1]])
    camera = intrinsic @ np.c_[rot, -rot @ eye]
    points = project(camera[:, [0, 1, 3]], landmarks())
    xy = np.rint(points).astype(np.int32)
    background = (100, 207, 216) if floor == "red" else (158, 187, 209)
    image = np.full((720, 1280, 3), background, dtype=np.uint8)
    image[:330] = (50, 68, 46)
    if floor == "red":
        cv2.fillConvexPoly(image, xy[:4], (96, 104, 144))
    if floor == "blue":
        paint = project(camera[:, [0, 1, 3]], landmarks()[:4] * (1 + margin))
        cv2.fillConvexPoly(image, np.rint(paint).astype(np.int32), (215, 138, 52))
    color = (35, 56, 70) if floor == "wood" else (255, 255, 255)
    if floor == "red_stripes":
        # Nearly the same luminance as the parquet.
        color = (110, 169, 250)
    cv2.polylines(
        image, [xy[:4]], True, color, 7 if floor == "red_stripes" else 2, cv2.LINE_AA
    )
    if interior:
        for i in (4, 6, 8):
            cv2.line(image, xy[i], xy[i + 1], color, 2, cv2.LINE_AA)
    if net:
        top = project(camera, [[0, -4.5, 2.43], [0, 4.5, 2.43]])
        a, b = np.rint(top).astype(np.int32)
        cv2.line(image, a, b, (255, 255, 255), 2, cv2.LINE_AA)
    return image, points[:4]


@pytest.mark.parametrize(
    "eye, floor",
    [
        ((16, -3, 3), "red"),
        ((-5, 23, 11), "blue"),
        ((18, -6, 4), "wood"),
        ((18, 6, 4), "wood"),
        ((16, -12, 4), "wood"),
        ((20, 0, 2.5), "wood"),
        ((20, 0, 2.5), "red_stripes"),
        ((18, -6, 4), "red_stripes"),
    ],
)
def test_new_perspectives(eye, floor):
    image, truth = _scene(eye, floor)
    corners, quality = locate(image)
    assert 0.4 < quality <= 1
    assert len(corners) == 4
    cam = calibrate(corners, 1280, 720)
    assert 1 < cam.center[2] < 40
    # The sides may swap, but the 9 m and 18 m axes must never swap.
    orders = [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]]
    aligned = min(truth[orders], key=lambda pts: np.linalg.norm(corners - pts))
    assert np.sqrt(np.mean(np.sum((corners - aligned) ** 2, axis=1))) < 10
    # A few pixels on the far baseline can shift a player by over a metre.
    error_m = np.linalg.norm(cam.floor(aligned) - landmarks()[:4], axis=1)
    assert error_m.mean() < 0.4


def test_attack_line_cannot_replace_a_cropped_baseline():
    frame, _ = _scene((18, 0, 4), "wood")
    frame = cv2.copyMakeBorder(frame[:-80], 80, 0, 0, 0, cv2.BORDER_REPLICATE)
    assert locate(frame) == ([], 0.0)


@pytest.mark.parametrize("eye, floor", [((16, -3, 3), "red"), ((18, 6, 4), "wood")])
def test_dark_blurred_markings_preserve_court_orientation(eye, floor):
    frame, truth = _scene(eye, floor)
    frame = cv2.GaussianBlur(cv2.convertScaleAbs(frame, alpha=0.34), (0, 0), 1.0)
    corners, quality = locate(frame)
    assert quality > 0.5
    orders = [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]]
    error = min(np.linalg.norm(corners - pts, axis=1).mean() for pts in truth[orders])
    assert error < 10


def test_visible_middle_of_a_clipped_baseline_can_still_anchor_the_court():
    frame, truth = _scene((18, -6, 4), "wood")
    zoom = cv2.getRotationMatrix2D((640, 360), 0, 1.255)
    image = cv2.warpAffine(frame, zoom, (1280, 720))
    expected = truth @ zoom[:, :2].T + zoom[:, 2]
    assert expected[1, 1] > 720 and expected[2, 0] > 1280
    corners, quality = locate(image)
    assert quality > 0.5
    assert np.linalg.norm(corners - expected[::-1], axis=1).max() < 8


def test_colour_boundary_needs_painted_court_lines():
    frame, _ = _scene((20, 0, 3), "blue", margin=0.3)
    assert locate(frame) == ([], 0.0)


@pytest.mark.parametrize("floor", ["blue", "red", "wood", "red_stripes"])
def test_plain_rectangle_or_another_sport_is_insufficient(floor):
    frame, _ = _scene((18, -6, 4), floor, net=False, interior=floor == "wood")
    assert locate(frame) == ([], 0.0)


@pytest.mark.parametrize("eye, banner", [((20, 0, 4), False), ((18, -6, 4), True)])
def test_wall_or_banner_spanning_the_gym_is_not_a_net(eye, banner):
    frame, _ = _scene(eye, "red_stripes", net=False, interior=False)
    if banner:
        cv2.line(frame, (0, 305), (1279, 305), (255, 255, 255), 3)
    assert locate(frame) == ([], 0.0)


def test_no_calibration_on_blank_frames_or_closeups():
    assert locate(np.zeros((360, 640, 3), np.uint8)) == ([], 0.0)
    frame, _ = _scene((18, -6, 4), "wood")
    closeup = cv2.resize(frame[250:530, 380:860], (1280, 720))
    assert locate(closeup) == ([], 0.0)
