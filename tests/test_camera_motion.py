import cv2
import numpy as np
import pytest

from volley.detect import FrameFeatures, features, warp
from volley.geometry import project


def correspondences(transform, count=80):
    """Include distractors across the frame and exact descriptor matches."""
    rng = np.random.default_rng(59)
    points = rng.uniform([0, 0], [1280, 720], (140, 2)).astype(np.float32)
    desc = rng.random((len(points), 128), dtype=np.float32)
    other = rng.random(desc.shape, dtype=np.float32)
    other[:count] = desc[:count]
    target = points.copy()
    target[:count] = project(transform, points[:count])
    size = (1280, 720)
    return FrameFeatures(points, desc, size), FrameFeatures(target, other, size)


@pytest.mark.parametrize(
    "transform",
    [
        [[1, 0, 345], [0, 1, -60], [0, 0, 1]],
        [[1.7, 0, -435], [0, 1.7, -210], [0, 0, 1]],
        [[1.03, -0.02, -130], [0.03, 1.02, 14], [-0.00006, 0.00002, 1]],
    ],
)
def test_motion_with_partial_overlap(transform):
    # SIFT features are extracted again after the crop, including lost borders.
    rng = np.random.default_rng(4)
    frame = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    frame = cv2.GaussianBlur(frame, (5, 5), 1.2)
    expected = np.array(transform, float)
    moved = cv2.warpPerspective(frame, expected, (1280, 720))
    result = warp(features(frame), features(moved))
    assert result is not None
    corners = [[320, 160], [850, 200], [390, 540], [890, 470]]
    errors = project(result, corners) - project(expected, corners)
    assert np.max(np.linalg.norm(errors, axis=1)) < 1.5


def test_large_pan_with_evidence_across_the_shared_region():
    # Only the rightmost fifth of the reference is still visible. The same
    # features are near the left border of the current image.
    transform = np.array([[1, 0, -1024], [0, 1, 0], [0, 0, 1]], float)
    ref, current = correspondences(transform)
    points = np.mgrid[1030:1270:10j, 190:530:8j].reshape(2, -1).T
    ref.points[:80] = points
    current.points[:80] = project(transform, points)
    result = warp(ref, current)
    assert result is not None
    np.testing.assert_allclose(project(result, points), current.points[:80], atol=0.1)
    # A moving banner can mimic a pan but lacks broad, independent support.
    ref.points[:80, 1] *= 0.25
    current.points[:80] = project(transform, ref.points[:80])
    assert warp(ref, current) is None


@pytest.mark.parametrize(
    "transform",
    [
        [[-1, 0, 1280], [0, 1, 0], [0, 0, 1]],  # mirror
        [[1, 0, 0], [0, 0.31, 205], [0, 0, 1]],  # collapse along one axis
        [[0.38, 0, 0], [0, 0.38, 0], [-0.00086, 0, 1]],  # pole inside frame
        [[1, 0, 0], [0.36, 1, 0], [0.001, 0, 1]],  # pole on inverse projection
    ],
)
def test_impossible_geometry_is_rejected(transform):
    assert warp(*correspondences(np.array(transform, float))) is None


@pytest.mark.parametrize("scale", [[0.16, 0.16], [1, 0.06], [0.06, 1]])
def test_shared_logo_or_narrow_strip_does_not_establish_a_view(scale):
    ref, current = correspondences(np.eye(3))
    ref.points[:80] *= scale
    current.points[:80] *= scale
    assert warp(ref, current) is None


def test_cut_with_only_an_overlay_and_otherwise_blank_frames():
    rng = np.random.default_rng(33)
    ref = np.zeros((360, 640, 3), dtype=np.uint8)
    ref[5:58, 12:168] = rng.integers(0, 256, (53, 156, 3), dtype=np.uint8)
    other = np.full_like(ref, 180)
    other[5:58, 12:168] = ref[5:58, 12:168]
    a, b = features(ref), features(other)
    assert len(a.points) > 14
    assert warp(a, b) is None


def test_different_orientations_of_four_features_are_only_four_votes():
    ref, current = correspondences(np.eye(3))
    repeated = np.repeat([[220, 100], [1060, 100], [220, 600], [1060, 600]], 20, axis=0)
    ref.points[:80] = repeated
    current.points[:80] = repeated
    assert warp(ref, current) is None


def test_different_plans_and_no_features():
    assert warp(*correspondences(np.eye(3), count=0)) is None
    empty = features(np.zeros((360, 640, 3), dtype=np.uint8))
    assert warp(empty, empty) is None
