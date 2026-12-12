"""Revisit short gaps between direct triangulations on synchronized imports."""

from itertools import pairwise
from math import dist

import cv2
import numpy as np

from .adaptive import _aligned
from .ball import arc
from .ball_motion import compact_motion
from .gaps import intersection
from .geometry import project


def _reachable(ball, i, j, fps):
    return dist(ball[i][:3], ball[j][:3]) <= 40 * (j - i) / fps + 0.25


def reject_outliers(ball, fps):
    """Drop isolated triangulations that would require two impossible flights."""
    direct = [k for k, p in enumerate(ball) if p and p[3] == "multi"]
    rejected = []
    for left, k, right in zip(direct, direct[1:], direct[2:], strict=False):
        if (right - left) / fps > 0.27 or not _reachable(ball, left, right, fps):
            continue
        if not _reachable(ball, left, k, fps) and not _reachable(ball, k, right, fps):
            rejected.append(k)
    for k in rejected:
        ball[k] = None


def windows(ball, fps):
    """Keep only short gaps. Never extend from a recovered observation."""
    direct = [k for k, p in enumerate(ball) if p and p[3] == "multi"]
    result = {}
    for left, right in pairwise(direct):
        elapsed = (right - left) / fps
        if right - left < 2 or elapsed > 0.27:
            continue
        if not _reachable(ball, left, right, fps):
            continue
        a = [left / fps, *ball[left][:3]]
        b = [right / fps, *ball[right][:3]]
        for k in range(left + 1, right):
            if ball[k] is None:
                result[k] = (left, right, arc(a, b, k / fps))
    return result


def _yellow(image):
    b, g, r = cv2.split(image)
    return cv2.subtract(cv2.min(g, r), b)


def observation(image, neighbours, uv):
    """Return a measured transient within 14 full-size pixels of the search centre."""
    if len(neighbours) != 2:
        return None
    uv = np.asarray(uv)
    u, v = np.rint((uv - 0.5) / 2).astype(int)
    x, y = max(0, u - 32), max(0, v - 32)
    roi = np.s_[y : v + 33, x : u + 33]
    patch = image[roi]
    before, after = [frame[roi] for frame in neighbours]
    yellow = cv2.subtract(_yellow(patch), cv2.max(_yellow(before), _yellow(after)))
    heat = cv2.boxFilter(yellow, -1, (5, 5))
    # A flash or a large patch of new colour gives many tied "peaks".
    # Such a plateau provides no evidence for a specific image position.
    if cv2.countNonZero((heat >= 3).astype(np.uint8)) > 0.25 * heat.size:
        return None
    iy, ix = np.nonzero(
        (heat == cv2.dilate(heat, np.ones((7, 7), np.uint8))) & (heat >= 3)
    )
    peaks = []
    for j, i in zip(iy, ix, strict=True):
        px, py = float(2 * (i + x) + 0.5), float(2 * (j + y) + 0.5)
        region = heat[max(0, j - 8) : j + 9, max(0, i - 8) : i + 9]
        if (
            np.linalg.norm(uv - [px, py]) <= 14
            and np.count_nonzero(region >= heat[j, i]) <= 24
        ):
            peaks.append([px, py, int(heat[j, i])])
    strongest = max(peaks, key=lambda p: p[2], default=None)
    if strongest and strongest[2] >= 10:
        return strongest
    # A compact white or grey ball can be present without a yellow panel.
    for px, py, score in compact_motion(patch, [before, after]):
        pos = [float(px + 2 * x), float(py + 2 * y)]
        if np.linalg.norm(uv - pos) <= 14:
            return [*pos, 10 if score >= 0.60 else 5]
    return strongest


def measurements(video, view, cameras, targets, fps):
    """Use existing detections first. Only inspect the video at missing instants."""
    if view["weak"]:
        return {}
    points = {}
    wanted = {}
    for k, (left, right, expected) in targets.items():
        if any(c is None or c.weak for c in cameras[left : right + 1]):
            continue
        matrix = cameras[k].P
        if matrix[2] @ np.r_[expected, 1] <= 0.1:
            continue
        uv = project(matrix, expected)[0]
        if not (8 <= uv[0] < 1272 and 8 <= uv[1] < 712):
            continue
        existing = view["ball"][k]
        if existing:
            if np.linalg.norm(uv - existing[:2]) <= 14:
                points[k] = [*existing[:2], 10]
            continue
        if (
            k >= 2
            and k + 2 < len(cameras)
            and all(c is not None for c in cameras[k - 2 : k + 3])
        ):
            wanted[k] = uv
    if not wanted:
        return points
    for k, (img, near, _) in enumerate(
        _aligned(video, view, fps, motion=True, wanted=wanted)
    ):
        if k in wanted:
            candidate = observation(img, near, wanted[k])
            if candidate:
                points[k] = candidate
    return points


def fill(ball, cameras, views, fps, folder, progress=lambda p: None):
    """Add accepted observations only. A failed second pass leaves the first intact."""
    targets = windows(ball, fps)
    if not targets or sum(not v["weak"] for v in views) < 2:
        return ball
    samples = []
    for i, (view, cams) in enumerate(zip(views, cameras, strict=True)):
        try:
            pts = measurements(
                folder / (view["key"] + ".mp4"), view, cams, targets, fps
            )
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            view["ballFallbackUnavailable"] = True
            pts = {}
        samples.append(pts)
        progress((i + 1) / len(views))
    result = ball.copy()
    added = [[] for _ in views]
    for k, (_, _, expected) in targets.items():
        observations = [pts.get(k) for pts in samples]
        match = intersection([c[k] for c in cameras], observations, expected)
        if not match:
            continue
        xyz, supporters = match
        result[k] = [*xyz, "guided"]
        for j in supporters:
            if views[j]["ball"][k] is None:
                views[j]["ball"][k] = [*observations[j][:2], "guided"]
                added[j].append(k)
    for view, indices in zip(views, added, strict=True):
        if indices:
            view["ballSearch"] = sorted(set(view.get("ballSearch", [])).union(indices))
    return result
