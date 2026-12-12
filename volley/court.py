"""Estimate indoor volleyball court corners from colour boundaries or line evidence."""

import cv2
import numpy as np

from .court_lines import locate_lines, support
from .geometry import calibrate, landmarks, project


def _edges(mask):
    h, w = mask.shape
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = [c for c in cs if cv2.contourArea(c) > w * h * 0.004]
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < w * h * 0.04:
        return None
    joined = np.vstack(cs).reshape(-1, 2)
    pts = joined[
        (joined[:, 0] > 3)
        & (joined[:, 0] < w - 4)
        & (joined[:, 1] > 3)
        & (joined[:, 1] < h - 4)
    ].astype(np.float32)
    if len(pts) < 200:
        return None
    center = c.reshape(-1, 2).mean(axis=0)
    rng = np.random.default_rng(42)
    lines = []
    for _ in range(8):
        if len(pts) < 60:
            break
        a, b = pts[rng.integers(len(pts), size=(2, 300))]
        normals = (a - b)[:, ::-1] * np.array([1, -1], dtype=np.float32)
        lengths = np.linalg.norm(normals, axis=1)
        normals /= np.maximum(lengths, 1)[:, None]
        d = np.sum(a * normals, axis=1)
        dist = pts[:, 0:1] * normals[:, 0] + pts[:, 1:2] * normals[:, 1] - d
        votes = (np.abs(dist) < 2.1).sum(axis=0)
        votes[lengths < 32] = 0
        j = votes.argmax()
        if votes[j] < 55:
            break
        inliers = pts[np.abs(dist[:, j]) < 2.8]
        pts = pts[np.abs(dist[:, j]) > 5.0]
        vx, vy, x, y = cv2.fitLine(
            inliers.astype("float32"), cv2.DIST_L2, 0, 0.01, 0.01
        ).ravel()
        line = np.array([vy, -vx, vx * y - vy * x])
        if line[:2] @ center + line[2] < 0:
            line *= -1
        if line[:2] @ center + line[2] < h * 0.04:
            continue
        if np.mean(c[:, 0, :] @ line[:2] + line[2] < -7.0) > 0.18:
            continue
        if any(other[:2] @ line[:2] > 0.996 for other in lines):
            continue
        lines.append(line)
        if len(lines) == 4:
            break
    if len(lines) < 4:
        return None
    lines.sort(key=lambda edge: np.arctan2(edge[1], edge[0]))
    corners = np.cross(lines, np.roll(lines, -1, axis=0))
    if np.min(abs(corners[:, 2])) < 0.09:
        return None
    corners = corners[:, :2] / corners[:, 2, None]
    if np.any(np.abs(corners / [w, h] - 0.5) > 0.84) or not cv2.isContourConvex(
        corners.astype("float32")
    ):
        return None
    # This first ordering is only a guess. End-on views can reverse apparent lengths.
    side = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    if side[0] + side[2] < side[1] + side[3]:
        corners = np.roll(corners, 1, axis=0)
    poly = cv2.fillConvexPoly(np.zeros_like(m), np.int32(corners), 255)
    score = np.sum((m > 0) & (poly > 0)) / max(1, np.sum(poly > 0))
    if score < 0.52:
        return None
    return corners, score


def _colour_masks(small):
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    for lower, upper in [
        ((1, 63, 150), (23, 235, 255)),
        ((5, 40, 120), (32, 210, 255)),
        ((87, 72, 80), (125, 255, 255)),
    ]:
        yield cv2.inRange(hsv, lower, upper)
    # Muted red flooring often straddles the hue wrap-around under gym lighting.
    blue, green, red = cv2.split(small.astype(np.int16))
    yield ((red - green > 16) & (red > 103) & (green - blue < 26)).astype(
        np.uint8
    ) * 255


def _markings(small):
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    peaks = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    return cv2.dilate((peaks > 12).astype(np.uint8), np.ones((5, 5), np.uint8))


def _candidate(corners, ratio, score, w, h, lines=None):
    if corners[:2, 1].mean() > corners[2:, 1].mean():
        corners = np.roll(corners, 2, axis=0)
    if corners[0, 0] > corners[1, 0]:
        corners = corners[[1, 0, 3, 2]]
    points = corners / ratio
    try:
        cam = calibrate(points, w, h)
    except (ValueError, np.linalg.LinAlgError, cv2.error):
        return None
    if not (1.0 < cam.center[2] < 40.0) or cam.error > 0.012 * w:
        return None
    if lines is not None:
        # A coloured floor can extend into the free zone. Check its perimeter
        # against painted lines independently of the centre, attacks and tape.
        xy = project(cam.H, landmarks()) * ratio
        top = project(cam.P, [[0, -4.5, 2.43], [0, 4.5, 2.43]]) * ratio
        start = np.vstack((xy[[0, 1, 2, 3, 4, 6, 8]], top[0]))
        end = np.vstack((xy[[1, 2, 3, 0, 5, 7, 9]], top[1]))
        evidence = support(lines, start, end)
        # A dense textured region can match nearly any line. Also sample outside
        # each stripe to check that the marking stands out from its surroundings.
        normal = (end - start)[:, ::-1] * [-1, 1]
        normal *= 10 / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1)
        contrast = evidence - 0.5 * (
            support(lines, start + normal, end + normal)
            + support(lines, start - normal, end - normal)
        )
        visible = (evidence > 0.48) & (contrast > 0.19)
        if not (visible[[0, 2]].any() and visible[[1, 3]].any()):
            return None
        if np.count_nonzero(visible[4:]) < 2:
            return None
    return points.round(2).tolist(), float(score / (1.0 + cam.error / (w * 0.006)))


def _locate(frame):
    h, w = frame.shape[:2]
    ratio = 960 / w
    small = cv2.resize(frame, (960, round(h * ratio)), interpolation=cv2.INTER_AREA)
    markings = None
    for mask in _colour_masks(small):
        hit = _edges(mask)
        if hit is None:
            continue
        corners, score = hit
        if markings is None:
            markings = _markings(small)
        # A 9 m end line can appear longer than a foreshortened 18 m sideline.
        options = [
            _candidate(np.roll(corners, shift, axis=0), ratio, score, w, h, markings)
            for shift in (0, 1)
        ]
        best = max(filter(None, options), key=lambda option: option[1], default=None)
        if best:
            return best
    # Preserve thin lines when working with the standard 1280×720 import.
    ratio = 1280 / w
    if w != 1280:
        frame = cv2.resize(
            frame, (1280, round(h * ratio)), interpolation=cv2.INTER_AREA
        )
    hit = locate_lines(frame)
    if hit is not None:
        corners, score = hit
        candidate = _candidate(corners, ratio, score, w, h)
        if candidate:
            return candidate
    return [], 0.0


def locate(frame):
    points, quality = _locate(frame)
    if points:
        return points, quality

    # Dim lights lower the contrast of the net and thin painted lines.
    # Compensate for exposure and blur only when the unmodified frame failed.
    white = np.percentile(frame[::4, ::4].max(axis=2), 99)
    if white < 40:
        return [], 0.0
    gain = np.clip(250 / white, 1.0, 2.8)
    if gain > 1.25:
        # A substantial exposure boost also amplifies noise. Avoid sharpening it.
        enhanced = cv2.convertScaleAbs(frame, alpha=gain)
    else:
        blurred = cv2.GaussianBlur(frame, (0, 0), 1.5 * frame.shape[1] / 1280)
        enhanced = cv2.addWeighted(frame, 2 * gain, blurred, -gain, 0)
    points, quality = _locate(enhanced)
    if points:
        # Sharpening can amplify incidental stripes in signs or clothing.
        # Require a substantial footprint before trusting this second pass.
        area = cv2.contourArea(np.asarray(points, np.float32))
        if area >= 0.05 * frame.shape[0] * frame.shape[1]:
            return points, quality
    return [], 0.0
