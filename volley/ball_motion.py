"""Colour-independent, high-precision fallback for short visible flights."""

import cv2
import numpy as np

from .extend_flight import _fit, extend, local_peaks
from .geometry import project


def _contrast(a, b):
    blue, green, red = cv2.split(cv2.absdiff(a, b))
    return cv2.max(cv2.max(blue, green), red)


def compact_motion(current, neighbours, *, weak=None):
    """Find compact, transient changes at half size. Return full-size pixels."""
    if len(neighbours) != 2:
        return []
    before, after = neighbours
    change = cv2.min(_contrast(current, before), _contrast(current, after))
    # A moving ball uncovers a similar background on either side of the frame.
    change = cv2.subtract(
        change, cv2.convertScaleAbs(_contrast(before, after), alpha=0.5)
    )
    smooth = cv2.GaussianBlur(change, (3, 3), 0)
    mask = cv2.threshold(smooth, 16, 255, cv2.THRESH_BINARY)[1]
    # Cuts, large exposure jumps and failed registration can light up the
    # entire image. Do not rank noise fragments from such frames.
    if cv2.countNonZero(mask) > 0.20 * mask.size:
        return []
    if weak is not None:
        weak.extend(local_peaks(smooth))
    _, _, stats, centres = cv2.connectedComponentsWithStats(mask)
    w, h, area = stats[:, 2:].T
    keep = (
        (area >= 6)
        & (area <= 350)
        & (np.minimum(w, h) >= 2)
        & (np.maximum(w, h) <= 23)
        & (np.minimum(w, h) >= 0.45 * np.maximum(w, h))
        & (area >= 0.4 * w * h)
    )
    keep[0] = False
    options = []
    for i in np.flatnonzero(keep):
        u, v, a, b, count = stats[i]
        margin = max(4, max(a, b))
        region = mask[
            max(0, v - margin) : v + b + margin,
            max(0, u - margin) : u + a + margin,
        ]
        if cv2.countNonZero(region) > 1.5 * count:
            continue
        peak = int(smooth[v : v + b, u : u + a].max())
        score = min(0.99, 0.4 + peak / 200)
        cx, cy = centres[i]
        options.append([float(2 * cx + 0.5), float(2 * cy + 0.5), score])
    return sorted(options, key=lambda p: -p[2])[:12]


def _predictions(window):
    """Parabolas through all plausible first, middle and last observations."""
    half = len(window) // 2
    first, middle, last = window[0], window[half], window[-1]
    acceleration = (
        first[:, None, None] - 2 * middle[None, :, None] + last[None, None, :]
    ) / half**2
    ax, ay = np.moveaxis(acceleration, -1, 0)
    # Image y points down. A rolling ball has no downward curvature.
    i, j, k = np.nonzero((abs(ax) < 8) & (ay > 0.25) & (ay < 8))
    velocity = (last[k] - first[i]) / (2 * half)
    t = np.arange(-half, half + 1)[:, None]
    return (
        middle[j, None]
        + t * velocity[:, None]
        + 0.5 * t**2 * acceleration[i, j, k, None]
    )


def _vote(window, votes, fps):
    # A proposal only selects nearby measured pixels. Refit all of them before
    # voting so three coincidental detections cannot establish a flight.
    guesses = _predictions(window)
    if not len(guesses):
        return
    distances = np.sum((guesses[:, :, None] - window) ** 2, axis=-1)
    distances[~np.isfinite(distances)] = np.inf
    nearest = distances.min(axis=2)
    for row in np.flatnonzero((nearest < 10**2).sum(axis=1) >= 9):
        frames = np.sort(np.argsort(nearest[row])[:9])
        ids = distances[row, frames].argmin(axis=1)
        xy = window[frames, ids]
        if np.linalg.norm(np.ptp(xy, axis=0)) < 80:
            continue
        # Perspective can bend a fast sideways flight. Extrapolation beyond
        # the observations uses a stricter horizontal acceleration limit.
        fit = _fit(list(zip(frames, xy, strict=True)), max_horizontal=8)
        if fit is not None and fit[2, 1] > 0.35 and np.linalg.norm(fit[1]) * fps < 3400:
            votes[frames, ids] += 1


def _seed_path(choices, transforms, fps):
    """Vote locally so a brighter distractor cannot monopolise an entire clip."""
    width = max(map(len, choices), default=0)
    if not width:
        return [None] * len(choices)
    points = np.full((len(choices), width, 2), np.nan)
    votes = np.zeros(points.shape[:2], dtype=int)
    start = 0
    for k, (row, matrix) in enumerate(zip(choices, transforms, strict=True)):
        if matrix is None:
            start = k + 1
            continue
        if row:
            points[k, : len(row)] = project(
                np.linalg.inv(matrix), np.asarray(row)[:, :2]
            )
        if k - start >= 10:
            window = slice(k - 10, k + 1)
            _vote(points[window], votes[window], fps)
    path = []
    for row, counts in zip(choices, votes, strict=True):
        best = counts.max()
        winners = np.flatnonzero(counts == best)
        path.append(row[winners[0]] if best and len(winners) == 1 else None)
    return path


def motion_path(aligned, fps, *, recover=True, recovered=None, evidence=None):
    choices, transforms, peaks = [], [], []
    for current, near, transform in aligned:
        peaks.append([])
        choices.append(
            compact_motion(current, near, weak=peaks[-1] if recover else None)
        )
        transforms.append(transform)
    if evidence is not None:
        evidence.update(features=choices, transforms=transforms, weak=peaks)
    path = _seed_path(choices, transforms, fps)
    if recover and fps == 24 and any(path):
        extended = extend(path, transforms, choices, peaks)
        if recovered is not None:
            recovered.extend(i for i, p in enumerate(extended) if p and not path[i])
        return extended
    return path
