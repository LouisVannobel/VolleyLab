"""Use a short flight to search for additional image observations at 24 fps.

An extrapolated position is only a search centre. It is never emitted.
"""

import cv2
import numpy as np

from .ball import track_windows
from .geometry import project


def local_peaks(change):
    """Keep faint transient features separate from the primary detector."""
    zone = cv2.boxFilter(change, -1, (3, 3))
    maxima = cv2.dilate(zone, np.ones((9, 9), np.uint8))
    y, x = np.nonzero((zone >= 13) & (zone == maxima))
    idx = np.argsort(zone[y, x])[::-1][:160]
    return np.column_stack(
        (
            2 * x[idx] + 0.5,
            2 * y[idx] + 0.5,
            0.25 + np.minimum(zone[y[idx], x[idx]], 100) / 200,
        )
    )


def _fit(track, *, max_horizontal=4):
    """Fit the latest measurements in the stabilised image, with time in frames."""
    t = np.array([k for k, _ in track])
    t -= t[-1]
    xy = np.array([p for _, p in track])
    if not np.isfinite(xy).all():
        return None
    design = np.column_stack((np.ones(len(t)), t, 0.5 * t * t))
    fit = np.linalg.lstsq(design, xy, rcond=None)[0]
    residual = np.linalg.norm(design @ fit - xy, axis=1)
    if not (
        0.20 < fit[2, 1] < 8
        and abs(fit[2, 0]) < max_horizontal
        and residual.max() <= 6
        and np.mean(residual**2) <= 9
    ):
        return None
    return fit


def _nearby(points, guess, gate):
    if not len(points):
        return None
    options = np.asarray(points)
    distances = np.linalg.norm(options[:, :2] - guess, axis=1)
    best = int(distances.argmin())
    return options[best].tolist() if distances[best] < gate else None


def _grow(path, transforms, choices, peaks, track, direction):
    edge = track[-1][0]
    extra = {}
    for step in range(1, 14):
        k = edge + direction * step
        if not 0 <= k < len(path) or transforms[k] is None:
            break
        dt = k - track[-1][0]
        # A longer gap can hide a contact that changed the direction of play.
        if abs(dt) > 2:
            break
        fit = _fit(track[-12:])
        if fit is None:
            break
        guess = project(transforms[k], [1.0, dt, 0.5 * dt**2] @ fit)[0]
        if not (2 < guess[0] < 1278 and 2 < guess[1] < 718):
            break
        gate = 5.5 + 1.25 * abs(dt)
        if path[k] is not None:
            # A single recovered frame is usable between two agreeing anchors.
            if np.linalg.norm(path[k][:2] - guess) <= gate:
                return extra
            break
        candidate = _nearby(choices[k], guess, gate) or _nearby(peaks[k], guess, gate)
        if candidate is None:
            continue
        xy = project(np.linalg.inv(transforms[k]), candidate[:2])[0]
        trial = [*track[-11:], (k, xy)]
        if _fit(trial) is not None:
            track = trial
            extra[k] = candidate
    # Never extend a free end based on a single ambiguous observation.
    return extra if len(extra) >= 3 else {}


def extend(path, transforms, choices, peaks):
    """Extend in either direction without overwriting existing observations.

    Only original 9-point arcs seed searches. In particular, detections added
    in one direction cannot seed another extension or cross a failed alignment.
    """
    result = path.copy()
    proposals = {}
    for track in track_windows(path, transforms, 9, 11):
        gap_before = track[0][0] - 1
        gap_after = track[-1][0] + 1
        for direction, k in ((-1, gap_before), (1, gap_after)):
            if not 0 <= k < len(path) or path[k]:
                continue
            if np.linalg.norm(np.ptp([p for _, p in track], axis=0)) < 80:
                break
            for j, p in _grow(
                path, transforms, choices, peaks, track[::direction], direction
            ).items():
                proposals.setdefault(j, []).append(p)
    for j, points in proposals.items():
        if all(np.linalg.norm(np.subtract(p[:2], points[0][:2])) <= 5 for p in points):
            result[j] = max(points, key=lambda p: p[2])
    return result
