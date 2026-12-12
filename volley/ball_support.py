"""Recheck sparse colour tracks against compact moving objects at 24 fps."""

import numpy as np

from .ball import select_path, track_windows
from .extend_flight import _fit, _nearby
from .geometry import project


def top_crossing(path, indices, fps):
    """Three observations ordered from the upper edge towards the court."""
    if len(indices) < 3 or not all(path[k] for k in indices[:3]):
        return False
    a, b, c = indices[:3]
    y0, y1, y2 = path[a][1], path[b][1], path[c][1]
    return y0 <= 36 and y0 < y1 < y2 and (y2 - y0) * fps >= 180 * abs(c - a)


def _trim(path, good, transforms):
    """Remove interior clutter during a toss and reject discontinuous joins."""
    for k in range(2, len(path) - 2):
        if not top_crossing(good, [k, k + 1, k + 2], 24):
            continue
        for i in range(k - 1, max(1, k - 49), -1):
            if transforms[i] is None or good[i]:
                break
            if top_crossing(path, [i, i - 1, i - 2], 24):
                path[i + 1 : k] = [None] * (k - i - 1)
                break
            if path[i] and path[i][1] <= 72:
                break
    for (a, p), (b, q) in track_windows(path.copy(), transforms, 2, 2):
        if not path[a] or not path[b]:
            continue
        if np.linalg.norm(q - p) * 24 <= 3400 * (b - a):
            continue
        if bool(good[a]) == bool(good[b]):
            return False
        edge, step = (b, 1) if good[a] else (a, -1)
        run = []
        k = edge
        while 0 <= k < len(path) and transforms[k] is not None:
            if not path[k]:
                if abs(k - run[-1]) >= 2:
                    break
                k += step
                continue
            if good[k] or len(run) >= 4:
                return False
            run.append(k)
            k += step
        for k in run:
            path[k] = None
    return True


def supported(motion, transforms, colours):
    """Only keep flight windows with repeated independent colour support."""
    valid = set()
    matches = {k for k, p in enumerate(motion) if p and _nearby(colours[k], p[:2], 16)}
    for track in track_windows(motion, transforms, 9, 11):
        if sum(k in matches for k, _ in track) < 5:
            continue
        if np.linalg.norm(np.ptp([xy for _, xy in track], axis=0)) < 80:
            continue
        valid.update(k for k, _ in track)
    return [p if k in valid else None for k, p in enumerate(motion)]


def _ending(track, transforms, weak):
    """Follow at most two measured contrast peaks as apparent speed decreases."""
    fit = _fit(track[-6:])
    if fit is None:
        return {}
    extra = {}
    for dt in (1, 2):
        k = track[-1][0] + dt
        if k >= len(transforms) or transforms[k] is None:
            return {}
        guess = project(transforms[k], [1.0, dt, 0.5 * dt * dt] @ fit)[0]
        p = _nearby(weak[k], guess, 6 + dt)
        if not p or p[2] < 0.37:
            return {}
        extra[k] = p
    return extra


def _arc_observations(track, before, fit, transforms, choices, weak):
    """Recheck a short gap using the measured peaks in the original frames."""
    start, end = track[0][0], track[-1][0]
    guesses = {}
    for k in range(max(before + 1, start - 3), end + 1):
        dt = k - end
        guesses[k] = project(transforms[k], [1.0, dt, 0.5 * dt * dt] @ fit)[0]
    prefix = {}
    for k in range(max(before + 1, start - 3), start):
        p = _nearby(choices[k], guesses[k], 6)
        if p and p[2] >= 0.55:
            prefix[k] = p
    result = prefix if len(prefix) >= 2 else {}
    if weak is not None:
        for k in range(min(result, default=start) + 1, end):
            if k not in result:
                p = _nearby(weak[k], guesses[k], 3.5)
                if p and p[2] >= 0.31:
                    result[k] = p
    return result


def later_arc(choices, transforms, confirmed, weak=None):
    """A smaller apparent flight after a fast one must show a clear apex."""
    uniform = [[[x, y, 0.70] for x, y, _ in row] for row in choices]
    path = select_path(
        uniform,
        transforms,
        24,
        min_speed=45,
        max_speed=600,
        velocity_scale=200,
        min_reward=3.0,
    )
    accepted = {}
    extra = {}
    for track in track_windows(path, transforms, 11, 14):
        start = track[0][0]
        before = next(
            (k for k in range(start - 1, max(-1, start - 15), -1) if confirmed[k]), None
        )
        if before is None or any(t is None for t in transforms[before:start]):
            continue
        pos = project(np.linalg.inv(transforms[before]), confirmed[before][:2])[0]
        if np.linalg.norm(pos - track[0][1]) > 40 * (start - before):
            continue
        fit = _fit(track)
        if fit is None or not (0.35 < fit[2, 1] < 4 and abs(fit[2, 0]) < 1.5):
            continue
        xy = np.array([p for _, p in track])
        if (
            min(xy[0, 1], xy[-1, 1]) - xy[:, 1].min() < 6
            or np.linalg.norm(np.ptp(xy, axis=0)) < 40
        ):
            continue
        t = np.array([j - track[-1][0] for j, _ in track])
        err = xy - np.c_[np.ones(len(t)), t, 0.5 * t * t] @ fit
        if np.mean(np.sum(err**2, axis=1)) > 1.6**2:
            continue
        for j, _ in track:
            # The uniform score is only used for association.
            accepted[j] = _nearby(choices[j], path[j][:2], 0.01)
        extra.update(_arc_observations(track, before, fit, transforms, choices, weak))
    return extra | accepted


def supplement(path, motion, transforms, colours, features, weak):
    """Keep the original image locations when the two signals agree."""
    good = supported(motion, transforms, colours)
    if not any(good):
        return path.copy(), []
    additions = {k: p for k, p in enumerate(good) if p}
    for track in track_windows(good, transforms, 9, 11):
        k = track[-1][0]
        if k + 2 >= len(good) or any(good[k + 1 : k + 3]) or any(path[k + 1 : k + 3]):
            continue
        additions.update(_ending(track, transforms, weak))
    for k, p in later_arc(features, transforms, good, weak).items():
        additions.setdefault(k, p)
    combined = path.copy()
    changed = []
    for k, p in additions.items():
        if not path[k] or (
            good[k] and np.linalg.norm(np.subtract(p[:2], path[k][:2])) > 22
        ):
            combined[k] = p
            changed.append(k)
    if not _trim(combined, good, transforms):
        return path.copy(), []
    return combined, sorted(k for k in changed if combined[k])
