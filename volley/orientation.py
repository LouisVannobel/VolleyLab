"""Resolve the 180° ambiguity of a court using simultaneous player positions."""

from itertools import combinations, product

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .geometry import Camera


def _support(a, b):
    # One vote per player, tapering to zero at a metre of disagreement.
    votes = np.maximum(0, 1 - cdist(a, b))
    return votes[linear_sum_assignment(votes, maximize=True)].sum()


def _agreement(left, right, step):
    margins = []
    for a, b in zip(left[::step], right[::step], strict=True):
        if min(len(a), len(b)) < 6:
            continue
        x, y = np.asarray(a)[:, :2], np.asarray(b)[:, :2]
        # Two cameras showing only opposite halves could appear to match.
        if any(
            np.count_nonzero(sign * p[:, 0] > 0) < 2 for p in (x, y) for sign in (-1, 1)
        ):
            continue
        direct, rotated = _support(x, y), _support(x, -y)
        # Mirrored lineups with partial occlusions can support both assignments.
        best = max(direct, rotated)
        decisive = best >= 2 and 2 * min(direct, rotated) < best
        margins.append(direct - rotated if decisive else 0)
    if len(margins) >= 6:
        for sign in (1, -1):
            if np.mean(sign * np.asarray(margins) >= 1.5) >= 2 / 3:
                return sign
    return 0


def _rotate(frames, cameras, view):
    for k, cam in enumerate(cameras):
        if cam is None:
            continue
        if len(frames[k]):
            points = np.array(frames[k])
            points[:, :2] *= -1
            frames[k] = points
        h = cam.H * [-1, -1, 1]
        p = cam.P * [-1, -1, 1, 1]
        cameras[k] = Camera(h, p, cam.error, cam.weak)
        view["matrices"][k] = p.round(6).tolist()
    view["flip"] = True


def align_views(raw, cameras, views, sources, fps):
    """Keep camera one fixed. Apply only rotations shared by every valid solution."""
    for view, source in zip(views, sources, strict=True):
        if source.get("flip"):
            view["flip"] = True
    if len(raw) < 2 or any(
        s.get("flip") or not s.get("autoOrient", True) for s in sources
    ):
        return None

    step = max(1, round(fps / 4))
    pairs = []
    for i, j in combinations(range(len(raw)), 2):
        sign = _agreement(raw[i], raw[j], step)
        if sign:
            pairs.append((i, j, sign))
    # At most eight possible orientations for the other three cameras.
    solutions = [
        signs
        for signs in product((1, -1), repeat=len(raw))
        if signs[0] == 1 and all(signs[i] * signs[j] == sign for i, j, sign in pairs)
    ]
    rotated, uncertain = [], []
    for i in range(1, len(raw)):
        choices = {s[i] for s in solutions}
        if choices == {-1}:
            _rotate(raw[i], cameras[i], views[i])
            rotated.append(i + 1)
        elif choices != {1}:
            uncertain.append(i + 1)
    if rotated or uncertain:
        return {"rotated": rotated, "uncertain": uncertain}
    return None
