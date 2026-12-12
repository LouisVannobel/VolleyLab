"""Reproducible track labels and possible swaps, without jersey recognition."""

from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

# Six equal cells on a half court. The order has no rotation or role semantics.
_CENTRES = np.array([(x, y) for x in (6.75, 2.25) for y in (-3, 0, 3)])


def opening_order(team, fps, *, spatial_teams=None):
    """Order complete lineups and report which assignments tolerate a 20 cm shift."""
    if len(team) != len(_CENTRES):
        return team
    window = max(2, round(fps / 4))
    positions = []
    for player in team:
        direct = [p[:2] for p in player["path"][:window] if p and p[2]]
        if 3 * len(direct) < 2 * window:
            return team
        x, y = np.median(direct, axis=0)
        positions.append((abs(x), y))

    cost = cdist(positions, _CENTRES, "sqeuclidean")
    _, cells = linear_sum_assignment(cost)
    separation = cdist(_CENTRES[cells], _CENTRES)

    def unchanged(radius):
        # A point moving by r can narrow the squared-cost gap between two
        # cells by at most 2r times their separation.
        _, alternative = linear_sum_assignment(cost - 2 * radius * separation)
        return np.array_equal(cells, alternative)

    # Keep the detector order only when the minimum itself is tied.
    if not unchanged(1e-9):
        return team
    if spatial_teams is not None and unchanged(0.20):
        spatial_teams.append(team[0]["id"][0])
    return [
        dict(team[i], id=slot["id"])
        for i, slot in zip(np.argsort(cells), team, strict=True)
    ]


def _swap_fits(delta, start, near, opposite):
    # Exchanging labels negates the relative position, leaving the midpoint fixed.
    velocity = (delta[near] - delta[start]) / (near - start)
    predicted = delta[near] + velocity * (opposite - near)
    return (
        np.linalg.norm(predicted - delta[opposite])
        > np.linalg.norm(predicted + delta[opposite]) + 1
    )


def _sample(point):
    # Older replays may encode 0/1 as text or booleans. A source label alone
    # supplies no evidence for either a detection or an interpolation.
    if point is None or point[2] not in (0, 1, "0", "1"):
        return np.nan, np.nan, 0
    return point[0], point[1], int(point[2])


def _contested(player):
    """Raw assignment conflicts survive smoothing and spatial relabelling."""
    tags = player.get("contested")
    if not isinstance(tags, list):
        return set()
    return {
        tuple(tag)
        for tag in tags
        if isinstance(tag, list)
        and len(tag) == 2
        and all(type(i) is int and i >= 0 for i in tag)
        and tag[0] < len(player["path"])
    }


def crossing_checks(players, fps):
    """Mark disputed detections and possible swaps for review, never relabel."""
    if fps < 6:
        return []
    step = round(fps / 3)
    paths = {
        p["id"]: np.array([_sample(q) for q in p["path"]], dtype=float) for p in players
    }
    contested = {p["id"]: _contested(p) for p in players}
    checks = []
    for a, b in combinations(paths, 2):
        if a[0] != b[0]:
            continue
        delta = paths[a][:, :2] - paths[b][:, :2]
        direct = (paths[a][:, 2] == 1) & (paths[b][:, 2] == 1)
        distance = np.linalg.norm(delta, axis=1)
        # A contested detection is relevant only if both tracks survive and
        # one of them bridges the missed measurement by interpolation.
        candidates = {
            k
            for k, _ in contested[a] & contested[b]
            if np.isfinite(distance[k]) and paths[a][k, 2] != paths[b][k, 2]
        }
        close = np.flatnonzero(~direct & (distance < 0.5))
        for group in np.split(close, np.flatnonzero(np.diff(close) > step) + 1):
            if not len(group):
                continue
            k = int(group[np.argmin(distance[group])])
            left, right = k - step, k + step
            start, end = left - step, right + step
            if start < 0 or end >= len(delta) or not (direct[left] and direct[right]):
                continue
            # Widen an outer velocity baseline by one frame if its endpoint
            # was interpolated. The two samples nearest the crossing stay fixed.
            if not direct[start]:
                start -= 1
            if not direct[end]:
                end += 1
            if (
                start < 0
                or end >= len(delta)
                or not direct[start]
                or not direct[end]
                or not np.isfinite(distance[start : end + 1]).all()
            ):
                continue
            if _swap_fits(delta, start, left, right) and _swap_fits(
                delta, end, right, left
            ):
                candidates.add(k)
        if candidates:
            frames = sorted(candidates)
            for group in np.split(frames, np.flatnonzero(np.diff(frames) > step) + 1):
                k = int(group[np.argmin(distance[group])])
                checks.append({"frame": k, "ids": [a, b]})
    return sorted(checks, key=lambda row: row["frame"])
