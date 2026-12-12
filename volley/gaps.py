"""Recheck weaker multiview measurements inside short bracketed gaps."""

import itertools

import numpy as np

from .ball import arc
from .geometry import project, triangulate


def intersection(cams, points, expected):
    """Verify independent observations for one instant, using its current cameras."""
    ids = [
        i
        for i, (cam, point) in enumerate(zip(cams, points, strict=True))
        if cam is not None
        and point is not None
        and point[2] >= 3
        and np.linalg.norm(project(cam.P, expected)[0] - point[:2]) <= 14
    ]
    obs = [(cams[i], points[i][:2]) for i in ids]
    q = triangulate(obs, max_error=9, min_angle=12)
    if q is None or np.linalg.norm(q - expected) > 0.25:
        return None
    supporters = [
        i
        for i in ids
        if cams[i].P[2] @ np.r_[q, 1] > 0.1
        and np.linalg.norm(project(cams[i].P, q)[0] - points[i][:2]) <= 9
    ]
    if len(supporters) < 2 or max(points[i][2] for i in supporters) < 10:
        return None
    return q.round(4).tolist(), supporters


def recover(trace, cams, peaks, fps):
    """Keep actual ray intersections only. Never anchor on an assisted estimate.

    The peak signal is the moving yellow contrast at 1280x720. Each row of
    peaks must correspond to the same synchronized instant as the trace.
    """
    if len(trace) != len(peaks):
        raise ValueError("Instant manquant dans les observations.")
    valid = [
        i
        for i, row in enumerate(trace)
        if row["xyz"] is not None and not row.get("guided")
    ]
    output = list(trace)
    for left, right in itertools.pairwise(valid):
        if right - left <= 1 or (right - left) / fps > 0.27:
            continue
        a = [left / fps, *trace[left]["xyz"]]
        b = [right / fps, *trace[right]["xyz"]]
        for k in range(left + 1, right):
            expected = arc(a, b, k / fps)
            match = intersection(cams, peaks[k], expected)
            if not match:
                continue
            xyz, supporters = match
            output[k] = dict(
                trace[k],
                xyz=xyz,
                views=[i + 1 for i in supporters],
                guided=True,
            )
    return output
