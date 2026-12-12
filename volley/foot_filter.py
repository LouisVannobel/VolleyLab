"""Discard whole ball runs that consistently coincide with players' shoes."""

import numpy as np

from .geometry import project


def ground_targets(view, players, k):
    p = view["matrices"][k]
    people = [pl["path"][k][:2] for pl in players if pl["path"][k]]
    if p is None or not people:
        return []
    floor = np.column_stack((people, np.zeros(len(people))))
    feet = project(np.asarray(p), floor)
    head = project(np.asarray(p), floor + [0, 0, 1.85])
    height = np.linalg.norm(head - feet, axis=1)
    return np.column_stack((feet, height))


def reject_shoes(view, fps, *, players=None, targets=None, max_gap=0.18):
    """Keep isolated overlaps with feet, especially on a bounce or a dig.

    Use a person-relative ellipse. Segment first on excessive speed or a
    tracking gap so a colour match cannot jump from an exiting ball to a shoe.
    """
    path = view["ball"]
    indices = np.flatnonzero([p is not None for p in path])
    if len(indices) < 3:
        return
    coords = np.array([path[k][:2] for k in indices], float)
    dt = np.diff(indices) / fps
    speed = np.linalg.norm(np.diff(coords, axis=0), axis=1) / dt
    breaks = np.flatnonzero((dt > max(max_gap, 1.1 / fps)) | (speed > 3400)) + 1
    for run in np.split(indices, breaks):
        if len(run) < 3:
            continue
        nearby = []
        for k in run:
            feet = (
                targets[k] if targets is not None else ground_targets(view, players, k)
            )
            if not len(feet):
                nearby.append(False)
                continue
            feet = np.asarray(feet)
            d = (feet[:, :2] - path[k][:2]) * [1, 1.8]
            nearby.append(bool(np.any(np.linalg.norm(d, axis=1) < 0.34 * feet[:, 2])))
        if np.mean(nearby) >= 0.70:
            for k in run:
                path[k] = None
            view["rejectedNearFeet"] = view.get("rejectedNearFeet", 0) + len(run)
