"""Merge floor measurements without allowing multiple votes from a camera."""

import numpy as np


def _clusters(source, radius):
    # Canonical ordering makes the outcome independent of camera upload order,
    # including in the case of tied distances.
    source.sort(key=lambda t: tuple(t[1]))
    x = np.asarray([p for _, p in source])
    d = np.linalg.norm(x[:, None, :2] - x[None, :, :2], axis=-1)
    component = [{i} for i in range(len(x))]
    links = np.transpose(np.nonzero(np.triu(d <= radius, 1)))
    for i, j in sorted(links, key=lambda a: d[tuple(a)]):
        if component[i] is component[j]:
            continue
        group = component[i] | component[j]
        if len({source[k][0] for k in group}) < len(group):
            continue
        ids = sorted(group)
        if d[np.ix_(ids, ids)].max() > radius:
            continue
        for k in group:
            component[k] = group
    result = []
    for i, group in enumerate(component):
        if i == min(group):
            observations = x[sorted(group)]
            avg = np.average(
                observations, axis=0, weights=np.maximum(observations[:, 2], 1e-6)
            )
            result.append((len(group), avg))
    return sorted(result, key=lambda a: (-a[0], -a[1][2], *a[1][:2]))


def combine(groups, radius=1.05, *, require_consensus=False):
    """Prefer independent evidence, then consider isolated single-camera points.

    With four cameras covering a half, require a second view. With three
    cameras preserve confident isolated observations. Do not penalise a team
    for cameras in which almost its entire half is out of frame. In strict
    mode every position must have support from distinct cameras.
    """
    points = []
    for sign in (-1, 1):
        source = [(i, p) for i, g in enumerate(groups) for p in g if p[0] * sign > 0]
        if not source:
            continue
        coverage = np.bincount([i for i, _ in source])
        active = int(np.count_nonzero(coverage >= 3))
        chosen = []
        for votes, p in _clusters(source, radius):
            if votes == 1:
                if require_consensus or active >= 4:
                    continue
                if active == 3 and (p[2] < 0.65 or abs(p[0]) > 9.5 or abs(p[1]) > 4.65):
                    continue
            gap = 0.5 if votes >= 2 else (1.2 if active >= 3 else 0.65)
            if all(np.linalg.norm(p[:2] - q[:2]) >= gap for q in chosen):
                chosen.append(p)
            if len(chosen) == 6:
                break
        points.extend(chosen)
    return np.array(points).reshape(-1, 6)
