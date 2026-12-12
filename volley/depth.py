"""Screen triangulations for sensitivity to small image-coordinate changes."""

from itertools import combinations

import numpy as np

from .geometry import intersect_projections, project
from .timing import timing_warnings


def sensitivity(observations):
    """Keep the views fixed, and shift one pixel coordinate at a time by ±2 px.

    The linear solve uses the same camera normalization as triangulate().
    Re-selecting the inlier set or applying bounds would hide instability.
    """
    matrices = np.asarray([m for m, _ in observations], float)
    points = np.asarray([pt[:2] for _, pt in observations], float)
    rays = np.array(
        [
            np.linalg.solve(m[:, :3], [*p, 1.0])
            for m, p in zip(matrices, points, strict=True)
        ]
    )
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    cosine = min(abs(a @ b) for a, b in combinations(rays, 2))
    angle = float(np.degrees(np.arccos(min(cosine, 1.0))))
    perturb = np.eye(points.size).reshape((-1, *points.shape)) * 2
    samples = points + np.concatenate((np.zeros_like(points)[None], perturb, -perturb))
    xyz = intersect_projections(matrices, samples)
    if xyz is None:
        return angle, None
    shift = float(np.max(np.linalg.norm(xyz[1:] - xyz[0], axis=1)))
    return angle, shift


def assess(views, k, point):
    """Describe the supporting projections, including older saved analyses."""
    if not point or point[3] not in ("multi", "guided"):
        return None
    ids, observations = [], []
    limit = 9.05 if point[3] == "guided" else 12.05
    for i, view in enumerate(views, 1):
        pixel, m = view["ball"][k], view["matrices"][k]
        if not pixel or m is None:
            continue
        mat = np.asarray(m, float)
        if mat[2] @ np.r_[point[:3], 1] <= 0.1:
            continue
        if np.linalg.norm(project(mat, point[:3])[0] - pixel[:2]) <= limit:
            ids.append(i)
            observations.append((mat, pixel))
    if len(ids) < 2:
        return None
    try:
        angle, shift = sensitivity(observations)
    except np.linalg.LinAlgError:
        return None
    return dict(
        views=ids,
        angleDeg=round(angle, 2),
        shift2PxM=round(shift, 4) if shift is not None else None,
        fragile=angle < 12 or shift is None or shift >= 0.25,
    )


def _side(ball, geometry, start, step, frames):
    """Look for two consecutive positions at least half a metre from the plane."""
    previous = missing = 0
    for k in range(start, start + step * frames, step):
        if not 0 <= k < len(ball):
            break
        if not geometry[k] or geometry[k]["fragile"]:
            missing += int(not geometry[k])
            if missing > 1:
                break
            previous = 0
            continue
        x = ball[k][0]
        if abs(x) >= 0.5 and x * previous > 0:
            return x
        previous = x if abs(x) >= 0.5 else 0
    return 0


def net_reviews(data):
    """Locate low intersections with the reference plane, not actual net contacts."""
    net = data.get("net")
    if type(net) not in (int, float) or net <= 0:
        return []
    ball, geometry = data["ball"], data["ballGeometry"]
    context = round(data["fps"] / 2)
    reviews = []
    last = None
    for k in range(1, len(ball)):
        left, right = geometry[k - 1], geometry[k]
        if not left or not right:
            continue
        a, b = ball[k - 1], ball[k]
        if a[0] == 0 or a[0] * b[0] > 0:
            continue
        t = a[0] / (a[0] - b[0])
        y = a[1] + t * (b[1] - a[1])
        height = a[2] + t * (b[2] - a[2])
        if abs(y) > 4.5 or not 0 < height < net:
            continue
        before = _side(ball, geometry, k - 1, -1, context)
        after = _side(ball, geometry, k, 1, context)
        review = dict(
            frame=k - 1 + t,
            height=height,
            views=sorted(set(left["views"]).intersection(right["views"])),
            sameSide=before * after > 0,
        )
        # A fast return may intersect the same plane twice. Keep the lower
        # intersection, but never combine observations across a tracking gap.
        if (
            last is not None
            and k - last <= context
            and ball[last - 1][0] * a[0] < 0
            and review["sameSide"]
            and reviews[-1]["sameSide"]
            and all(geometry[last:k])
        ):
            reviews[-1] = min(reviews[-1], review, key=lambda r: r["height"])
        else:
            reviews.append(review)
        last = k
    return reviews


def annotate(data, *, warnings=None):
    """Attach diagnostics only, keeping every stored position unchanged."""
    views = data["views"]
    if len(views) < 2 or data.get("imageOnly"):
        data.pop("netReviews", None)
        return data
    if warnings is None:
        warnings = timing_warnings(views)
    if warnings:
        data["syncWarnings"] = warnings
    else:
        data.pop("syncWarnings", None)
    pairs = [set(w["views"]) for w in warnings]
    geometry = [assess(views, k, p) for k, p in enumerate(data["ball"])]
    for row in geometry:
        if row and any(pair.issubset(row["views"]) for pair in pairs):
            row.update(syncRisk=True, fragile=True)
    data["ballGeometry"] = geometry
    data["netReviews"] = net_reviews(data)
    return data
