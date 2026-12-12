"""Compare ground tracks to normalized bounding boxes from synchronized views."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from volley.geometry import project


def boxes(rows):
    """Bottom centre and height on the 1280x720 proxy, plus tentative side."""
    data = []
    for label, x, y, w, h in rows:
        if label not in (1, 3) or w <= 0 or h <= 0:
            continue
        data.append([1280 * x, 720 * (y + h / 2), 720 * h, label == 3])
    return np.array(data, float).reshape(-1, 4)


def pair(cost, threshold):
    """Maximise count within threshold, then minimise total error."""
    if cost.size == 0:
        return []
    valid = np.isfinite(cost) & (cost <= threshold)
    i, j = linear_sum_assignment(
        np.where(valid, cost, (1 + threshold) * (1 + min(cost.shape)))
    )
    return [(int(a), int(b)) for a, b in zip(i, j, strict=True) if valid[a, b]]


def align(data, annotations):
    """Convert each rally instant to that camera's original frame number."""
    src = data["sourceFrames"]
    streams = []
    for i, lag in enumerate(src["offsets"]):
        labels = annotations[f"AN{i + 1:02d}"]
        streams.append(
            [
                boxes(labels[str(src["first"] + lag + k * src["stride"])])
                for k in range(data["n"])
            ]
        )
    return streams


def position_array(players):
    return np.asarray(
        [[p if p else [np.nan, np.nan, np.nan] for p in pl["path"]] for pl in players],
        float,
    ).transpose(1, 0, 2)


def score(players, views, streams, tolerance=0.25):
    """Evaluate every displayed position, including interpolations and gaps."""
    xy = position_array(players)
    n, m = xy.shape[:2]
    camp = np.array([pl["id"].startswith("B") for pl in players])
    available = np.isfinite(xy[:, :, 0])
    hit = np.zeros((n, m, len(views)), bool)
    opposite = np.zeros_like(hit)
    residuals = []
    totals = []
    for j, (view, stream) in enumerate(zip(views, streams, strict=True)):
        count = 0
        for k, (p, truth) in enumerate(zip(view["matrices"], stream, strict=True)):
            count += len(truth)
            if p is None or not len(truth):
                continue
            proj = project(np.array(p), np.column_stack((xy[k, :, :2], np.zeros(m))))
            delta = np.linalg.norm(proj[:, None, :] - truth[None, :, :2], axis=2)
            normal = delta / truth[None, :, 2]
            different = camp[:, None] != truth[None, :, 3]
            for a, b in pair(np.where(different, np.inf, normal), tolerance):
                hit[k, a, j] = True
                residuals.append(float(delta[a, b]))
            for a, b in pair(normal, tolerance):
                opposite[k, a, j] = different[a, b]
        totals.append(count)
    corroborated = hit.sum(axis=2) >= 2
    cross = opposite.sum(axis=2) >= 2
    near = np.abs(xy[:, :, 0]) <= 1.5
    speeds = np.linalg.norm(np.diff(xy[:, :, :2], axis=0), axis=-1)

    def summary(mask):
        return {
            "displayed": int(mask.sum()),
            "twoOrMore": int((corroborated & mask).sum()),
            "none": int(((~hit.any(axis=2)) & mask).sum()),
            "oppositeTwoOrMore": int((cross & mask).sum()),
            "oppositeWithoutTwoSame": int((cross & ~corroborated & mask).sum()),
        }

    return {
        "slots": n * m,
        "labels": sum(totals),
        "matched": int(hit.sum()),
        "views": [
            {"labels": count, "matched": int(hit[:, :, i].sum())}
            for i, count in enumerate(totals)
        ],
        "medianMatchedPx": round(float(np.median(residuals)), 2) if residuals else None,
        "all": summary(available),
        "direct": summary(xy[:, :, 2] == 1),
        "interpolated": summary(xy[:, :, 2] == 0),
        "nearNet": summary(available & near),
        "away": summary(available & ~near),
        "stepsOverHalfMeter": int((speeds > 0.5).sum()),
        "perPlayer": {
            pl["id"]: summary(available & (np.arange(m) == j))
            for j, pl in enumerate(players)
        },
        "noSupport": [
            [int(k), players[a]["id"]]
            for k, a in np.argwhere(available & ~hit.any(axis=2))
        ],
        "opposite": [
            [int(k), players[a]["id"]] for k, a in np.argwhere(available & cross)
        ],
    }
