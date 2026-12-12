"""Reproducible timing study. No media or project metadata is modified.

The sign convention is image A[i] and B[i+lag] for the same instant.
The estimated delay is deliberately not applied to imported matches.
"""

import json
from pathlib import Path

import numpy as np

from volley.ball import interpolate_impacts
from volley.geometry import Camera, project, triangulate

FPS = 24
ROOT = Path(__file__).resolve().parents[1]


def camera(eye):
    eye = np.asarray(eye, dtype=float)
    aim = np.array([0, 0, 2.0]) - eye
    axis = aim / np.linalg.norm(aim)
    right = np.cross(axis, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.array([right, np.cross(axis, right), axis])
    P = (
        np.array([[920, 0, 640], [0, 920, 360], [0, 0, 1.0]])
        @ np.c_[rotation, -rotation @ eye]
    )
    return Camera(P[:, [0, 1, 3]], P, 0, False)


def shift(x, lag):
    """Translate a sequence in time. Pad the ends rather than wrapping."""
    out = np.full_like(x, np.nan, dtype=float)
    if abs(lag) < len(x):
        i = np.arange(max(0, -lag), min(len(x), len(x) - lag))
        out[i + lag] = x[i]
    return out


def paired(x, y, lag):
    b = shift(y, -lag)
    indices = np.flatnonzero(np.isfinite(x).all(axis=1) & np.isfinite(b).all(axis=1))
    return indices, x[indices], b[indices]


def estimate(a, b, x, y, radius=6):
    """Compare symmetric distances to epipolar lines for two static cameras."""
    if a.weak or b.weak or np.linalg.norm(a.center - b.center) < 0.5:
        return None
    e = b.P @ np.r_[a.center, 1.0]
    skew = np.array([[0, -e[2], e[1]], [e[2], 0, -e[0]], [-e[1], e[0], 0]])
    F = skew @ b.P @ np.linalg.pinv(a.P)
    scores = []
    for lag in range(-radius, radius + 1):
        indices, u, v = paired(x, y, lag)
        if len(indices) < max(24, 0.25 * len(x)):
            continue
        h1 = np.c_[u, np.ones(len(u))]
        h2 = np.c_[v, np.ones(len(v))]
        L2, L1 = h1 @ F.T, h2 @ F
        scales = np.minimum(
            np.linalg.norm(L1[:, :2], axis=1), np.linalg.norm(L2[:, :2], axis=1)
        )
        if scales.min() < 1e-10:
            continue
        distances = np.abs(np.sum(h2 * L2, axis=1)) / scales
        scores.append((float(np.median(distances)), lag))
    scores.sort()
    if len(scores) < 2 or scores[0][0] > 6 or scores[1][0] - scores[0][0] < 1.0:
        return None
    return scores[0][1]


def error(a, b, x, y, truth, lag):
    idx, uv, xy = paired(x, y, lag)
    errors = []
    for k, p, q in zip(idx, uv, xy, strict=True):
        pt = triangulate([(a, p), (b, q)])
        if pt is not None:
            errors.append(np.linalg.norm(pt - truth[k]))
    return errors, len(idx)


IMPACTS = [
    (0, 9.1, -2.3, 3.2),
    (0.75, -6.5, 1.1, 0.9),
    (2.20, -1.6, 0.3, 2.1),
    (3.35, -1.4, 3.5, 3.2),
    (3.78, 4.7, 1.8, 0.7),
    (5.55, 1.6, -0.2, 2.2),
    (6.6, 1.1, -3.2, 3.2),
    (7.0, -5.3, -1.1, 0.12),
]


def synthetic_rally():
    return np.array(
        [
            p[:3]
            for p in interpolate_impacts(IMPACTS, int(IMPACTS[-1][0] * FPS) + 1, FPS)
        ]
    )


def study(trials=8):
    truth = synthetic_rally()
    rows = []
    a = camera([-14, 17, 7])
    for name, eye in [("écart large", [13, 16, 7]), ("écart faible", [-10, 17, 7])]:
        b = camera(eye)
        for lag in (0, 1, 2, 4):
            errors, aligned, selected = [], [], []
            total = aligned_total = 0
            for seed in range(trials):
                rng = np.random.default_rng(seed)
                tracks = []
                for cam in [a, b]:
                    pixels = project(cam.P, truth) + rng.normal(0, 2, (len(truth), 2))
                    pixels[rng.random(len(pixels)) < 0.2] = np.nan
                    pixels[
                        (pixels[:, 0] < 0)
                        | (pixels[:, 0] >= 1280)
                        | (pixels[:, 1] < 0)
                        | (pixels[:, 1] >= 720)
                    ] = np.nan
                    tracks.append(pixels)
                x, y = tracks[0], shift(tracks[1], lag)
                found = estimate(a, b, x, y)
                selected.append(found)
                e, n = error(a, b, x, y, truth, 0)
                errors.extend(e)
                total += n
                if found is not None:
                    e, n = error(a, b, x, y, truth, found)
                    aligned.extend(e)
                    aligned_total += n

            def measure(values, n):
                return {
                    "points": len(values),
                    "paired": n,
                    "median_cm": round(100 * float(np.median(values)), 1)
                    if values
                    else None,
                    "p90_cm": round(100 * float(np.percentile(values, 90)), 1)
                    if values
                    else None,
                }

            rows.append(
                {
                    "cameras": name,
                    "shift_frames": lag,
                    "trials": trials,
                    "correct": selected.count(lag),
                    "refused": selected.count(None),
                    "raw": measure(errors, total),
                    "aligned": measure(aligned, aligned_total),
                }
            )
    return rows


def main():
    rows = study()
    dest = ROOT / "work" / "synchronisation.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(dest)


if __name__ == "__main__":
    main()
