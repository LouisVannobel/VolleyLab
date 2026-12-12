"""Screen neighbouring time offsets without modifying any camera's timeline."""

from itertools import combinations

import numpy as np

MIN_SAMPLES = 24


def _rays(view):
    """Keep the per-frame camera pose attached to each direct observation."""
    if view.get("weak"):
        return None
    n = len(view["ball"])
    matrices = np.zeros((n, 3, 4))
    pixels = np.full((n, 3), np.nan)
    for k, (pixel, matrix) in enumerate(
        zip(view["ball"], view["matrices"], strict=True)
    ):
        if (
            pixel is not None
            and matrix is not None
            and pixel[-1] not in ("guided", "extra")
        ):
            pixels[k] = [*pixel[:2], 1]
            matrices[k] = matrix
    linear = matrices[:, :, :3]
    valid = np.linalg.matrix_rank(linear) == 3
    if valid.sum() < MIN_SAMPLES:
        return None
    inverse = np.full_like(linear, np.nan)
    inverse[valid] = np.linalg.inv(linear[valid])
    centers = -np.einsum("nij,nj->ni", inverse, matrices[:, :, 3])
    directions = np.einsum("nij,nj->ni", inverse, pixels)
    return centers, directions, inverse


def _distances(a, b, offset):
    """Larger of the two point-to-epipolar-line distances for A[k], B[k+offset]."""
    ca, ra, ia = (x[1:-1] for x in a)
    cb, rb, ib = (x[1 + offset : len(x) - 1 + offset] for x in b)
    baseline = cb - ca
    # Each epipolar plane passes through both camera centres and the other ray.
    # Its normal dotted with the current ray gives the same residual up to sign.
    normal_a = np.cross(baseline, rb)
    normal_b = np.cross(baseline, ra)
    line_a = np.einsum("ni,nij->nj", normal_a, ia[:, :, :2])
    line_b = np.einsum("ni,nij->nj", normal_b, ib[:, :, :2])
    scale = np.minimum(np.linalg.norm(line_a, axis=1), np.linalg.norm(line_b, axis=1))
    residual = np.abs(np.sum(normal_a * ra, axis=1))
    usable = (scale > 1e-10) & (np.linalg.norm(baseline, axis=1) > 0.5)
    return np.divide(residual, scale, out=np.full_like(scale, np.nan), where=usable)


def timing_warnings(views):
    """Suggest checking a pair only when one offset consistently fits better."""
    tracks = [_rays(view) for view in views]
    warnings = []
    for (i, a), (j, b) in combinations(enumerate(tracks, 1), 2):
        if a is None or b is None:
            continue
        errors = np.array([_distances(a, b, lag) for lag in (-1, 0, 1)])
        # Compare exactly the same instants to avoid favouring a sparser track.
        errors = errors[:, np.isfinite(errors).all(axis=0)]
        if errors.shape[1] < MIN_SAMPLES:
            continue
        medians = np.median(errors, axis=1)
        best, second, _ = np.argsort(medians)
        if (
            best != 1
            and medians[best] <= 6
            and medians[second] - medians[best] >= 2
            and np.mean(errors[best] < errors[1]) >= 2 / 3
        ):
            warnings.append(
                dict(
                    views=[i, j],
                    offsetFrames=int(best) - 1,
                    samples=errors.shape[1],
                    medianPx=round(float(medians[1]), 2),
                    shiftedMedianPx=round(float(medians[best]), 2),
                )
            )
    return warnings
