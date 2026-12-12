"""All coordinates in metres, origin under the middle of the net. z points up."""

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import least_squares


def landmarks(length=18.0, width=9.0):
    x, y = length / 2, width / 2
    pts = [(-x, -y), (x, -y), (x, y), (-x, y), (0, -y), (0, y)]
    if length == 18:
        pts += [(-3, -y), (-3, y), (3, -y), (3, y)]
    return np.array(pts, float)


def project(matrix, xyz):
    pts = np.atleast_2d(xyz)
    uv = pts @ matrix[:, :-1].T + matrix[:, -1]
    return uv[:, :2] / uv[:, 2:3]


@dataclass
class Camera:
    H: np.ndarray
    P: np.ndarray
    error: float
    weak: bool

    def floor(self, uv):
        return project(np.linalg.inv(self.H), uv)

    def at_height(self, uv, z):
        h = self.P[:, [0, 1, 3]].copy()
        h[:, 2] += z * self.P[:, 2]
        return project(np.linalg.inv(h), uv)

    @property
    def center(self):
        return -np.linalg.solve(self.P[:, :3], self.P[:, 3])


def _intrinsic(width, height, f):
    return np.array([[f, 0.0, width / 2], [0.0, f, height / 2], [0.0, 0.0, 1.0]])


def calibrate(points, width, height, length=18, court_width=9):
    refs = landmarks(length, court_width)
    idx = [i for i in range(min(len(points), len(refs))) if points[i] is not None]
    xy = refs[idx]
    uv = np.array([points[i] for i in idx], float)
    if len(idx) < 4 or uv.shape != xy.shape or not np.isfinite(uv).all():
        raise ValueError("Il faut au moins quatre repères au sol.")
    if len(np.unique(uv, axis=0)) < len(uv):
        raise ValueError("Deux repères occupent le même point sur l’image.")
    if min(np.bincount((xy[:, 1] > 0).astype(int), minlength=2)) < 2:
        raise ValueError("Place au moins deux repères sur chaque ligne de touche.")
    if cv2.contourArea(cv2.convexHull(uv.astype("float32"))) < width * height * 0.001:
        raise ValueError("Choisis des repères plus espacés sur l’image.")
    H, _ = cv2.findHomography(xy, uv, 0)
    if H is None or np.linalg.cond(H) > 1e9:
        raise ValueError("Repères incompatibles. Vérifie leur ordre.")
    depths = np.c_[refs[:4], np.ones(4)] @ H[2]
    if min(depths) <= 0:
        raise ValueError("Les lignes se croisent. Vérifie les numéros des repères.")
    # Estimate focal length from orthogonality and equal lengths of the two axes.
    s = max(width, height)
    a, b = (np.linalg.inv(_intrinsic(width, height, s)) @ H)[:, :2].T
    aa = np.array([a[2] * b[2] * 2, a[2] ** 2 - b[2] ** 2])
    bb = -np.array([2 * a[:2] @ b[:2], a[:2] @ a[:2] - b[:2] @ b[:2]])
    f2 = (aa @ bb) / max(aa @ aa, 1.0e-16)
    weak = not 0.12 < f2 < 12.25 or np.linalg.norm(aa) < 0.015 * (a @ a + b @ b)
    f = s if weak else np.sqrt(f2) * s
    xyz = np.c_[xy, np.zeros(len(idx))]
    ok, r, t = cv2.solvePnP(xyz, uv, _intrinsic(width, height, f), None)
    if not ok:
        raise ValueError("La pose de cette caméra est indéterminée.")

    def matrix(v):
        return (
            _intrinsic(width, height, np.exp(v[6]))
            @ np.c_[cv2.Rodrigues(v[:3])[0], v[3:6]]
        )

    def loss(v):
        return np.r_[(project(matrix(v), xyz) - uv).ravel(), 1.5 * (v[6] - np.log(f))]

    fit = least_squares(
        loss,
        np.r_[r.ravel(), t.ravel(), np.log(f)],
        max_nfev=70,
        bounds=([-np.inf] * 6 + [np.log(0.3 * s)], [np.inf] * 6 + [np.log(4 * s)]),
    )
    P = matrix(fit.x)
    # Either orientation of the court drawing is supported.
    if -np.linalg.solve(P[:, :3], P[:, 3])[2] < 0:
        P[:, 2] *= -1
    err = np.sqrt(np.mean(np.sum((project(P, xyz) - uv) ** 2, axis=1)))
    if not np.isfinite(err) or err > s * 0.03:
        raise ValueError(
            "Projection incohérente. Vérifie les repères et le sens des deux camps."
        )
    return Camera(H, P, float(err), bool(weak or err > s * 0.008))


def intersect_projections(matrices, pixels):
    """Linear triangulation for one or more samples shaped (..., views, 2)."""
    if len(matrices) < 2:
        return None
    equations = (
        matrices[:, :2] - pixels[..., None] * matrices[:, 2:3]
    ) / np.linalg.norm(matrices[:, 0, :3], axis=1)[:, None, None]
    system = equations.reshape(*pixels.shape[:-2], -1, 4)
    points = np.linalg.svd(system, full_matrices=False)[2][..., -1, :]
    if np.any(np.abs(points[..., 3]) <= 1e-8):
        return None
    return points[..., :3] / points[..., 3:]


def _reprojection_errors(matrices, pixels, point):
    projected = matrices @ [*point, 1.0]
    visible = projected[:, 2] > 0.1
    errors = np.full(len(matrices), np.inf)
    uv = projected[visible, :2] / projected[visible, 2:]
    errors[visible] = np.linalg.norm(uv - pixels[visible], axis=1)
    return errors


def triangulate(observations, max_error=12.0, min_angle=6.0):
    """Reject nearly parallel rays and select a consensus among two or more views."""
    valid, rays = [], []
    for cam, pixel in observations:
        if not np.isfinite(pixel).all() or not np.isfinite(cam.P).all():
            continue
        try:
            direction = np.linalg.solve(cam.P[:, :3], [*pixel, 1.0])
        except np.linalg.LinAlgError:
            continue
        valid.append((cam, pixel))
        rays.append(direction / np.linalg.norm(direction))
    if len(valid) < 2:
        return None
    matrices = np.array([cam.P for cam, _ in valid])
    pixels = np.array([pixel for _, pixel in valid])
    limit = np.cos(np.deg2rad(min_angle))
    best = None
    for i, j in combinations(range(len(rays)), 2):
        cosine = abs(rays[i] @ rays[j])
        if cosine > limit:
            continue
        pt = intersect_projections(matrices[[i, j]], pixels[[i, j]])
        if pt is None:
            continue
        errors = _reprojection_errors(matrices, pixels, pt)
        good = errors <= max_error
        if not (good[i] and good[j]):
            continue
        count = np.count_nonzero(good)
        if count > 2:
            pt = intersect_projections(matrices[good], pixels[good])
            if pt is None:
                continue
            errors = _reprojection_errors(matrices, pixels, pt)
        if not (-0.15 <= pt[2] <= 16 and abs(pt[0]) < 17 and abs(pt[1]) < 12):
            continue
        err = errors[good].max()
        key = (count, -err - 0.5 * cosine)
        if err <= max_error and (best is None or key > best[0]):
            best = (key, pt)
    return best[1] if best else None
