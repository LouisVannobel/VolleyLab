"""Monocular flight fitting. Estimates are never stored as triangulations."""

from itertools import pairwise

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from .geometry import project

_MAX_REPROJECTION_PX = 18


def _ray_start(base, pixel, height):
    """Initialise an automatic fit in front of the camera, even above the horizon."""
    origin = -np.linalg.solve(base[:, :3], base[:, 3])
    ray = np.linalg.solve(base[:, :3], [*pixel, 1.0])
    ray /= np.linalg.norm(ray)
    if abs(ray[2]) > 1e-8:
        distance = (height - origin[2]) / ray[2]
        if 0 < distance < np.linalg.norm(origin) + 16:
            return origin + distance * ray
    # A high toss can be above the lens. Project the court centre at the
    # provisional height onto the ray instead of intersecting a parallel plane.
    distance = (np.array([0.0, 0.0, height]) - origin) @ ray
    return origin + max(1.0, distance) * ray


def _interior_arc(base, pixels, observed, fps, trim):
    """Fit a gravity-only flight to interior rays, without a contact prior."""
    inside = observed.copy()
    inside[:trim] = inside[-trim:] = False
    if inside.sum() < 6:
        return None
    u = np.linspace(0, 1, len(pixels))
    lift = 4.905 * ((len(pixels) - 1) / fps) ** 2 * u * (1 - u)
    # The unknowns are the starting point and the end-to-end displacement.
    rays = pixels[inside, :, None] * base[2] - base[:2]
    lhs = rays[:, :, :3]
    system = np.concatenate((lhs, u[inside, None, None] * lhs), axis=2)
    rhs = -(rays[:, :, 3] + lift[inside, None] * rays[:, :, 2])
    fit, _, rank, _ = np.linalg.lstsq(system.reshape(-1, 6), rhs.ravel(), rcond=None)
    if rank < 6:
        return None
    estimate = fit[:3] + u[:, None] * fit[3:]
    estimate[:, 2] += lift
    return estimate


def _consistent_range(base, arc, pixels, observed, fps):
    """Check all fits against one another, including the two interior fits."""
    # A contact can fall between frames or anywhere in the curvature window.
    # Two solutions on opposite sides of the drag fit can disagree by almost
    # two metres despite each being within one metre of it.
    estimates = [arc]
    keep = observed.copy()
    for trim in {1, max(1, round(fps * 0.125))}:
        interior = _interior_arc(base, pixels, observed, fps, trim)
        if interior is None:
            return np.zeros_like(keep)
        for other in estimates:
            keep &= np.linalg.norm(interior - other, axis=1) <= 1.0
        estimates.append(interior)
    return keep


def _stable_depth(base, arc, drag, observed, noise_px):
    """Propagate image noise through one arc, without priors from adjacent hits."""
    pixels = arc @ base[:, :3].T + base[:, 3]
    if observed.sum() < 6 or np.any(pixels[:, 2] <= 0):
        return np.zeros(len(arc), dtype=bool)
    uv = pixels[:, :2] / pixels[:, 2:]
    projection = (base[:2, :3] - uv[:, :, None] * base[2, :3]) / pixels[:, 2:, None]
    # Derivatives of XYZ with respect to both 3D contacts and the drag term.
    u = np.linspace(0, 1, len(arc))[:, None, None]
    curve = u * (1 - u)
    weight = u + drag * curve
    motion = np.concatenate(
        (
            (1 - weight) * np.eye(3),
            weight * np.eye(3),
            curve * (arc[-1] - arc[0])[:, None],
        ),
        axis=2,
    )
    jacobian = (projection @ motion)[observed].reshape(-1, 7)
    _, s, vt = np.linalg.svd(jacobian, full_matrices=False)
    if s[-1] <= s[0] * 1e-10:
        return np.zeros(len(arc), dtype=bool)
    # Reject positions sensitive to more than a metre of first-order motion.
    gain = np.linalg.norm((motion @ vt.T) / s, axis=(1, 2))
    return noise_px * gain <= 1.0


def _stabilize(view):
    """Reproject detections into the first usable camera and mark calibration cuts."""
    matrices = list(view["matrices"])
    valid, pixels = [], []
    for i, (point, matrix) in enumerate(zip(view["ball"], matrices, strict=True)):
        # A failed calibration is a cut even when the ball is off screen.
        if matrix is None:
            continue
        camera = np.asarray(matrix, dtype=float)
        if camera.shape != (3, 4) or not np.isfinite(camera).all():
            matrices[i] = None
            continue
        try:
            inverse = np.linalg.inv(camera[:, :3])
        except np.linalg.LinAlgError:
            matrices[i] = None
            continue
        if point:
            if not valid:
                base = camera
            valid.append(i)
            pixels.append(project(base[:, :3] @ inverse, point[:2])[0])
    if len(valid) < 6:
        return None

    # Interpolation helps locate impacts and initialise contacts. Only actual
    # detections contribute to the fit or receive a published position.
    frames = np.arange(len(matrices))
    dense = np.stack([np.interp(frames, valid, v) for v in np.array(pixels).T], axis=1)
    return dict(view, matrices=matrices), base, valid, dense


def _automatic_arcs(view, valid, dense, fps):
    """Split at likely impacts. Never let a short flight set a neighbour's depth."""
    cuts = np.cumsum([matrix is None for matrix in view["matrices"]])
    split = (np.diff(valid) > 0.22 * fps) | (np.diff(cuts[valid]) > 0)
    parts = np.split(valid, np.flatnonzero(split) + 1)
    k = max(1, round(fps * 0.125))
    err = np.linalg.norm(dense[2 * k :] - 2 * dense[k:-k] + dense[: -2 * k], axis=1)
    peaks = find_peaks(err, height=40, distance=max(2, 0.32 * fps))[0] + k
    runs = []
    contacts = set()
    arcs = []
    for part in parts:
        lo, hi = int(part[0]), int(part[-1])
        hits = [int(i) for i in peaks if lo + 0.2 * fps < i < hi - 0.2 * fps]
        contacts.update(hits)
        run = [lo, *hits, hi]
        runs.append(run)
        for start, end in pairwise(run):
            if 0.75 * fps <= end - start < 2.8 * fps:
                arcs.append((start, end, None))

    # A toss can leave two short fragments at the top of the image. Only
    # consider joining them when every intervening frame is calibrated.
    for left, right in pairwise(runs):
        start, last = left[-2:]
        first, end = right[:2]
        if (
            cuts[last] == cuts[first]
            and max(last - start, end - first) < 0.75 * fps
            and 0.75 * fps <= end - start < 2.8 * fps
            and max(view["ball"][last][1], view["ball"][first][1]) < 40
        ):
            arcs.append((start, end, (last, first)))
    return sorted(arcs), contacts


def _above_frame(view, start, xyz, gap):
    """Test the missing projections against the actual, possibly panning camera."""
    last, first = gap
    for i in range(last + 1, first):
        uvw = np.asarray(view["matrices"][i]) @ np.r_[xyz[i - start], 1]
        if not (uvw[2] > 0 and uvw[1] < 0):
            return False
    return True


class _FlightModel:
    """One or more consecutive arcs with a shared 3D point at each contact.

    The solver vector holds the XYZ triplets first, then one drag per arc.
    The frame grid and gravity term are fixed throughout the optimisation.
    """

    def __init__(self, base, dense, group, fps):
        self.base = base
        self.fps = fps
        self.times = times = np.array([t for t, _, _ in group])
        self.heights = np.array([z for _, z, _ in group])
        self.prior = np.array([np.nan if x is None else x for _, _, x in group])
        self.known = np.isfinite(self.prior)
        self.n_xyz = 3 * len(times)

        self.frames = frames = np.arange(times[0], times[-1] + 1)
        self.pixels = dense[frames]
        self.segment = np.clip(
            np.searchsorted(times, frames, side="right") - 1, 0, len(times) - 2
        )
        start, end = times[self.segment], times[self.segment + 1]
        self.u = ((frames - start) / (end - start))[:, None]
        self.gravity = 0.5 * 9.81 * (frames - start) * (end - frames) / fps**2

    def initial(self, use_rays):
        start = []
        pixels = self.pixels[self.times - self.frames[0]]
        for pixel, z in zip(pixels, self.heights, strict=True):
            if use_rays:
                start.extend(_ray_start(self.base, pixel, z))
            else:
                q = self.base[:2] - pixel[:, None] * self.base[2]
                start.extend([*np.linalg.solve(q[:, :2], -q[:, 2] * z - q[:, 3]), z])
        return np.r_[start, np.zeros(len(self.times) - 1)]

    def positions(self, x):
        points = x[: self.n_xyz].reshape(-1, 3)
        drag = x[self.n_xyz :, None]
        j, u = self.segment, self.u
        alpha = u + drag[j] * u * (1 - u)
        xyz = points[j] * (1 - alpha) + points[j + 1] * alpha
        xyz[:, 2] += self.gravity
        return xyz

    def residuals(self, x, mask, gap):
        predicted = project(self.base, self.positions(x)[mask])
        residual = ((predicted - self.pixels[mask]) / 7.0).ravel()
        drag = x[self.n_xyz :] / 0.11
        if gap:
            # The visible ends of a high toss need not be contact points.
            return np.r_[residual, drag]
        points = x[: self.n_xyz].reshape(-1, 3)
        known = self.known
        return np.r_[
            residual,
            (points[:, 2] - self.heights) / np.where(known, 0.29, 0.88),
            (points[known, 0] - self.prior[known]) / 0.33,
            np.maximum(0, abs(points[:, 1]) - 4.5) / 0.35,
            np.maximum(0, abs(points[:, 0]) - 10.8) / 0.5,
            np.maximum(0, points[:, 2] - 3.65) / 0.14,
            np.maximum(0, 0.1 - points[:, 2]) / 0.04,
            drag,
        ]

    def solve(self, initial, mask, gap):
        opt = least_squares(
            self.residuals, initial, args=(mask, gap), loss="soft_l1", max_nfev=80
        )
        xyz = self.positions(opt.x)
        errors = np.linalg.norm(project(self.base, xyz) - self.pixels, axis=1)
        return opt, xyz, errors


def _automatic_support(model, view, gap, xyz, observed, drag, median):
    """Test depth on one independent flight, including both sides of a toss."""
    sides = ()
    if gap:
        if not _above_frame(view, model.frames[0], xyz, gap):
            return np.zeros_like(observed)
        sides = (model.frames <= gap[0], model.frames >= gap[1])
        if any(observed[side].sum() < 6 for side in sides):
            return np.zeros_like(observed)

    keep = observed & _stable_depth(model.base, xyz, drag, observed, max(2.0, median))
    if keep.any():
        keep &= _consistent_range(model.base, xyz, model.pixels, observed, model.fps)
    for side in sides:
        if keep[side].sum() < 3:
            keep[side] = False
    return keep


def _fit_group(model, view, valid, automatic, gap):
    """Yield supported samples per arc, before reconciling shared contacts."""
    frames, base = model.frames, model.base
    mask = np.isin(frames, valid)
    if automatic and mask.sum() < 6:
        return
    initial = model.initial(automatic or view.get("ballFusion"))
    opt, xyz, errors = model.solve(initial, mask, gap)
    if gap and not np.all(errors[mask] <= _MAX_REPROJECTION_PX):
        # Remove a possible neighbouring contact before checking the gap.
        mask = mask & (errors <= _MAX_REPROJECTION_PX)
        if mask.sum() < 12:
            return
        opt, xyz, errors = model.solve(opt.x, mask, gap)
    if automatic and not opt.success:
        return

    in_front = xyz @ base[2, :3] + base[2, 3] > 0
    observed = mask & (errors <= _MAX_REPROJECTION_PX) & in_front
    for seg, drag in enumerate(opt.x[model.n_xyz :]):
        segment = model.segment == seg
        select = segment & mask
        if select.sum() < 3:
            continue
        median = float(np.median(errors[select]))
        if median > _MAX_REPROJECTION_PX or (
            not model.known.any() and (median > 9 or abs(drag) > 0.4)
        ):
            continue
        if automatic:
            # Automatic groups contain exactly one flight.
            keep = _automatic_support(model, view, gap, xyz, observed, drag, median)
        else:
            keep = segment & observed
        if keep.sum() >= 3:
            yield int(model.times[seg]), round(median, 2), frames[keep], xyz[keep]


def _visible_points(view, frames, points):
    """Check bounds and reprojection in the original, unstabilised image."""
    for k, point in zip(frames, points, strict=True):
        reproj = project(np.array(view["matrices"][k]), point)[0]
        if np.linalg.norm(reproj - view["ball"][k][:2]) > _MAX_REPROJECTION_PX:
            continue
        x, y, z = point
        if 0.0 < z < 12 and abs(x) < 15 and abs(y) < 10:
            yield k, point


def fit_view(view, fps, keys=None):
    """Return modelled positions, accepted arc starts and median pixel errors.

    Optional groups of (frame, height, longitudinal prior) constrain a joint
    fit. Automatic arcs are fitted independently, including shared contacts.
    """
    out = [None] * len(view["ball"])
    automatic = keys is None
    if automatic and view.get("weak"):
        return out, [], []
    prepared = _stabilize(view)
    if prepared is None:
        return out, [], []
    view, base, valid, dense = prepared

    if automatic:
        arcs, contacts = _automatic_arcs(view, valid, dense, fps)
        groups = (([(lo, 1.85, None), (hi, 1.85, None)], gap) for lo, hi, gap in arcs)
    else:
        contacts = set()
        groups = ((group, None) for group in keys)

    pending = {}
    knots, errors = [], []
    for group, gap in groups:
        model = _FlightModel(base, dense, group, fps)
        segments = _fit_group(model, view, valid, automatic, gap)
        for start, median, frames, points in segments:
            knots.append(start)
            errors.append(median)
            for k, point in _visible_points(view, frames, points):
                if k in contacts:
                    # Shared contacts require two independent fits within half a metre.
                    if k not in pending:
                        pending[k] = point
                        continue
                    if np.linalg.norm(point - pending[k]) > 0.5:
                        continue
                    point = 0.5 * (point + pending[k])
                out[k] = [*point.round(3).tolist(), "model"]
    return out, knots, errors
