"""Player association operates on ground measurements. No identity recognition."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from .geometry import project
from .identity import opening_order
from .multiview import combine

_MISS_COST = 4.4


def remove_stationary_officials(frames, cameras, fps):
    """Exclude persistent corner and referee-stand detections before assignment.

    An official above the floor can project well inside the back court. Check
    the same ray at stand height and require prolonged stationarity. A short
    clip, a moving player or someone standing in the middle is left alone.
    """
    available = sum(cam is not None for cam in cameras)
    if available < 3 * fps:
        return 0
    candidates = []
    for k, (frame, cam) in enumerate(zip(frames, cameras, strict=True)):
        if cam is None or not len(frame):
            continue
        xy = np.asarray(frame)[:, :2]
        corner = (np.abs(xy[:, 0]) > 9.5) & (np.abs(xy[:, 1]) > 3.65)
        try:
            stand = np.abs(cam.at_height(project(cam.H, xy), 1.50))
        except np.linalg.LinAlgError:
            # At stand height the plane passes through the camera centre.
            post = False
        else:
            post = (stand[:, 0] < 1.0) & (stand[:, 1] > 5.0) & (stand[:, 1] < 6.7)
        candidates.extend((k, int(i), xy[i]) for i in np.flatnonzero(post | corner))
    if len(candidates) < 0.7 * available:
        return 0
    xy = np.array([p for _, _, p in candidates])
    tree = cKDTree(xy)
    remaining = np.ones(len(xy), bool)
    count = tree.query_ball_point(xy, 0.38, return_length=True)
    for i in np.argsort(-count):
        if count[i] < 0.7 * available:
            break
        if not remaining[i]:
            continue
        group = tree.query_ball_point(xy[i], 0.38)
        supported = {candidates[j][0] for j in group if remaining[j]}
        if len(supported) >= 0.7 * available and max(supported) - min(
            supported
        ) >= 0.80 * (available - 1):
            centre = np.median(xy[group], axis=0)
            remaining[tree.query_ball_point(centre, 0.52)] = False
    removed = {}
    for j in np.flatnonzero(~remaining):
        k, i, _ = candidates[j]
        removed.setdefault(k, set()).add(i)
    for k, indices in removed.items():
        frames[k] = [p for i, p in enumerate(frames[k]) if i not in indices]
    return int((~remaining).sum())


def observations(cam, people, frame, *, single=False):
    if not len(people):
        return []
    feet = people[:, :2].copy()
    feet[:, 1] += 0.49 * people[:, 3]
    xy = cam.floor(feet)
    head = project(cam.P, np.c_[xy, np.full(len(xy), 1.85)])
    height = np.linalg.norm(head - feet, axis=1)
    result = []
    for pos, (x, y, w, h, conf), expect in zip(xy, people, height, strict=True):
        if not (
            abs(pos[0]) < 13.75
            and abs(pos[1]) < 4.96
            and 0.34 * expect < h < 1.46 * expect
        ):
            continue
        if y + 0.5 * h >= frame.shape[0] - 3 and h < 0.72 * expect:
            continue
        if w < 0.09 * h or (conf < 0.26 and abs(pos[0]) > 8.9):
            continue
        if any(
            pos[0] * p[0] > 0 and np.linalg.norm(pos - p[:2]) < 0.47 for p in result
        ):
            continue
        region = frame[
            max(0, int(y - 0.24 * h)) : int(y),
            max(0, int(x - 0.26 * w)) : int(x + 0.26 * w),
        ]
        if not region.size:
            continue
        color = np.median(region.reshape(-1, 3), axis=0) / 255.0
        measurement = np.r_[pos, conf, color]
        if single:
            measurement = np.append(measurement, h / expect)
        result.append(measurement)
    return result


def fuse(groups):
    """Keep broad coverage with one or two active cameras."""
    groups = list(groups)
    if len(groups) == 1 and len(groups[0]):
        return np.asarray(groups[0])
    if sum(bool(len(g)) for g in groups) >= 3:
        return combine(groups)
    return pairwise_fusion(groups)


def pairwise_fusion(groups):
    combined = []
    for group in groups:
        if not len(group):
            continue
        if not combined:
            combined = list(group)
            continue
        cost = np.linalg.norm(
            np.array(combined)[:, None, :2] - np.array(group)[None, :, :2], axis=2
        )
        # A nearby opponent must neither merge with nor suppress a candidate.
        sides = np.outer(np.array(combined)[:, 0], np.array(group)[:, 0])
        cost[sides <= 0] = 1e6
        taken = set()
        for i, j in zip(*linear_sum_assignment(cost), strict=True):
            if cost[i, j] < 1.05:
                a, b = combined[i], group[j]
                combined[i] = np.r_[
                    np.average([a[:2], b[:2]], axis=0, weights=[a[2], b[2]]),
                    max(a[2], b[2]),
                    (a[3:] + b[3:]) / 2,
                ]
                taken.add(j)
        combined += [
            p for i, p in enumerate(group) if i not in taken and min(cost[:, i]) > 0.65
        ]
    return np.array(combined).reshape(-1, 6)


def _max_frame_step(fps):
    """Largest frame difference still eligible for interpolation."""
    return max(2, round(fps * 0.45))


def _contenders(cost, pts, out, velocity, last, k, fps):
    """Resolve close bids using recent positions, without relaxing travel gates."""
    active = np.where(last[:, None] >= 0, cost, np.inf)
    tied = (active < _MISS_COST) & (active <= active.min(axis=0) + 0.20)
    columns = np.flatnonzero(tied.sum(axis=0) > 1)
    if not len(columns):
        return {}

    times = np.arange(max(0, k - int(fps / 4)), k)
    contests = {}
    for j in columns:
        rows = np.flatnonzero(tied[:, j])
        contests[j] = rows
        # A single displaced foot can pull the extrapolation onto a teammate.
        # Project the last quarter-second to the same instant and blend its
        # median with the original prediction only if both have enough history.
        recent = out[rows[:, None], times]
        if np.any(np.isfinite(recent[:, :, 0]).sum(axis=1) < 3):
            continue
        predicted = recent + velocity[rows, None] * ((k - times) / fps)[None, :, None]
        robust = np.nanmedian(predicted, axis=1)
        latest = out[rows, last[rows]] + velocity[rows] * (k - last[rows, None]) / fps
        point = pts[j, :2]
        cost[rows, j] += 0.5 * (
            np.linalg.norm(robust - point, axis=1)
            - np.linalg.norm(latest - point, axis=1)
        )
    return contests


def _track_half(frames, side, fps, *, check_travel=True):
    n = len(frames)
    max_step = _max_frame_step(fps)
    out = np.full((6, n, 2), np.nan)
    sizes = np.full((6, n), np.nan)
    color = np.zeros((6, 3))
    last = np.full(6, -1, dtype=int)
    velocity = np.zeros((6, 2))
    contested = [[] for _ in range(6)]
    for k, frame in enumerate(frames):
        # No side information exactly on the centre line. A short gap can
        # be interpolated from surrounding measurements in the same camp.
        pts = frame[frame[:, 0] * side > 0]
        if not len(pts):
            continue
        # Beyond the interpolation horizon the slot is available again.
        # Its next assignment starts a new segment with fresh appearance.
        expired = (last >= 0) & (k - last > max_step)
        last[expired] = -1
        velocity[expired] = 0
        cost = np.zeros((6, len(pts)))
        quality = (
            pts[:, 2] - 0.36 * (abs(pts[:, 0]) > 9.2) - 0.15 * (abs(pts[:, 1]) > 4.5)
        )
        for i, t in enumerate(last):
            if t < 0:
                cost[i] = 2.2 - quality + 0.015 * i
                continue
            dt = (k - t) / fps
            guess = out[i, t] + velocity[i] * min(0.26, dt)
            gap = np.linalg.norm(pts[:, :2] - guess, axis=1)
            diff = np.linalg.norm(pts[:, 3:6] - color[i], axis=1)
            cost[i] = gap + 0.66 * diff + 0.32 * (1 - quality) + min(dt * 0.18, 1)
            reach = min(5.0, 0.66 + 6.6 * dt)
            invalid = gap > reach
            if check_travel and k - t >= 3:
                # Extrapolation can otherwise add a whole second travel
                # allowance to a noisy velocity just before an occlusion.
                invalid |= np.linalg.norm(pts[:, :2] - out[i, t], axis=1) > reach
            cost[i, invalid] = 100
        contests = _contenders(cost, pts, out, velocity, last, k, fps)
        _, assigned = linear_sum_assignment(np.c_[cost, np.full((6, 6), _MISS_COST)])
        for i, j in enumerate(assigned):
            if j >= len(pts):
                continue
            if j in contests and i in contests[j]:
                lost = [r for r in contests[j] if assigned[r] >= len(pts)]
                if lost:
                    # The frame and local detection index identify this bid
                    # independently of the team's eventual opening order.
                    for row in (i, *lost):
                        contested[row].append([k, int(j)])
            p = pts[j]
            if last[i] >= 0:
                d = (p[:2] - out[i, last[i]]) * fps / (k - last[i])
                velocity[i] = 0.65 * velocity[i] + 0.35 * np.clip(d, -4.5, 4.5)
                color[i] = 0.82 * color[i] + 0.18 * p[3:6]
            else:
                color[i] = p[3:6]
            last[i] = k
            out[i, k] = p[:2]
            if len(p) == 7:
                sizes[i, k] = p[6]
    return out, sizes, contested


def segments(path):
    """Return [start, stop) runs of visible or interpolated positions.

    A slot can represent different players in different runs.
    """
    spans = []
    start = None
    for k, point in enumerate(path):
        if point is None:
            if start is not None:
                spans.append([start, k])
                start = None
        elif start is None:
            start = k
    if start is not None:
        spans.append([start, len(path)])
    return spans


def _airborne(coords, sizes, center, fps, calibrated):
    """Flag complete jump arcs supported by both foot motion and body scale.

    At height z, projecting feet onto the floor magnifies their distance from
    the camera by H / (H - z). An upright player's apparent size relative to
    their projected position increases too, unlike a run away from the camera.
    """
    height = center[2]
    distance = np.linalg.norm(coords - center[:2], axis=1)
    # Bridge isolated missed detections only for the shape test. A lost
    # calibration stays a break, and no interpolated sample becomes a detection.
    seen = np.isfinite(sizes)
    gaps = np.flatnonzero(seen[:-2] & ~seen[1:-1] & seen[2:] & calibrated[1:-1]) + 1
    if len(gaps):
        sizes = sizes.copy()
        for values in (distance, sizes):
            values[gaps] = (values[gaps - 1] + values[gaps + 1]) / 2
    _, edges = find_peaks(distance, prominence=0.3, wlen=2 * round(fps / 2) + 1)
    for a, b in zip(edges["left_bases"], edges["right_bases"], strict=True):
        radius = distance[a : b + 1]
        # If both slopes continue past the search window, neither endpoint
        # provides evidence of ground contact. A gradual turn can look ballistic.
        if (
            a > 0
            and b + 1 < len(distance)
            and distance[a - 1] < distance[a]
            and distance[b + 1] < distance[b]
        ):
            continue
        if (
            b - a <= _max_frame_step(fps)
            or not np.isfinite(sizes[a : b + 1]).all()
            or radius.min() < 1
        ):
            continue
        # Compare the measured ray with a straight path between ground contacts.
        base = np.linspace(distance[a], distance[b], b - a + 1)
        lift = height * (1 - base / radius)
        # A weighted centre locates the apex between frames, even at 12 fps.
        t = np.arange(len(lift)) / fps
        if lift.max() < 0.25:
            continue
        t -= np.average(t, weights=lift.clip(min=0))
        apex = np.median((lift + 4.905 * t**2)[lift > 0.1])
        if not 0.25 <= apex <= 1.15:
            continue
        arc = np.maximum(0, apex - 4.905 * t**2)
        if np.percentile(np.abs(lift - arc), 90) > 0.25 * apex:
            continue
        ground = np.linspace(sizes[a], sizes[b], len(t))
        growth = sizes[a : b + 1] / ground - 1
        if np.median(growth[arc >= 0.6 * apex]) >= 0.4 * apex / height:
            yield [int(a + 1), int(b)]


def track(frames, fps, *, check_travel=True, single_view=None, spatial_teams=None):
    halves = [
        _track_half(frames, side, fps, check_travel=check_travel) for side in (-1, 1)
    ]
    raw, sizes, conflicts = zip(*halves, strict=True)
    raw, sizes = np.concatenate(raw), np.concatenate(sizes)
    contested = conflicts[0] + conflicts[1]
    center = None
    if single_view is not None and fps >= 12:
        # Registration by homography preserves the optical centre during a pan.
        calibrated = np.array([cam is not None and not cam.weak for cam in single_view])
        camera = next(
            (cam for cam in single_view if cam is not None and not cam.weak), None
        )
        if camera is not None:
            center = camera.center
    max_step = _max_frame_step(fps)
    output = []
    for i, coords in enumerate(raw):
        gaps = []
        if center is not None and center[2] > 1.5:
            gaps = list(_airborne(coords, sizes[i], center, fps, calibrated))
            for a, b in gaps:
                coords[a:b] = np.nan
        pts = [None] * len(frames)
        good = np.flatnonzero(np.isfinite(coords[:, 0]))
        for part in np.split(good, np.where(np.diff(good) > max_step)[0] + 1):
            if len(part) < max(2, int(0.15 * fps)):
                continue
            times = np.arange(part[0], part[-1] + 1)
            filled = np.array([np.interp(times, part, v[part]) for v in coords.T]).T
            smooth = gaussian_filter1d(filled, 0.15 * fps, axis=0, mode="nearest")
            for k, xy in zip(times, smooth, strict=True):
                pts[k] = [*xy.round(3).tolist(), int(np.isfinite(coords[k, 0]))]
        output.append(
            {
                "id": "AB"[i // 6] + str(i % 6 + 1),
                "path": pts,
                "segments": segments(pts),
            }
        )
        if gaps:
            output[-1]["airborne"] = gaps
        if contested[i]:
            output[-1]["contested"] = contested[i]
    return [
        player
        for team in (output[:6], output[6:])
        for player in opening_order(team, fps, spatial_teams=spatial_teams)
    ]
