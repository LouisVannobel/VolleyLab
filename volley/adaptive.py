"""Fallback ball detectors for 1280×720 footage at 24 fps."""

import cv2
import numpy as np

from .ball import select_path
from .ball_motion import motion_path
from .ball_support import supplement, top_crossing
from .flight import fit_view
from .foot_filter import ground_targets, reject_shoes
from .video import open_video


def signal(frame):
    b, g, r = cv2.split(frame)
    yellow = cv2.subtract(cv2.min(g, r), b)
    return cv2.subtract(yellow, cv2.convertScaleAbs(cv2.absdiff(r, g), alpha=0.35))


def local_maxima(z):
    peaks = (z == cv2.dilate(z, np.ones((25, 25), np.uint8))) & (z >= 8)
    iy, ix = np.nonzero(peaks)
    options = []
    for j in np.argsort(z[iy, ix])[::-1][:100]:
        x, y = int(ix[j]), int(iy[j])
        if not (4 < x < z.shape[1] - 4 and 4 < y < z.shape[0] - 4):
            continue
        if any(abs(x - u) + abs(y - v) < 14 for u, v, _ in options):
            continue
        options.append([x, y, int(z[y, x])])
        if len(options) >= 12:
            break
    return options


def _aligned(video, view, fps, *, motion=False, wanted=None):
    """Stream registered neighbours at ±2 frames. Skip unused images for sparse requests."""
    mats = [np.array(m)[:, :3] if m is not None else None for m in view["matrices"]]
    ref = np.linalg.inv(next((m for m in mats if m is not None), np.eye(3)))
    n = len(mats)
    needed = None if wanted is None else {k + d for k in wanted for d in (-2, 0, 2)}
    stop = n if wanted is None else max(wanted, default=-1) + 1
    history = {}
    down = np.diag([0.5, 0.5, 1.0])
    up = np.diag([2.0, 2.0, 1.0])
    with open_video(video) as clip:
        frames = clip.frames(view["start"], n, fps, needed=needed)
        for k, m in enumerate(mats[:stop]):
            for j in range(0 if k == 0 else k + 2, min(k + 3, n)):
                frame = next(frames)
                if needed is not None and j not in needed:
                    continue
                if frame is None:
                    raise ValueError(f"{video} frame {j} unavailable")
                history[j] = (
                    cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
                    if motion
                    else signal(frame)
                )
            history.pop(k - 3, None)
            if wanted is not None and k not in wanted:
                yield None, [], None
                continue
            near = []
            if m is not None:
                for t in (k - 2, k + 2):
                    if not (0 <= t < n) or mats[t] is None:
                        continue
                    warp = m @ np.linalg.inv(mats[t])
                    near.append(
                        cv2.warpPerspective(
                            history[t],
                            down @ warp @ up if motion else warp,
                            (640, 360) if motion else (1280, 720),
                            borderMode=cv2.BORDER_REPLICATE,
                        )
                    )
            yield history[k], near, m @ ref if m is not None else None


def peaks(video, view, fps=24):
    choices, levels, transforms = [], [], []
    for current, near, transform in _aligned(video, view, fps):
        transforms.append(transform)
        if not near:
            choices.append([])
            levels.append(0)
            continue
        delta = cv2.subtract(current, np.maximum.reduce(near))
        z = cv2.subtract(
            cv2.boxFilter(delta, -1, (9, 9)),
            cv2.convertScaleAbs(cv2.boxFilter(current, -1, (51, 51)), alpha=0.45),
        )
        choices.append(local_maxima(z))
        levels.append(int(z.max()))
    scale = float(np.percentile(levels, 90))
    return (
        scale,
        transforms,
        [
            [
                [x, y, min(0.99, s / (0.92 * scale))]
                for x, y, s in frame
                if scale > 0 and s >= 0.21 * scale
            ]
            for frame in choices
        ],
    )


def filter_tracks(path, fps=24):
    """Reject weak segments and short false returns between two edge crossings."""
    result = path.copy()
    indices = np.flatnonzero([p is not None for p in path])
    exit_frame = None
    for seg in np.split(indices, np.where(np.diff(indices) > 2)[0] + 1):
        if not len(seg):
            continue
        peak = max(path[i][2] for i in seg)
        if peak < 0.45:
            for i in seg:
                result[i] = None
            continue

        # A toss can leave the frame. Only suppress a brief, low-confidence
        # interior track if a descent through the same edge confirms the gap.
        if exit_frame is not None:
            if seg[0] - exit_frame > 2 * fps:
                exit_frame = None
            elif top_crossing(path, seg, fps):
                gap = slice(exit_frame + 1, seg[0])
                result[gap] = [None] * (gap.stop - gap.start)
                exit_frame = None
            elif (
                peak >= 0.65
                or seg[-1] - seg[0] + 1 > fps / 3
                or min(path[i][1] for i in seg) <= 72
            ):
                exit_frame = None
        if top_crossing(path, seg[::-1], fps):
            exit_frame = seg[-1]
    return result


def adaptive_path(video, view, fps=24, *, evidence=None):
    scale, transforms, choices = peaks(video, view, fps)
    if evidence is not None:
        evidence["colours"] = choices
    raw = select_path(
        choices,
        transforms,
        fps,
        cost=0.38,
        min_speed=140,
        max_speed=3400,
        velocity_scale=1050,
        min_reward=2.1,
    )
    return scale, raw, filter_tracks(raw, fps)


def support(path, matrices):
    """Count moving, coherent triples after removing camera motion at 24 fps."""
    xy = np.full((len(path), 2), np.nan)
    ref = None
    for k, (p, matrix) in enumerate(zip(path, matrices, strict=True)):
        if not p or matrix is None:
            continue
        m = np.asarray(matrix)[:, :3]
        if ref is None:
            ref = m
        v = ref @ np.linalg.solve(m, [p[0], p[1], 1])
        if abs(v[2]) > 1e-8:
            xy[k] = v[:2] / v[2]
    step = np.diff(xy, axis=0)
    speed = np.linalg.norm(step, axis=1)
    change = np.linalg.norm(np.diff(step, axis=0), axis=1)
    return int(
        np.count_nonzero(
            (change < 20)
            & (speed[1:] + speed[:-1] > 12)
            & (speed[1:] < 142)
            & (speed[:-1] < 142)
        )
    )


def _follows_jerseys(view, players):
    """Test for persistent overlap, allowing brief passes in front of a player."""
    overlaps = 0
    for k, point in enumerate(view["ball"]):
        if not point:
            continue
        feet = ground_targets(view, players, k)
        if len(feet):
            x, y, height = feet.T
            torso = y - 0.65 * height
            overlaps += int(
                np.any(np.hypot(x - point[0], torso - point[1]) < 0.3 * height)
            )
    return 2 * overlaps > sum(map(bool, view["ball"]))


def select_detector(
    video, view, fps, *, candidate=None, players=None, targets=None, single=False
):
    """Try yellow motion, then independent flights on sparse or implausible tracks.

    Supplying a cached yellow candidate replays only the original two-way test.
    No manual marks, camera identifiers or cross-view references enter the choice.
    """

    def cleaned(path, method, max_gap=0.18):
        result = dict(view, ballDetector=method, ball=path.copy())
        if players is not None or targets is not None:
            reject_shoes(result, fps, players=players, targets=targets, max_gap=max_gap)
        return result

    n = len(view["ball"])
    recovered = []

    def compare_motion(track, moving=None, sparse_score=None):
        if candidate is not None or sum(m is not None for m in view["matrices"]) < 10:
            return track
        # A vertical toss can lack depth even with a good 2D track. Require
        # persistent torso overlap before overriding a well-supported path.
        suspect = (
            single
            and view.get("weak") is False
            and players is not None
            and _follows_jerseys(track, players)
            and not any(fit_view(track, fps)[0])
        )
        if sparse_score is None and not suspect:
            return track
        if moving is None:
            moving = motion_path(
                _aligned(video, view, fps, motion=True), fps, recovered=recovered
            )
        motion = cleaned(moving, "motion")
        motion["ballSearch"] = [i for i in recovered if motion["ball"][i]]
        if sparse_score is not None and support(
            motion["ball"], view["matrices"]
        ) >= max(8, 0.05 * n, 1.5 * sparse_score):
            return motion
        if (
            suspect
            and not _follows_jerseys(motion, players)
            and any(fit_view(motion, fps)[0])
        ):
            return motion
        return track

    standard = cleaned(view["ball"], "standard")
    if fps != 24 or n < 24:
        return standard
    best = standard
    try:
        if sum(map(bool, standard["ball"])) >= 0.75 * n:
            return compare_motion(standard)
        evidence = {}
        if candidate is None and single:
            level, _, path = adaptive_path(video, view, fps, evidence=evidence)
        elif candidate is None:
            level, _, path = adaptive_path(video, view, fps)
        else:
            level, path = candidate
        yellow = cleaned(path, "adaptive")
        baseline = support(standard["ball"], view["matrices"])
        score = support(yellow["ball"], view["matrices"])
        can_pair = (
            single
            and candidate is None
            and level >= 24
            and score >= 4
            and baseline < 0.20 * n
            and sum(map(bool, yellow["ball"])) < 0.65 * n
        )
        if level >= 24 and score >= max(8, 1.25 * baseline):
            best = yellow
        moving = None
        if can_pair:
            moving = motion_path(
                _aligned(video, view, fps, motion=True),
                fps,
                recovered=recovered,
                evidence=evidence,
            )
            base = cleaned(path, "adaptive", max_gap=0.10)
            combined, extra = supplement(base["ball"], moving, **evidence)
            if extra:
                paired = cleaned(filter_tracks(combined, fps), "adaptive", max_gap=0.10)
                paired["ballSearch"] = [k for k in extra if paired["ball"][k]]
                # The combined path must improve on the chosen detector.
                # Do not displace a stronger motion-only fallback when
                # the colour track could not qualify on its own.
                threshold = max(8, 1.25 * baseline, score + 1)
                if best is standard:
                    threshold = max(threshold, support(moving, view["matrices"]))
                if (
                    paired["ballSearch"]
                    and support(paired["ball"], view["matrices"]) >= threshold
                ):
                    paired["ballFusion"] = True
                    if base.get("rejectedNearFeet"):
                        paired["rejectedNearFeet"] = (
                            paired.get("rejectedNearFeet", 0) + base["rejectedNearFeet"]
                        )
                    return paired
        best_score = score if best is yellow else baseline
        sparse = best_score < max(8, 0.2 * n) and (
            best is standard or bool(yellow.get("rejectedNearFeet"))
        )
        return compare_motion(best, moving, best_score if sparse else None)
    except (ValueError, cv2.error, np.linalg.LinAlgError):
        return dict(best, ballFallbackUnavailable=True)
