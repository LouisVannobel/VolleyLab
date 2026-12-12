"""Image observations, short tracks and physically constrained arcs."""

import itertools
from collections import deque

import cv2
import numpy as np

from .geometry import project, triangulate


def candidates(boxes, frame, previous, motion):
    h, w = frame.shape[:2]
    choices = [
        [float(x), float(y), min(1.0, 0.35 + float(q))]
        for x, y, a, b, q in boxes
        if 0.003 < max(a, b) / w < 0.045 and 0.36 < a / b < 2.8
    ]
    if previous is None or motion is None:
        return choices
    # Yellow panels in motion also give a signal when the general detector misses the ball.
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (18, 82, 125), (39, 255, 255))
    last = cv2.warpPerspective(
        previous, motion, (w, h), borderMode=cv2.BORDER_REPLICATE
    )
    moving = cv2.absdiff(frame, last).max(axis=2)
    mask[moving < 38] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((4, 4), np.uint8))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    for (_, _, a, b, n), (cx, cy) in zip(stats[1:], centers[1:], strict=True):
        if not (
            8 < n < 500 and 3 <= max(a, b) < 35 and min(a, b) >= 2 and 0.24 < a / b < 4
        ):
            continue
        if not (8 < cx < w - 8 and 8 < cy < h * 0.92):
            continue
        radius = max(6, int(0.8 * max(a, b)))
        patch = hsv[
            max(0, int(cy) - radius) : int(cy) + radius,
            max(0, int(cx) - radius) : int(cx) + radius,
        ]
        blue = np.mean(
            (patch[:, :, 0] > 99) & (patch[:, :, 0] < 147) & (patch[:, :, 1] > 65)
        )
        score = min(0.78, 0.15 + min(0.3, n / 200) + min(0.33, blue * 2))
        if not any(abs(cx - p[0]) + abs(cy - p[1]) < 10 for p in choices):
            choices.append([float(cx), float(cy), float(score)])
    return sorted(choices, key=lambda p: -p[2])[:12]


def select_path(
    frames,
    transforms,
    fps,
    *,
    cost=0.43,
    min_speed=34,
    max_speed=2600,
    velocity_scale=670.0,
    min_reward=1.6,
):
    states = []
    result = [None] * len(frames)
    history = max(2, round(fps * 0.16))
    for k, (options, transform) in enumerate(zip(frames, transforms, strict=True)):
        if transform is None:
            _backtrack(states, result, min_reward, k - len(states))
            states.clear()
            continue
        current = []
        if not options:
            states.append(current)
            continue
        xy = project(np.linalg.inv(transform), np.array(options)[:, :2])
        recent = states[-history:]
        for option, p in zip(options, xy, strict=True):
            base = option[2] - cost
            best = {
                "point": p,
                "reward": base,
                "velocity": None,
                "prev": None,
                "k": k,
                "option": option,
            }
            for batch in recent:
                for previous in batch:
                    step = k - previous["k"]
                    dt = step / fps
                    v = (p - previous["point"]) / dt
                    speed = np.linalg.norm(v)
                    if speed > max_speed:
                        continue
                    evidence = base
                    if speed < min_speed and option[2] < 0.76:
                        # A missed apex can nearly cancel the vertical displacement.
                        # Only bridge a confirmed rise to a mostly downward step.
                        # Give this step no confidence credit so it cannot win alone.
                        if not (
                            step > 1
                            and previous["reward"] >= min_reward
                            and previous["velocity"] is not None
                            and previous["velocity"][1] < -min_speed
                            and v[1] > abs(v[0])
                        ):
                            continue
                        evidence = -cost
                    penalty = (
                        0
                        if previous["velocity"] is None
                        else min(
                            1.05,
                            np.linalg.norm(v - previous["velocity"]) / velocity_scale,
                        )
                    )
                    value = (
                        previous["reward"]
                        + evidence
                        + 0.42
                        - penalty
                        - 0.25 * (step - 1)
                    )
                    if value > best["reward"]:
                        best.update(reward=value, velocity=v, prev=previous)
            current.append(best)
        states.append(current)
    _backtrack(states, result, min_reward, len(frames) - len(states))
    # A weak detection between gaps can join two unrelated objects. A genuine
    # apex can reverse direction, but should not require a detour at this speed.
    for (a, p), (b, q), (c, r) in track_windows(result, transforms, 3, 2 * history):
        if not (1 < b - a <= history and 1 < c - b <= history and result[b][2] < 0.76):
            continue
        u, v = q - p, r - q
        if np.linalg.norm(r - p) >= min(np.linalg.norm(u), np.linalg.norm(v)):
            continue
        if np.linalg.norm(u * fps / (b - a) - v * fps / (c - b)) > max_speed:
            result[b] = None
    return result


def _backtrack(states, result, min_reward, offset):
    end = len(states)
    while end > 0:
        item = max(
            (s for row in states[:end] for s in row),
            key=lambda s: s["reward"],
            default=None,
        )
        if item is None or item["reward"] < min_reward:
            break
        while item is not None:
            result[item["k"]] = item["option"]
            end = item["k"] - offset
            item = item["prev"]


def track_windows(path, transforms, size, span):
    """Allow missing detections, but never mix observations across a failed alignment."""
    track = deque(maxlen=size)
    for k, (point, transform) in enumerate(zip(path, transforms, strict=True)):
        if transform is None:
            track.clear()
        elif point is not None:
            xy = project(np.linalg.inv(transform), point[:2])[0]
            track.append((k, xy))
            if len(track) == size and k - track[0][0] <= span:
                yield list(track)


def multi_ball(cameras, paths):
    """Require each camera and pixel track to cover the same timeline, gaps included."""
    views = [
        zip(cams, path, strict=True) for cams, path in zip(cameras, paths, strict=True)
    ]
    result = []
    for frame in zip(*views, strict=True):
        obs = [(cam, point[:2]) for cam, point in frame if point and cam is not None]
        p = triangulate(obs) if len(obs) >= 2 else None
        result.append([*p.round(3).tolist(), "multi"] if p is not None else None)
    return result


def arc(a, b, t):
    """Gravity model joining two approximate impact positions, without air drag."""
    t0, x0, y0, z0 = a
    t1, x1, y1, z1 = b
    u = (t - t0) / (t1 - t0)
    return [
        x0 + (x1 - x0) * u,
        y0 + (y1 - y0) * u,
        z0 + (z1 - z0) * u + 4.905 * (t - t0) * (t1 - t),
    ]


def interpolate_impacts(keys, n, fps):
    result = [None] * n
    for a, b in itertools.pairwise(keys):
        for k in range(
            max(0, int(np.ceil(a[0] * fps - 1e-6))),
            min(n, int(np.floor(b[0] * fps + 1e-6)) + 1),
        ):
            point = arc(a, b, k / fps)
            result[k] = [*np.round(point, 3).tolist(), "model"]
    return result
