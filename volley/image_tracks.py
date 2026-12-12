"""Screen-space tracking when camera calibration cannot be verified."""

from itertools import pairwise

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .adaptive import select_detector
from .ball import candidates, select_path
from .detect import features, warp
from .geometry import project
from .tracks import segments
from .video import open_video


def observations(boxes, frame):
    h, w = frame.shape[:2]
    people = []
    for x, y, a, b, q in boxes:
        if q < 0.32 or b < h * 0.043 or not (0 <= x < w and 0 <= y < h):
            continue
        yy = min(h - 1, y + b / 2)
        patch = frame[
            max(0, int(y - b * 0.26)) : int(y) + 1,
            max(0, int(x - a * 0.24)) : int(x + a * 0.24) + 1,
        ]
        color = patch.mean(axis=(0, 1))
        # Rank prominent, central detections first. No team or role inference.
        score = q * min(b, h * 0.38) ** 0.55 * (1 - 0.45 * abs(x / w - 0.5))
        people.append((score, np.array([x, yy]), float(b), color))
    return sorted(people, key=lambda x: -x[0])[:30]


def assign(previous, people, transform, fps):
    """Track only consecutive detections. Never bridge a cut or a missed frame."""
    pairs = {}
    if previous and people and transform is not None:
        slots = list(previous)
        predicted = project(transform, [previous[i][1] for i in slots])
        cost = np.full((len(slots), len(people)), 100.0)
        for r, slot in enumerate(slots):
            _, _, height, color = previous[slot]
            for j, (_, xy, b, tint) in enumerate(people):
                distance = np.linalg.norm(predicted[r] - xy) / max(45, height, b)
                size = abs(np.log(b / height))
                if distance < 0.28 + 3.2 / fps and size < 0.66:
                    cost[r, j] = (
                        distance + 0.23 * size + np.linalg.norm(tint - color) / 550
                    )
        rows, cols = linear_sum_assignment(cost)
        pairs = {
            slots[i]: int(j)
            for i, j in zip(rows, cols, strict=True)
            if cost[i, j] < 0.88
        }
    # Leave an explicit gap before reusing a slot for a new person.
    free = [i for i in range(12) if i not in previous]
    unused = [j for j in range(len(people)) if j not in pairs.values()]
    pairs.update(zip(free, unused, strict=False))
    return {i: people[j] for i, j in pairs.items()}


def analyze_image(path, src, name, n, fps, det, callback, quality, adaptive_ball):
    start = src.get("start", 0)
    paths = [[None] * n for _ in range(12)]
    feet = []
    previous, keypoints, last = None, None, {}
    frames, transforms, cuts = [], [], [0]
    with open_video(path) as clip:
        for k, frame in enumerate(clip.frames(start, n, fps)):
            if frame is None:
                raise ValueError("Lecture interrompue. Raccourcis la séquence.")
            current = features(frame)
            motion = warp(keypoints, current) if keypoints is not None else None
            if motion is None and previous is not None:
                # Close-ups and portrait footage can lack enough static features.
                a, b = [
                    cv2.resize(f, (96, 54), interpolation=cv2.INTER_AREA)
                    for f in (previous, frame)
                ]
                # Ignore black bars when judging the magnitude of the change.
                active = np.maximum(a, b).max(axis=2) > 16
                if not active.any() or cv2.absdiff(a, b)[active].mean() < 23:
                    motion = np.eye(3)
                else:
                    cuts.append(k)
            transform = np.eye(3) if motion is None else motion @ transforms[-1]
            transforms.append(transform / transform[2, 2])
            people, objects = det(frame, quality)
            last = assign(last, observations(people, frame), motion, fps)
            feet.append([[*xy, h] for _, xy, h, _ in last.values()])
            for slot, (_, xy, _, _) in last.items():
                paths[slot][k] = [*xy.round(2).tolist(), 1]
            frames.append(candidates(objects, frame, previous, motion))
            keypoints, previous = current, frame
            callback(0.9 * (k + 1) / n)
    ball, methods = [], set()
    recovered = []
    fusion = False
    cuts.append(n)
    unavailable = False
    for a, b in pairwise(cuts):
        # Image-to-image transforms are internal only, never export a 3D camera.
        shot = dict(
            start=start + a / fps,
            matrices=transforms[a:b],
            ball=select_path(frames[a:b], transforms[a:b], fps),
        )
        if adaptive_ball:
            shot = select_detector(path, shot, fps, targets=feet[a:b], single=True)
            fusion |= bool(shot.get("ballFusion"))
        ball.extend(shot["ball"])
        recovered.extend(a + k for k in shot.get("ballSearch", []))
        methods.add(shot.get("ballDetector", "standard"))
        unavailable |= bool(shot.get("ballFallbackUnavailable"))
        callback(0.90 + 0.1 * b / n)
    view = dict(
        key=src["key"],
        mediaFps=clip.rate,
        start=start,
        duration=round(clip.duration, 4),
        ref=src["ref"],
        points=[],
        coverage=0,
        error=None,
        weak=True,
        matrices=[None] * n,
        ball=ball,
        ballSearch=recovered,
        ballFusion=fusion,
        ballDetector="motion"
        if "motion" in methods
        else "adaptive"
        if "adaptive" in methods
        else "standard",
        ballFallbackUnavailable=unavailable,
    )
    players = [
        dict(id=f"P{i + 1}", path=p, segments=segments(p)) for i, p in enumerate(paths)
    ]
    return dict(
        name=name,
        n=n,
        fps=fps,
        imageOnly=True,
        imageSize=[1280, 720],
        views=[view],
        players=players,
        ball=[None] * n,
        events=[],
        net=None,
        engine=det.provider,
        notes="Suivi dans l’image uniquement. Les repères P1 à P12 indiquent des personnes visibles, y compris parfois des arbitres ou des spectateurs. Le mouvement de la caméra intervient dans le tracé. Les distances, vitesses et hauteurs réelles sont indisponibles.",
    )
