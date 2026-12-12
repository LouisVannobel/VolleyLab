"""Local RTMPose inference on detected people and multiview joint reconstruction."""

import math
from itertools import combinations
from statistics import median

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .detect import Detector, create_session
from .geometry import Camera, project, triangulate
from .model import POSE, POSE_SHA256, verify
from .review import review_portions
from .video import open_video

# COCO body keypoints 5–16. Facial landmarks are not retained.
JOINTS = [
    part + side
    for part in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
    for side in ("Left", "Right")
]
TORSO = (0, 1, 6, 7)  # Shoulders and hips in JOINTS.
WIDTH, HEIGHT = 192, 256
FRAME_WIDTH, FRAME_HEIGHT = 1280, 720  # Working video after transcoding.
MIN_SCORE = 0.45
MIN_Z, MAX_Z = -0.08, 3.8  # Joint height in metres.
LIMBS = ((0, 2, 4), (1, 3, 5), (6, 8, 10), (7, 9, 11))


def _can_triangulate(data):
    return (
        len(data["views"]) > 1
        and not data.get("imageOnly")
        and not data.get("syncWarnings")
        and not data.get("orientation", {}).get("uncertain")
    )


def _valid_point(q, spatial):
    if q is None:
        return True
    if not (
        isinstance(q, list)
        and len(q) == 3
        and all(type(x) in (float, int) and math.isfinite(x) for x in q)
    ):
        return False
    if spatial:
        return MIN_Z <= q[2] <= MAX_Z
    # Rounding can put a point on the edge. RTMPose scores can exceed 1.
    return 0 <= q[0] <= FRAME_WIDTH and 0 <= q[1] <= FRAME_HEIGHT and q[2] >= MIN_SCORE


def has_observations(views):
    return any(any(path) for view in views for path in view.values())


def _supported_limbs(points, sources):
    """The same two cameras must see all reported joints along each limb."""
    for limb in LIMBS:
        visible = tuple(j for j in limb if points[j])
        if not visible:
            continue
        if visible != limb[: len(visible)]:
            return False
        if sum(all(row[j] for j in visible) for row in sources) < 2:
            return False
    return True


def valid_poses(poses, data):
    """Discard a broken sidecar without preventing playback of the original match."""
    players = {p["id"]: p["path"] for p in data["players"]}

    def valid_tracks(tracks, spatial=False):
        if not isinstance(tracks, dict) or tracks.keys() != players.keys():
            return False
        for key, path in tracks.items():
            if not isinstance(path, list) or len(path) != data["n"]:
                return False
            for k, points in enumerate(path):
                if points is None:
                    continue
                feet = players[key][k]
                if not (
                    feet
                    and feet[2] == 1
                    and isinstance(points, list)
                    and len(points) == len(JOINTS)
                    and all(_valid_point(q, spatial) for q in points)
                    and sum(points[j] is not None for j in TORSO) >= 3
                ):
                    return False
                if spatial:
                    sources = [
                        t[key][k]
                        for v, t in zip(data["views"], poses["views"], strict=True)
                        if not v.get("weak")
                        and v["matrices"][k] is not None
                        and t[key][k]
                    ]
                    if not _supported_limbs(points, sources):
                        return False
        return True

    return (
        isinstance(poses, dict)
        and poses.get("joints") == JOINTS
        and isinstance(poses.get("views"), list)
        and len(poses["views"]) == len(data["views"])
        and all(map(valid_tracks, poses["views"]))
        and has_observations(poses["views"])
        and (
            poses.get("space") == {}
            or (
                _can_triangulate(data)
                and valid_tracks(poses.get("space"), spatial=True)
            )
        )
    )


def match_boxes(players, frame, projection, boxes, *, image_only):
    """Match the projected feet to at most one detected person in the source image."""
    active = {p["id"]: q[:2] for p in players if (q := p["path"][frame]) and q[2] == 1}
    # Clipping the feet before rejecting detections in the detector's padding
    # would give them an artificial advantage at the bottom of the frame.
    boxes = boxes[
        np.isfinite(boxes).all(axis=1)
        & (boxes[:, :2] >= 0).all(axis=1)
        & (boxes[:, :2] < [FRAME_WIDTH, FRAME_HEIGHT]).all(axis=1)
        & (boxes[:, 2] > 0)
        & (boxes[:, 3] >= 32)
        & (boxes[:, 4] >= 0.32)
    ]
    if not active or not len(boxes):
        return {}
    targets = np.array(list(active.values()))
    if not image_only:
        if projection is None:
            return {}
        targets = project(np.asarray(projection)[:, [0, 1, 3]], targets)
    feet = boxes[:, :2].copy()
    feet[:, 1] = np.minimum(feet[:, 1] + boxes[:, 3] / 2, FRAME_HEIGHT - 1)
    distance = cdist(targets, feet) / boxes[:, 3]
    # A missing match is preferable to a spectator or a player in another row.
    valid = distance <= 0.24
    rows, cols = linear_sum_assignment(np.where(valid, distance, 100))
    ids = list(active)
    return {
        ids[i]: boxes[j, :4] for i, j in zip(rows, cols, strict=True) if valid[i, j]
    }


class PoseEstimator:
    def __init__(self):
        verify(POSE, POSE_SHA256)
        self.net = create_session(POSE)

    def estimate(self, image, boxes):
        if not boxes:
            return {}
        boxes_array = np.array(list(boxes.values()))
        centers = boxes_array[:, :2]
        scales = 1.25 * np.maximum(
            boxes_array[:, 2] / WIDTH, boxes_array[:, 3] / HEIGHT
        )
        origins = centers - scales[:, None] * [WIDTH / 2, HEIGHT / 2]
        crops = []
        for (x, y), scale in zip(origins, scales, strict=True):
            transform = np.array([[scale, 0, x], [0, scale, y]])
            crops.append(
                cv2.warpAffine(
                    image,
                    transform,
                    (WIDTH, HEIGHT),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                )
            )
        rgb = np.asarray(crops, dtype=np.float32)[..., ::-1]
        rgb -= [123.675, 116.28, 103.53]
        rgb /= [58.395, 57.12, 57.375]
        x, y = self.net.run(
            None, {"input": np.ascontiguousarray(rgb.transpose(0, 3, 1, 2))}
        )
        scores = np.minimum(x.max(2), y.max(2))[:, 5:]
        xy = np.stack((x.argmax(2), y.argmax(2)), axis=2)[:, 5:] / 2
        xy = xy * scales[:, None, None] + origins[:, None, :]
        h, w = image.shape[:2]
        visible = (scores >= MIN_SCORE) & (xy >= 0).all(2) & (xy < [w, h]).all(2)
        result = {}
        for i, key in enumerate(boxes):
            torso = visible[i, TORSO]
            if torso.sum() < 3:
                continue
            center = xy[i, TORSO][torso].mean(axis=0)
            if np.linalg.norm(center - centers[i]) > 0.30 * boxes_array[i, 3]:
                continue
            result[key] = [
                [*xy[i, j].round(1).tolist(), round(float(scores[i, j]), 3)]
                if ok
                else None
                for j, ok in enumerate(visible[i])
            ]
        return distinct_people(result)


def distinct_people(poses):
    """Overlapping crops can lock onto the same person even after box assignment."""
    ambiguous = set()
    for (a, left), (b, right) in combinations(poses.items(), 2):
        distances = [
            math.dist(p[:2], q[:2]) for p, q in zip(left, right, strict=True) if p and q
        ]
        if len(distances) >= 6 and median(distances) < 5:
            ambiguous.update((a, b))
    return {key: points for key, points in poses.items() if key not in ambiguous}


def reconstruct(observations, feet):
    if len(observations) < 2:
        return None
    joints = []
    for j in range(len(JOINTS)):
        pairs = [(cam, points[j][:2]) for cam, points in observations if points[j]]
        xyz = triangulate(pairs, max_error=6, min_angle=25) if len(pairs) >= 2 else None
        if (
            xyz is None
            or not MIN_Z <= xyz[2] <= MAX_Z
            or np.linalg.norm(xyz[:2] - feet[:2]) > 1.55
        ):
            joints.append(None)
        else:
            joints.append(xyz.round(3).tolist())
    torso = [joints[j] for j in TORSO if joints[j]]
    if len(torso) < 3 or np.linalg.norm(np.mean(torso, axis=0)[:2] - feet[:2]) > 0.75:
        return None
    for a, b, lo, hi in (
        (0, 1, 0.10, 0.75),
        (6, 7, 0.08, 0.65),
        (0, 6, 0.22, 0.85),
        (1, 7, 0.22, 0.85),
    ):
        if joints[a] and joints[b] and not lo <= math.dist(joints[a], joints[b]) <= hi:
            return None
    # Three good triangulations need not come from the same pair of cameras.
    # Require two cameras to agree on the whole limb before reporting its angle.
    support = np.zeros((len(observations), len(joints)), dtype=bool)
    for i, (cam, points) in enumerate(observations):
        js = [j for j, q in enumerate(joints) if q and points[j]]
        if js:
            uv = project(cam.P, [joints[j] for j in js])
            error = uv - [points[j][:2] for j in js]
            support[i, js] = np.linalg.norm(error, axis=1) <= 6.05
    for a, b, c in LIMBS:
        limit = 0.6 if a < 6 else 0.8
        if (
            not joints[a]
            or not joints[b]
            or not 0.10 <= math.dist(joints[a], joints[b]) <= limit
            or np.count_nonzero(support[:, a] & support[:, b]) < 2
        ):
            joints[b] = joints[c] = None
        elif joints[c] and (
            not 0.10 <= math.dist(joints[b], joints[c]) <= limit
            or np.count_nonzero(support[:, a] & support[:, b] & support[:, c]) < 2
        ):
            joints[c] = None
    return joints


def filter_lengths(path):
    """A limb's measured length should be stable within one continuous track."""
    for a, b, c in LIMBS:
        for u, v in ((a, b), (b, c)):
            lengths = [
                (row, math.dist(row[u], row[v]))
                for row in path
                if row and row[u] and row[v]
            ]
            if len(lengths) < 6:
                continue
            typical = np.median([length for _, length in lengths])
            for row, length in lengths:
                if abs(length - typical) > 0.30 * typical:
                    row[v] = row[c] = None


def reject_spikes(path, fps):
    """Ignore isolated torso jumps with an immediate return to the same place."""
    limit = max(0.35, 10 / fps)
    for k in range(1, len(path) - 1):
        a, b, c = path[k - 1 : k + 2]
        if not (a and b and c):
            continue
        for j in TORSO:
            if not (a[j] and b[j] and c[j]):
                continue
            if (
                math.dist(a[j], c[j]) < limit
                and min(math.dist(a[j], b[j]), math.dist(b[j], c[j])) > limit
            ):
                path[k] = None
                break


def triangulate_tracks(data, views, callback):
    space = {p["id"]: [None] * data["n"] for p in data["players"]}
    for k in range(data["n"]):
        cameras = []
        for v, tracks in zip(data["views"], views, strict=True):
            if (P := v["matrices"][k]) is not None and not v.get("weak"):
                matrix = np.asarray(P)
                cameras.append((Camera(matrix[:, [0, 1, 3]], matrix, 0, False), tracks))
        for p in data["players"]:
            key = p["id"]
            observations = [(cam, t[key][k]) for cam, t in cameras if t[key][k]]
            if len(observations) >= 2:
                space[key][k] = reconstruct(observations, p["path"][k])
        callback((k + 1) / data["n"])
    for p in data["players"]:
        track = space[p["id"]]
        for start, end in review_portions(p, data.get("identityChecks", [])):
            segment = track[start:end]
            reject_spikes(segment, data["fps"])
            filter_lengths(segment)
            track[start:end] = segment
    # An empty mapping makes the replay open in video mode when only 2D is usable.
    return space if any(map(any, space.values())) else {}


def analyze_poses(data, folder, callback):
    pose = PoseEstimator()
    detector = Detector()
    views = []
    multi = _can_triangulate(data)
    weight = 0.8 if multi else 1.0
    n = data["n"]
    for i, view in enumerate(data["views"]):
        tracks = {p["id"]: [None] * n for p in data["players"]}
        with open_video(folder / (view["key"] + ".mp4")) as clip:
            for k, frame in enumerate(clip.frames(view["start"], n, data["fps"])):
                if frame is not None:
                    people, _ = detector(frame)
                    boxes = match_boxes(
                        data["players"],
                        k,
                        view["matrices"][k],
                        people,
                        image_only=data.get("imageOnly", False),
                    )
                    for key, points in pose.estimate(frame, boxes).items():
                        tracks[key][k] = points
                callback(weight * (i * n + k + 1) / (n * len(data["views"])))
        views.append(tracks)
    space = (
        triangulate_tracks(data, views, lambda v: callback(weight + (1 - weight) * v))
        if multi
        else {}
    )
    return {"model": "RTMPose-s", "joints": JOINTS, "views": views, "space": space}
