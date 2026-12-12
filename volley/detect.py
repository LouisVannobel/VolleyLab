"""Local object detection. YOLOX (OpenCV Zoo, Apache 2.0) via ONNX Runtime."""

import logging
import os
import tomllib
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as rt

from . import ROOT
from .model import MODEL, verify

logger = logging.getLogger(__name__)

# YOLOX emits one prediction per grid cell, from the finest scale to the coarsest.
INPUT_SIZE = 640
STRIDES = (8, 16, 32)
# COCO class index and minimum confidence, in (people, balls) output order.
CLASSES = ((0, 0.18), (32, 0.035))


def device_index(settings=ROOT / "work/settings.toml") -> int:
    override = os.getenv("VOLLEY_GPU")
    if override is not None:
        try:
            return int(override)
        except ValueError as exc:
            raise ValueError(
                "VOLLEY_GPU doit être un numéro de carte ou -1 pour le CPU."
            ) from exc
    if not settings.is_file():
        return 0
    with settings.open("rb") as stream:
        index = tomllib.load(stream).get("directml_device", 0)
    if type(index) is not int:
        raise ValueError("directml_device doit être un entier dans work/settings.toml.")
    return index


def create_session(model):
    options = rt.SessionOptions()
    options.intra_op_num_threads = 3
    options.enable_mem_pattern = False
    options.log_severity_level = 3
    providers = ["CPUExecutionProvider"]
    device = device_index()
    if device >= 0 and "DmlExecutionProvider" in rt.get_available_providers():
        providers.insert(0, ("DmlExecutionProvider", {"device_id": device}))
    try:
        return rt.InferenceSession(
            str(model), sess_options=options, providers=providers
        )
    except Exception:
        if len(providers) == 1:
            raise
        logger.warning(
            "DirectML device %s is unavailable, retrying on CPU",
            device,
            exc_info=True,
        )
        return rt.InferenceSession(
            str(model), sess_options=options, providers=["CPUExecutionProvider"]
        )


class Detector:
    def __init__(self):
        if not MODEL.is_file():
            raise FileNotFoundError(
                "Modèle absent. Exécute « uv run --locked python -m volley.model » dans le dossier du projet."
            )
        verify(MODEL)
        self.net = create_session(MODEL)
        self.provider = self.net.get_providers()[0]
        self.name = self.net.get_inputs()[0].name
        sides = [INPUT_SIZE // stride for stride in STRIDES]
        self.grid = np.concatenate(
            [np.indices((k, k))[::-1].reshape(2, -1).T for k in sides]
        )
        self.stride = np.repeat(STRIDES, [k * k for k in sides])[:, None]

    def detect(self, frame, offset=(0, 0)):
        h, w = frame.shape[:2]
        ratio = INPUT_SIZE / max(w, h)
        pad = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, np.uint8)
        resized = cv2.resize(frame, (round(w * ratio), round(h * ratio)))
        pad[: resized.shape[0], : resized.shape[1]] = resized[:, :, ::-1]
        blob = pad.transpose(2, 0, 1)[None].astype("float32")
        pred = self.net.run(None, {self.name: blob})[0][0]
        results = []
        for cls, threshold in CLASSES:
            p = pred[:, 4] * pred[:, 5 + cls]
            mask = p > threshold
            stride = self.stride[mask]
            center = (pred[mask, :2] + self.grid[mask]) * stride / ratio + offset
            size = np.exp(pred[mask, 2:4]) * stride / ratio
            results.append(np.c_[center, size, p[mask]])
        return results

    def __call__(self, frame, tiles=1):
        w = frame.shape[1]
        results = [self.detect(frame)]
        if tiles:
            for i in [0, 0.38]:
                x = int(w * i)
                results.append(self.detect(frame[:, x : x + round(w * 0.62)], (x, 0)))
        final = []
        for cls, (_, threshold) in enumerate(CLASSES):
            boxes = np.concatenate([res[cls] for res in results])
            rects = boxes[:, :4].copy()
            rects[:, :2] -= rects[:, 2:] * 0.5
            keep = cv2.dnn.NMSBoxes(
                rects.tolist(), boxes[:, 4].tolist(), threshold, 0.42
            )
            final.append(boxes[list(keep)])
        return final


@dataclass(eq=False)
class FrameFeatures:
    points: np.ndarray
    descriptors: np.ndarray | None
    size: tuple[int, int]


def features(frame):
    scale = min(1.0, 960 / frame.shape[1])
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    pts, desc = cv2.SIFT_create(
        nfeatures=2000, contrastThreshold=0.03
    ).detectAndCompute(gray, None)
    points = np.array([p.pt for p in pts], np.float32).reshape(-1, 2)
    return FrameFeatures(points / scale, desc, frame.shape[1::-1])


def match_points(reference: FrameFeatures, current: FrameFeatures, *, ratio, minimum):
    """Keep keypoints whose nearest neighbour is distinct from the runner-up."""
    src, dst = reference.descriptors, current.descriptors
    if src is None or dst is None or len(src) < minimum or len(dst) < 2:
        return None
    pairs = cv2.BFMatcher().knnMatch(src, dst, k=2)
    matches = [a for a, b in pairs if a.distance < ratio * b.distance]
    if len(matches) < minimum:
        return None
    return (
        reference.points[[m.queryIdx for m in matches]],
        current.points[[m.trainIdx for m in matches]],
    )


def _spread(points, size):
    # Multiple SIFT orientations at one location are only one spatial vote.
    points = np.unique(np.rint(points), axis=0)
    if len(points) < 10:
        return False
    normalized = (points / size).astype(np.float32)
    if cv2.contourArea(cv2.convexHull(normalized)) < 0.06:
        return False
    # Two corner overlays can have a large hull. Also require support away
    # from the border, distributed over several distinct image regions.
    interior = normalized[(np.abs(normalized - 0.5) < 0.40).all(axis=1)]
    cells = np.floor(interior * [5, 4])
    return len(np.unique(cells, axis=0)) >= 4


def _plausible(matrix, size):
    # A homography with a pole in the image can fit a strip of advertising
    # very well and still send the players to arbitrary positions.
    if not np.isfinite(matrix).all() or abs(matrix[2, 2]) < 1e-10:
        return False
    h = matrix / matrix[2, 2]
    w, height = size
    corners = np.array([[0, 0, 1], [w, 0, 1], [w, height, 1], [0, height, 1]])
    depths = corners @ h[2]
    if depths.min() < 0.25 * depths.max() or np.linalg.det(h) <= 0:
        return False
    # At the optical centre a pan or zoom can change scale but should
    # not collapse one axis. Test local magnification in pixel coordinates.
    centre = h @ [w / 2, height / 2, 1]
    jacobian = h[:2, :2] - np.outer(centre[:2] / centre[2], h[2, :2])
    large, small = np.linalg.svd(jacobian / centre[2], compute_uv=False)
    return 0.25 < small and large < 4 and large < 1.8 * small


def _pan_spread(points, size, other_size, to_here):
    """Measure evidence within the portion of the frame shared after a large pan."""
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    other = cv2.perspectiveTransform((unit * other_size)[None], to_here)[0]
    area, overlap = cv2.intersectConvexConvex(unit, (other / size).astype(np.float32))
    if not 0.15 < area < 0.50:
        return False
    unique = np.unique(np.rint(points), axis=0)
    if len(unique) < 30:
        return False
    xy = (unique / size).astype(np.float32)
    if cv2.contourArea(cv2.convexHull(xy)) < max(0.08, 0.30 * area):
        return False
    # Keep rejecting corner overlays and strips along the image boundary.
    lo, hi = overlap.min(axis=0), overlap.max(axis=0)
    local = (xy - lo) / (hi - lo)
    interior = local[(np.abs(local - 0.5) < 0.40).all(axis=1)]
    return len(np.unique(np.floor(interior * [5, 4]), axis=0)) >= 6


def warp(reference: FrameFeatures, current: FrameFeatures):
    """Map the reference to this frame, or return None on uncertain alignment."""
    # Anchor every frame to the same image, avoiding incremental drift.
    if min(len(reference.points), len(current.points)) < 14:
        return None
    matched = match_points(reference, current, ratio=0.72, minimum=12)
    if matched is None:
        return None
    p, q = matched
    H, valid = cv2.findHomography(p, q, cv2.RANSAC, 3.5)
    if H is None or valid.sum() < 10 or valid.mean() < 0.32:
        return None
    src_size, dst_size = reference.size, current.size
    keep = valid.ravel().astype(bool)
    if not _plausible(H, src_size):
        return None
    # Feet detected in the current frame are projected back into the court.
    # The inverse must remain well behaved even outside the matched area.
    if not _plausible(np.linalg.inv(H), dst_size):
        return None
    if _spread(p[keep], src_size) and _spread(q[keep], dst_size):
        return H
    # A fast pan may leave all common features near opposite edges. Refit
    # robustly before extrapolating beyond them and require a strong consensus
    # distributed across the overlap in both directions.
    if valid.sum() < 30:
        return None
    H, valid = cv2.findHomography(p, q, cv2.USAC_MAGSAC, 3.5)
    if H is None or valid.mean() < 0.60 or not _plausible(H, src_size):
        return None
    inverse = np.linalg.inv(H)
    keep = valid.ravel().astype(bool)
    if not _plausible(inverse, dst_size):
        return None
    if not _pan_spread(p[keep], src_size, dst_size, inverse):
        return None
    if not _pan_spread(q[keep], dst_size, src_size, H):
        return None
    return H
