"""Use another synchronized camera to check a poorly conditioned ray pair."""

import cv2
import numpy as np

from .adaptive import _aligned
from .ball_motion import compact_motion
from .depth import assess, net_reviews, sensitivity
from .geometry import project, triangulate
from .multi_search import _yellow


def independent_peak(image, neighbours):
    """Detect a distinct transient without using any predicted 2D or 3D location."""
    if len(neighbours) != 2:
        return None
    before, after = neighbours
    change = cv2.subtract(_yellow(image), cv2.max(_yellow(before), _yellow(after)))
    heat = cv2.boxFilter(change, -1, (5, 5))
    _, peak, _, (x, y) = cv2.minMaxLoc(heat)
    if peak >= 15:
        if not (10 <= x < heat.shape[1] - 10 and 10 <= y < heat.shape[0] - 10):
            return None
        # Reject plateaus and competing objects instead of choosing the one
        # that best fits the current triangulation.
        if np.count_nonzero(heat == peak) > 24:
            return None
        heat[y - 9 : y + 10, x - 9 : x + 10] = 0
        if heat.max() >= 0.75 * peak:
            return None
        return [2 * x + 0.5, 2 * y + 0.5]
    alternatives = compact_motion(image, neighbours)
    if len(alternatives) == 1 and alternatives[0][2] >= 0.75:
        return alternatives[0][:2]
    return None


def refit(original, extra, previous, old_shift):
    """Require agreement with every original ray, plus a better baseline."""
    if not extra or old_shift is None:
        return None
    observations = original + extra
    xyz = triangulate(observations, max_error=8, min_angle=20)
    if xyz is None or np.linalg.norm(xyz - previous[:3]) > 1.0:
        return None
    for cam, uv in observations:
        if (
            cam.P[2] @ np.r_[xyz, 1.0] <= 0.1
            or np.linalg.norm(project(cam.P, xyz)[0] - uv) > 8
        ):
            return None
    angle, shift = sensitivity([(cam.P, uv) for cam, uv in observations])
    if angle < 20 or shift is None or shift >= 0.25 or shift > old_shift / 2:
        return None
    return [*xyz.round(4).tolist(), "multi"]


def strengthen(data, cameras, folder):
    """Preserve initial pairs in the audit trail. Do not alter guided or absent points."""
    views, ball = data["views"], data["ball"]
    # A suspect camera can enter as the new ray, even when the initial pair agrees.
    if len(views) < 3 or data.get("syncWarnings"):
        return
    targets = {
        k: g
        for k, g in enumerate(data["ballGeometry"])
        if g
        and g["fragile"]
        and len(g["views"]) == 2
        and ball[k][3] == "multi"
        and all(not views[j - 1]["weak"] for j in g["views"])
    }
    if not targets:
        return
    added = {k: [] for k in targets}
    for j, (v, cams) in enumerate(zip(views, cameras, strict=True)):
        if v["weak"]:
            continue
        wanted = {
            k
            for k in targets
            if v["ball"][k] is None
            and 2 <= k < len(ball) - 2
            and all(c is not None and not c.weak for c in cams[k - 2 : k + 3])
        }
        if not wanted:
            continue
        try:
            video = folder / (v["key"] + ".mp4")
            for k, (frame, near, _) in enumerate(
                _aligned(video, v, data["fps"], motion=True, wanted=wanted)
            ):
                if k in wanted:
                    pixel = independent_peak(frame, near)
                    if pixel:
                        added[k].append((j, pixel))
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            v["ballFallbackUnavailable"] = True
    changed = False
    for k, g in targets.items():
        if not added[k]:
            continue
        old = [(cameras[j - 1][k], views[j - 1]["ball"][k][:2]) for j in g["views"]]
        extra = [(cameras[j][k], uv) for j, uv in added[k]]
        try:
            updated = refit(old, extra, ball[k], g["shift2PxM"])
        except np.linalg.LinAlgError:
            continue
        if updated is None:
            continue
        data.setdefault("ballRefinements", []).append(
            dict(
                frame=k,
                previous=ball[k],
                geometry=g,
                viewsAdded=[j + 1 for j, _ in added[k]],
            )
        )
        ball[k] = updated
        for j, uv in added[k]:
            views[j]["ball"][k] = [*uv, "extra"]
        data["ballGeometry"][k] = assess(views, k, updated)
        changed = True
    if changed:
        data["netReviews"] = net_reviews(data)
