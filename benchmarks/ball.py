"""Validate a camera using a reconstruction from the other synchronized views."""

import numpy as np

from volley.geometry import project, triangulate


def other_views(target, aligned_index, cameras, pixels, offsets, *, first_frame=0):
    """Keep control points confirmed by the three other cameras."""
    peers = []
    for i, cam in enumerate(cameras):
        if i == target:
            continue
        k = aligned_index + offsets[i] - first_frame
        if not 0 <= k < pixels.shape[1] or not np.isfinite(pixels[i, k]).all():
            return None
        peers.append((cam, pixels[i, k]))
    xyz = triangulate(peers)
    if xyz is None or any(
        np.linalg.norm(project(c.P, xyz)[0] - p) > 10 for c, p in peers
    ):
        return None
    xy = project(cameras[target].P, xyz)[0]
    if 0 <= xy[0] < 1280 and 0 <= xy[1] < 720:
        return xy.tolist()
    return None
