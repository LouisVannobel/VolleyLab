"""Fit one end line, both sidelines and the top tape on a multi-sport floor."""

import cv2
import numpy as np


def support(mask, start, end):
    """Fraction of a projected segment with visible evidence, including clipping."""
    h, w = mask.shape
    alpha = np.linspace(0.01, 0.99, 64)[None, :, None]
    samples = start[:, None, :] + alpha * (end - start)[:, None, :]
    x, y = np.rint(samples).astype(int).transpose(2, 0, 1)
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x[~inside] = y[~inside] = 0
    return (mask[y, x] * inside).mean(axis=1)


def _ridges(gray):
    """Keep local troughs on lighter flooring and local peaks on a dark backdrop."""
    h, w = gray.shape
    g = gray.astype(np.int16)
    k = max(3, round(w / 320))
    vertical = np.minimum(np.roll(g, k, 0), np.roll(g, -k, 0))
    horizontal = np.minimum(np.roll(g, k, 1), np.roll(g, -k, 1))
    surround = np.maximum(vertical, horizontal)
    # Give faint foreshortened markings one vote, high-contrast markings up to three.
    dark = 2 * (surround - g > 18).astype(np.uint8) + (vertical - g > 10)
    dark[surround <= 118] = 0
    dark[: h // 3] = 0
    high = np.maximum(np.roll(g, k + 1, 0), np.roll(g, -k - 1, 0))
    tape = ((g - high > 18) & (g > 108)).astype(np.uint8)
    for mask in (dark, tape):
        cv2.rectangle(mask, (0, 0), (w - 1, h - 1), 0, 2 * k)
    return dark, tape


def _lines(mask):
    """Bound the search and refit peaks on the original ridge coordinates."""
    h, w = mask.shape
    if not 0.0005 < cv2.countNonZero(mask) / (h * w) < 0.10:
        return []
    peaks = cv2.HoughLines(mask, 1, np.pi / 900, round(w * 0.096), use_edgeval=True)
    if peaks is None:
        return []
    found = []
    yy, xx = np.nonzero(mask)
    for rho, ang in peaks.reshape(-1, 2)[:180]:
        a, b = np.cos(ang), np.sin(ang)
        if b < 0.10:
            continue
        y_center = (rho - a * w / 2) / b
        if any(
            abs(a - line[0]) < 0.02
            and abs(y_center + (line[0] * w / 2 + line[2]) / line[1]) < 7.5
            for line in found
        ):
            continue
        xi, yi = xx, yy
        for tolerance in (2.5, 1.8):
            inliers = abs(xi * a + yi * b - rho) < tolerance
            xi, yi = xi[inliers], yi[inliers]
            if len(xi) < 20:
                break
            vx, vy, x, y = cv2.fitLine(
                np.c_[xi, yi].astype("float32"), cv2.DIST_L2, 0, 0.01, 0.01
            ).ravel()
            a, b = -vy, vx
            rho = a * x + b * y
        if len(xi) < 20 or b < 0.10:
            continue
        span = np.unique(np.floor((xi * b - yi * a) / 2)).size * 2
        if span >= w * 0.078:
            found.append([float(a), float(b), float(-rho), span])
        if len(found) >= 20:
            break
    # Retain high peaks as well as long, less contrasted lines.
    return np.asarray(found[:8] + sorted(found[8:], key=lambda r: -r[-1])[:6])


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.0e-8)


def _models(lines, w, h):
    """Recover a family of camera matrices for every plausible U-shaped triplet.

    The origin is the left end of the near baseline. X points down the court,
    Y across it. Each observed line back-projects to a plane through the camera.
    The intersection of the sideline planes gives X. Y lies in the third plane
    and is orthogonal to X. The known 9 m width then fixes absolute depth.
    """
    ell = lines[:, :3]
    uv = np.cross(ell[:, None, :], ell[None, :, :])
    corners = np.divide(
        uv[:, :, :2],
        uv[:, :, 2:],
        out=np.zeros_like(uv[:, :, :2]),
        where=abs(uv[:, :, 2:]) > 0.085,
    )
    x, y = corners.transpose(2, 0, 1)
    near = (y > h * 0.34) & (y < h * 1.04) & (x > -w * 0.10) & (x < w * 1.10)
    base, left, right = np.nonzero(
        near[:, :, None]
        & near[:, None, :]
        & (x[:, None, :] - x[:, :, None] > w * 0.195)
        & (abs(ell[:, 0, None, None]) < 0.6)
    )
    center = np.array([0.5 * w, 0.5 * h])
    a = corners[base, left] - center
    b = corners[base, right] - center
    focal = w * np.geomspace(0.37, 2.1, 52)
    f = np.broadcast_to(focal, (len(a), len(focal)))
    normals = ell.copy()
    normals[:, 2] += normals[:, :2] @ center

    def plane(ids):
        normal = np.broadcast_to(normals[ids, None, :], f.shape + (3,)).copy()
        normal[:, :, 2] /= f
        return normal

    forward = _unit(np.cross(plane(left), plane(right)))
    forward *= np.sign(forward[:, :, 2:])
    across = _unit(np.cross(forward, plane(base)))
    dx = across[:, :, 0] - across[:, :, 2] * b[:, None, 0] / f
    across *= np.sign(dx)[:, :, None]
    up = np.cross(forward, across)
    up *= -np.sign(up[:, :, 1:2])
    depth = np.abs(dx) * f * 9 / (b[:, None, 0] - a[:, None, 0])
    origin = np.stack(
        [depth * a[:, None, 0] / f, depth * a[:, None, 1] / f, depth], axis=2
    )
    height = -(up * origin).sum(axis=2)
    valid = (
        (height > 1)
        & (height < 20)
        & (abs(up[:, :, 0]) < 0.26)
        & (up[:, :, 1] < -0.65)
        & (depth > 1)
        & (depth + across[:, :, 2] * 9 > 1)
    )
    p = np.stack([forward[valid], across[valid], up[valid], origin[valid]], axis=2)
    p[:, :2, :] *= f[valid, None, None]
    p[:, :2, :] += center[None, :, None] * p[:, 2:, :]
    return p


def _red_stripes(frame):
    """Red paint can have the same luminance as varnished wood."""
    h, w = frame.shape[:2]
    b, g, r = cv2.split(frame)
    mask = (cv2.subtract(r, cv2.max(b, g)) > 50).astype(np.uint8)
    mask[: h // 3] = 0
    # Centre thin lines. For wider bands, stop three pixels into the paint
    # (half a 5 cm line across a 9 m baseline at the 1280 px working width).
    depth = np.minimum(cv2.distanceTransform(mask, cv2.DIST_L2, 5), 3)
    mask[depth < cv2.dilate(depth, np.ones((3, 3), np.uint8)) - 0.5] = 0
    # A band extending into the free zone has two edges. Keep the inner one.
    m = cv2.moments(mask)
    if not m["m00"]:
        return mask
    center = (m["m10"] / m["m00"], m["m01"] / m["m00"])
    expand = cv2.getRotationMatrix2D(center, 0, 1.01)
    outer = cv2.warpAffine(mask, expand, (w, h), flags=cv2.INTER_NEAREST)
    return 2 * cv2.subtract(mask, outer)


def locate_lines(frame):
    dark, tape = _ridges(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    return _fit(dark, tape) or _fit(_red_stripes(frame), tape)


def _fit(dark, tape):
    """Infer a hidden far baseline only when independent tape evidence agrees."""
    h, w = dark.shape
    lines = _lines(dark)
    if len(lines) < 3:
        return None
    p = _models(lines, w, h)
    if not len(p):
        return None
    refs = np.array(
        [[0, 0, 0], [0, 9, 0], [18, 0, 0], [18, 9, 0], [9, 0, 2.43], [9, 9, 2.43]]
    )
    uv = p[:, :, :3] @ refs.T + p[:, :, 3:]
    xy = (uv[:, :2, :] / uv[:, 2:, :]).transpose(0, 2, 1)
    a, b, c, d, e, f = xy.transpose(1, 0, 2)
    dark = cv2.dilate(np.clip(dark, 0, 1), np.ones((3, 3), np.uint8))
    tape = cv2.dilate(tape, np.ones((5, 5), np.uint8))
    base, left, right = support(dark, a, b), support(dark, a, c), support(dark, b, d)
    net = support(tape, e, f)
    # A zoom can clip the end of the near baseline. Keep a minimum absolute
    # span and demand stronger evidence on the part still in the image.
    visible = support(np.ones_like(dark), a, b)
    # Sidelines continuing past the proposed baseline suggest an attack line.
    outside = 0.5 * (
        support(dark, 1.05 * a - 0.05 * c, 1.25 * a - 0.25 * c)
        + support(dark, 1.05 * b - 0.05 * d, 1.25 * b - 0.25 * d)
    )
    shift = [0, max(8, h // 50)]
    contrast = net - 0.5 * (
        support(tape, e - shift, f - shift) + support(tape, e + shift, f + shift)
    )
    valid = (
        ((base > 0.69) | ((base > 0.55) & (base > 0.84 * visible)))
        & (left > 0.39)
        & (right > 0.39)
        & (outside < 0.65)
        & (net > 0.64)
        & (contrast > 0.34)
        & (f[:, 0] - e[:, 0] > w * 0.16)
    )
    score = 0.7 * net + 0.5 * base + 0.3 * (left + right) - 0.25 * outside
    keep = valid & (score >= 1.42)
    if not keep.any():
        return None
    score, xy = score[keep], xy[keep]
    # Several focal lengths can put the tape at the same height. Use the
    # remaining floor markings to resolve depth independently.
    stripes = np.array([[x, y, 0] for x in (6, 9, 12, 18) for y in (0, 9)])
    uv = p[keep, :, :3] @ stripes.T + p[keep, :, 3:]
    ends = (uv[:, :2, :] / uv[:, 2:, :]).transpose(0, 2, 1).reshape(-1, 2, 2)
    votes = support(dark, ends[:, 0], ends[:, 1]).reshape(-1, 4)
    rank = score + 0.2 * votes.mean(axis=1)
    best = rank.argmax()
    # A second, substantially different court with similar support is ambiguous.
    other = xy[rank > rank[best] - 0.055, :4] - xy[best, :4]
    if np.max(np.linalg.norm(other, axis=2)) > 0.05 * w:
        return None
    # A wall edge can mimic the tape but continues well beyond both antennas.
    tips = xy[best, 4:6]
    outward = tips - tips[::-1]
    band = cv2.dilate(tape, np.ones((21, 1), np.uint8))
    if support(band, tips + 0.1 * outward, tips + 0.3 * outward).mean() > 0.5:
        return None
    corners = xy[best, [0, 2, 3, 1]]
    if np.any(np.abs(corners / [w, h] - 0.5) > 0.84):
        return None
    return corners, float(score[best] / 2.1)
