"""Shortlist abrupt changes in ball flight for video review."""

import numpy as np


def _flight_fit(fps, radius):
    t = np.arange(-radius, radius + 1) / fps
    # After removing gravity, two arcs meeting at t=0 have the form
    # position + mean_velocity * t + half_velocity_change * abs(t).
    basis = np.column_stack([np.ones_like(t), t, abs(t)])
    return t, basis, np.linalg.pinv(basis), np.std(abs(t))


def contact_candidates(data):
    """Return frame indices, not contact labels or player assignments."""
    geometry = data.get("ballGeometry")
    if not geometry or data.get("syncWarnings") or data["fps"] < 12:
        return []

    fps, ball = data["fps"], data["ball"]
    radius = max(3, round(fps / 5))
    if 2 * radius + 1 > len(ball):
        return []
    fits = {radius: _flight_fit(fps, radius)}
    if radius > 4:
        fits[radius - 1] = _flight_fit(fps, radius - 1)
    scores = []
    for k in range(radius, len(ball) - radius):
        # A missing endpoint can shorten both sides without bridging a gap.
        r = radius
        if r > 4 and (ball[k - r] is None) != (ball[k + r] is None):
            r -= 1
        span = slice(k - r, k + r + 1)
        if any(not g or g["fragile"] for g in geometry[span]):
            continue
        points = ball[span]
        if any(not p or p[3] not in ("multi", "guided") for p in points):
            continue
        # A guided arc alone cannot establish the incoming or outgoing velocity.
        if ball[k][3] != "multi" or any(
            sum(p[3] == "multi" for p in side) <= r // 2
            for side in (points[:r], points[-r:])
        ):
            continue
        t, basis, fit, bend_scale = fits[r]
        xyz = np.array([p[:3] for p in points], float)
        xyz[:, 2] += 4.905 * t**2
        model = fit @ xyz
        jump = 2 * np.linalg.norm(model[2])
        if jump < 7:
            continue
        error = np.linalg.norm(xyz - basis @ model) / np.sqrt(len(t))
        # On this symmetric interval, centred abs(t) is orthogonal to 1 and t.
        # Its contribution must dominate the remaining fit error.
        bend = bend_scale * jump / 2
        if error < 0.20 and error < 0.75 * bend:
            scores.append((bend**2 - error**2, k))

    selected = []
    for _, k in sorted(scores, reverse=True):
        if all(abs(k - other) > radius for other in selected):
            selected.append(k)
    return sorted(selected)
