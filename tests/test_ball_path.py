import numpy as np
import pytest

from volley.ball import select_path


def track(points):
    choices = [[point] if point else [] for point in points]
    return select_path(choices, [np.eye(3)] * len(points), 24)


def test_slow_reversal_across_missed_apex_keeps_the_descent():
    ascent = [[200, 150 - 6 * k, 0.7] for k in range(6)]
    descent = [[201, 123 + 4 * k, 0.55] for k in range(5)]
    path = ascent + [None] * 3 + descent
    # Across four sampling periods the ball moved only three pixels down.
    # Both sides have real observations. The missing apex must stay empty.
    assert track(path) == path


@pytest.mark.parametrize("dx, dy", [(0, 0), (0, -3), (4, 1)])
def test_slow_drift_cannot_extend_a_track_after_a_gap(dx, dy):
    ascent = [[200, 150 - 6 * k, 0.7] for k in range(6)]
    drift = [[200 + dx, 120 + dy + 4 * k, 0.55] for k in range(3)]
    assert track(ascent + [None] * 3 + drift) == ascent + [None] * 6


def test_single_weak_observation_does_not_confirm_a_descent():
    ascent = [[200, 150 - 6 * k, 0.7] for k in range(6)]
    assert track(ascent + [None, [200, 122, 0.75]]) == ascent + [None] * 2


@pytest.mark.parametrize("pan", [0, -270])
def test_isolated_detour_between_gaps_is_rejected_after_camera_compensation(pan):
    before = [[100 + 10 * k, 300, 0.85] for k in range(5)]
    after = [[210 + 10 * k, 300, 0.85] for k in range(5)]
    expected = before + [None] * 6 + after
    choices = [[point] if point else [] for point in expected]
    transforms = [np.eye(3) for _ in expected]
    # The pan can hide a 300-pixel jump in the unregistered image.
    choices[7] = [[440 + pan, 300, 0.4]]
    transforms[7][0, 2] = pan
    assert select_path(choices, transforms, 24) == expected
