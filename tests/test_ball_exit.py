from copy import deepcopy

import pytest

from volley.adaptive import filter_tracks


def points(heights, confidence=0.9):
    return [[120 + 7 * i, y, confidence] for i, y in enumerate(heights)]


UP = points([90, 60, 33, 12])
DOWN = points([15, 47, 76, 110])
INTERIOR = points([400, 412, 430], 0.55)
GAP = [None] * 3


def test_exit_and_return_reject_interior_detections_without_mutating_input():
    path = UP + GAP + INTERIOR + GAP + DOWN
    original = deepcopy(path)
    expected = UP + [None] * (len(path) - len(UP) - len(DOWN)) + DOWN
    assert filter_tracks(path) == expected
    assert path == original


@pytest.mark.parametrize(
    "path",
    [
        UP + GAP + INTERIOR,
        INTERIOR + GAP + DOWN,
        UP + GAP + INTERIOR + GAP + points([150, 162, 175]),
        points([70, 88, 30, 32]) + GAP + INTERIOR + GAP + DOWN,
        UP + GAP + INTERIOR + GAP + points([35, 29, 22]),
        UP + GAP + INTERIOR + [None] * 48 + DOWN,
        UP + GAP + points([320, 340, 365], 0.85) + GAP + DOWN,
        UP + GAP + points(range(150, 300, 10), 0.5) + GAP + DOWN,
        UP + GAP + points([50, 59, 71], 0.5) + GAP + DOWN,
        UP + points([8, 11, 19], 0.5) + DOWN,
        [],
    ],
    ids=[
        "no-return",
        "no-exit",
        "return-away-from-edge",
        "irregular-ascent",
        "still-ascending",
        "late-return",
        "high-confidence",
        "long-track",
        "near-edge",
        "uninterrupted",
        "empty",
    ],
)
def test_ambiguous_exit_or_valid_track_is_preserved(path):
    original = deepcopy(path)
    assert filter_tracks(path) == original
    assert path == original
