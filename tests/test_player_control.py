import itertools

import numpy as np

from benchmarks.players import align, boxes, pair, score
from volley.tracks import fuse, track


def person(x, y, confidence=0.8):
    return np.array([x, y, confidence, 0.1, 0.2, 0.3])


def test_annotation_indices_and_units():
    rows = [
        [1, 0.5, 0.4, 0.08, 0.2],
        [0, 0.2, 0.3, 0.01, 0.02],
        [2, 0.2, 0.3, 0.1, 0.2],
    ]
    np.testing.assert_allclose(boxes(rows), [[640, 360, 144, 0]])
    data = {"sourceFrames": {"first": 260, "stride": 2, "offsets": [0, 5]}, "n": 2}
    annotations = {"AN01": {"260": rows, "262": []}, "AN02": {"265": [], "267": rows}}
    streams = align(data, annotations)
    assert [len(row) for row in streams[0]] == [1, 0]
    assert [len(row) for row in streams[1]] == [0, 1]


def test_matching_maximises_valid_pairs_before_minimising_error():
    assert pair(np.array([[0, 0.22], [0.15, 0.26]]), 0.25) == [(0, 1), (1, 0)]
    assert pair(np.array([[np.inf, 0], [0.5, np.nan]]), 0.25) == [(0, 1)]
    assert pair(np.empty((0, 3)), 0.25) == []


def test_evaluation_distinguishes_wrong_side_and_missing_view():
    players = [{"id": "A1", "path": [[-1, 0, 1], None, [-1, 0, 0]]}]
    projection = [[10, 0, 0, 650], [0, 10, 0, 360], [0, 0, 0, 1]]
    view = {"matrices": [projection] * 3}
    a = boxes([[1, 0.5, 0.4, 0.08, 0.2]])
    b = boxes([[3, 0.5, 0.4, 0.08, 0.2]])
    metrics = score(players, [view, view], [[a, a, b], [a, boxes([]), b]])
    assert metrics["labels"] == 5 and metrics["matched"] == 2
    assert metrics["direct"]["twoOrMore"] == 1
    assert metrics["interpolated"]["none"] == 1
    assert metrics["opposite"] == [[2, "A1"]]


def test_four_camera_agreement_ignores_isolated_detection_and_order():
    groups = [[person(3 + i * 0.08, y) for y in [-3, -1, 2]] for i in range(4)]
    groups[0].append(person(9, 4, 0.98))
    expected = fuse(groups)
    assert len(expected) == 3
    np.testing.assert_allclose(expected[:, 0], 3.12)
    for order in itertools.permutations(groups):
        np.testing.assert_allclose(fuse(order), expected)


def test_same_camera_cannot_supply_a_second_vote_or_merge_an_opponent():
    groups = [[person(0.15, 0), person(0.18, 0), person(-0.1, 0), person(4, 3)]] + [
        [person(4, y) for y in [-3, 0, 3]] for _ in range(3)
    ]
    assert not any(0 < p[0] < 1 for p in fuse(groups))
    assert any(p[0] < 0 for p in fuse(groups))
    groups[1].append(person(0.22, 0))
    assert sum(0 < p[0] < 1 for p in fuse(groups)) == 1


def test_partial_views_keep_singletons_and_merge_shared_players():
    half = [person(-11, 0), person(-3, 3)]
    others = [[person(1, y) for y in [-3, 0, 3]] for _ in range(3)]
    assert sum(p[0] < 0 for p in fuse([half, *others])) == 2
    merged = fuse([half, [], [], [half[1], *others[0]]])
    np.testing.assert_allclose(
        sorted(map(tuple, merged[:, :2])),
        [(-11, 0), (-3, 3), (1, -3), (1, 0), (1, 3)],
        atol=1e-8,
    )


def test_motion_before_a_gap_cannot_double_the_allowed_displacement():
    # Occupy the five other slots, so a new track cannot absorb a bad jump.
    others = [person(8, y) for y in [-4, -3, -2, 2, 3]]
    frames = [np.array([person(1 + 0.35 * k, 0), *others]) for k in range(6)]
    frames += [np.array(others)] * 3 + [np.array([person(6.7, 0), *others])] * 8
    before = track(frames, 15, check_travel=False)
    after = track(frames, 15)
    assert sum(bool(pl["path"][7]) for pl in before) == 6
    assert sum(bool(pl["path"][7]) for pl in after) == 5
    assert sum(bool(pl["path"][-1]) for pl in after) == 6
