import numpy as np

from volley.identity import crossing_checks, opening_order
from volley.tracks import track


def test_recalibration_and_detection_order_preserve_opening_labels():
    xy = np.array([[-4, -4], [-7, -1], [-10, 4], [-0.3, -1], [-0.4, 0.2], [-3, 2]])

    def run(points):
        frame = np.column_stack((points, np.full((6, 4), 0.9)))
        spatial = []
        players = track([frame] * 12, 24, spatial_teams=spatial)
        assert spatial == ["A"]
        return {p["id"]: p["path"] for p in players if p["segments"]}

    before = run(xy)
    after = run(xy[[1, 0, 5, 2, 3, 4]] + [0.1, -0.05])
    assert len(before) == 6
    for label in before:
        np.testing.assert_allclose(
            np.asarray(after[label]) - before[label], [[0.1, -0.05, 0]] * 12
        )


def test_opening_confidence_threshold_does_not_renumber_the_lineup():
    def run(offset, *, missing=False):
        middle = [(-4.5 - offset, -0.5), (-4.5 + offset, 0.5)]
        points = [(-6, 3), (-6, -3), *middle, (-2, -3), (-2, 3)]
        team = [
            {"id": f"A{i}", "path": [[x, y, 1]] * 6}
            for i, (x, y) in enumerate(points, 1)
        ]
        if missing:
            team[-1]["path"][:3] = [None] * 3
        spatial = []
        ordered = opening_order(team, 24, spatial_teams=spatial)
        return [p["path"][-1][1] for p in ordered], spatial

    assert run(0.19) == ([-3, -0.5, 3, -3, 0.5, 3], [])
    assert run(0.21) == ([-3, -0.5, 3, -3, 0.5, 3], ["A"])
    # A true tie or too few observations leave the detector order intact.
    assert run(0) == run(0.21, missing=True) == ([3, -3, -0.5, 0.5, -3, 3], [])


def test_crossing_needs_an_occlusion_and_motion_evidence_in_both_directions():
    def pair(swap):
        return [
            {
                "id": label,
                "path": [
                    [-3, sign * (abs(k) if swap else k) / 12, int(k != 0)]
                    for k in range(-24, 25)
                ],
            }
            for label, sign in [("A1", 1), ("A2", -1)]
        ]

    assert not crossing_checks(pair(False), 24)
    tracks = pair(True)
    assert crossing_checks(tracks, 24) == [{"frame": 24, "ids": ["A1", "A2"]}]
    half_rate = [dict(p, path=p["path"][::2]) for p in pair(True)]
    half_rate[0]["path"][4][2] = 0
    assert crossing_checks(half_rate, 12) == [{"frame": 12, "ids": ["A1", "A2"]}]
    half_rate[0]["path"][3][2] = 0
    assert not crossing_checks(half_rate, 12)
    assert not crossing_checks(tracks, 1)
    for row, flag in zip(tracks, (bool, str), strict=True):
        for sample in row["path"]:
            sample[2] = flag(sample[2])
    assert crossing_checks(tracks, 24) == [{"frame": 24, "ids": ["A1", "A2"]}]
    tracks[0]["path"][24][2] = "unknown"
    assert not crossing_checks(tracks, 24)
    for row in tracks:
        row["path"][24][2] = 1
    assert not crossing_checks(tracks, 24)
    tracks = pair(True)
    # One player stops after the encounter. Extrapolating back no longer
    # favours a swap, even though extrapolating forward still does.
    tracks[0]["path"][40] = tracks[0]["path"][32]
    assert not crossing_checks(tracks, 24)
    tracks = pair(True)
    tracks[0]["path"][25] = None
    assert not crossing_checks(tracks, 24)


def test_raw_conflicts_must_share_a_detection_and_survive_interpolation():
    def player(label, x, column):
        return {
            "id": label,
            "path": [[x, 0, 1] for _ in range(24)],
            "contested": [[10, column], [11, column], [-1, 2], [24, 2], None],
        }

    players = [player("A1", -1, 2), player("A2", -2, 2), player("A3", -3, 3)]
    players.append(player("B1", 1, 2))
    assert not crossing_checks(players, 24)
    players[0]["path"][10:12] = [None, None]
    assert not crossing_checks(players, 24)
    players[0]["path"][10:12] = [[-1, 0, 0], [-1, 0, 0]]
    assert crossing_checks(players, 24) == [{"frame": 10, "ids": ["A1", "A2"]}]
