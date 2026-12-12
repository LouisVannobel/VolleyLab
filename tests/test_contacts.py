import numpy as np

from benchmarks.demo import build_rally
from benchmarks.sync import FPS, IMPACTS
from volley.contacts import contact_candidates
from volley.depth import annotate


def test_changes_of_flight_without_event_labels():
    data = annotate(build_rally())
    del data["events"]
    expected = [round(t * FPS) for t, *_ in IMPACTS[1:-1]]
    assert contact_candidates(data) == expected

    ball = data["ball"].copy()
    ball[expected[0] - 5] = None
    assert contact_candidates(dict(data, ball=ball)) == expected
    data["ball"][expected[0]] = None
    data["ballGeometry"][expected[1] - 1]["fragile"] = True
    for point in data["ball"][expected[2] - 5 : expected[2]]:
        point[3] = "guided"
    assert contact_candidates(data) == expected[3:]
    data["syncWarnings"] = [{"views": [1, 2]}]
    assert contact_candidates(data) == []


def test_one_bad_position_in_free_flight_is_not_a_change_of_velocity():
    t = np.arange(-12, 13) / FPS
    ball = [[7 * s, 0, 3 - 4.905 * s * s, "multi"] for s in t]
    ball[12][0] += 1
    geometry = [{"fragile": False} for _ in ball]
    assert not contact_candidates(dict(fps=FPS, ball=ball, ballGeometry=geometry))
