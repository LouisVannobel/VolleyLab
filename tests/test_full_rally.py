import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.sync import camera
from volley.gaps import recover
from volley.geometry import project


def test_weak_measurements_cannot_invent_a_flight():
    cams = [camera([12, 14, 8]), camera([-12, 15, 8])]
    trace = [{"xyz": [x, 0, 3]} if abs(x) == 1 else {"xyz": None} for x in [-1, 0, 1]]
    uv = [project(c.P, [0, 0, 3.022])[0] for c in cams]
    weak = [[*p, 13] for p in uv]
    result = recover(trace, cams, [[], weak, []], 15)
    assert result[1]["guided"] and result[1]["views"] == [1, 2]
    assert trace[1]["xyz"] is None
    for rejected in (
        [None, None],
        [weak[0], None],
        [[*p, 3] for p in uv],
        [weak[0], [10, 10, 40]],
    ):
        assert recover(trace, cams, [[], rejected, []], 15) == trace
    assert recover(trace, cams, [[], weak, []], 6) == trace


@pytest.mark.recordings
def test_complete_rally_measurements_and_rebound():
    work = Path(__file__).resolve().parents[1] / "work"
    data = json.loads((work / "volliqpoint.rally.json").read_text(encoding="utf-8"))
    assert data["n"] == 140 and len(data["ball"]) == 140
    assert len(data["views"]) == 4 and len(data["players"]) == 12
    assert sum(p[3] == "guided" for p in data["ball"]) == 10
    for k, p in enumerate(data["ball"]):
        observed = 0
        for v in data["views"]:
            pt = v["ball"][k]
            if not pt:
                continue
            observed += 1
            assert pt[2] == p[3]
            err = np.linalg.norm(project(np.array(v["matrices"][k]), p[:3])[0] - pt[:2])
            assert err <= (9.1 if p[3] == "guided" else 12.1)
        assert observed >= 2
    heights = [p[2] for p in data["ball"]]
    assert heights[134] < 0.25
    assert heights[130] > heights[134] < heights[138]
