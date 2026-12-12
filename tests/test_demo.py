import json
import os
import shutil

import numpy as np
import pytest

from benchmarks.demo import build_rally, generate
from benchmarks.sync import synthetic_rally
from volley import engine
from volley.library import recent


def test_synthetic_projections_recover_known_ball():
    data = build_rally()
    assert len(data["players"]) == 12
    recovered = [point[:3] for point in data["ball"]]
    np.testing.assert_allclose(recovered, synthetic_rally(), atol=0.001)
    for view in data["views"]:
        pixels = np.array(view["ball"])[:, :2]
        assert ((pixels >= 0) & (pixels < [1280, 720])).all()


def test_incomplete_files_do_not_block_other_replays(client, tmp_path):
    engine.save(build_rally(), tmp_path / "demo.rally.json")
    (tmp_path / "bad.rally.json").write_bytes(b"{")
    (tmp_path / "empty.rally.json").write_bytes(b"{}")
    rows = client.get("/api/library").json()
    assert [row["key"] for row in rows] == ["demo"]
    response = client.get("/api/rally/demo")
    assert response.status_code == 200
    replay = response.json()
    assert len(replay["ballGeometry"]) == replay["n"]
    assert all(g["views"] == [1, 2] for g in replay["ballGeometry"])
    for key in ["bad", "empty"]:
        assert client.get("/api/rally/" + key).status_code == 422
    assert engine.matching_reference(tmp_path / "new.mp4", 0, 1) is None
    assert (tmp_path / "bad.rally.json").read_bytes() == b"{"


def test_library_refreshes_a_replaced_replay_and_normalizes_legacy_flags(
    client, tmp_path
):
    path = tmp_path / "demo.rally.json"
    data = build_rally()
    data["name"] = "First"
    engine.save(data, path)
    assert client.get("/api/library").json()[0]["name"] == "First"
    data["name"] = "New replay"
    del data["views"][0]["start"], data["events"]
    data["views"][1]["start"] = 1.25
    track = data["players"][0]["path"]
    track[0][2], track[1][2] = "0", True
    engine.save(data, path)
    original = path.read_bytes()
    assert client.get("/api/library").json()[0]["name"] == "New replay"
    replay = client.get("/api/rally/demo").json()
    assert [v["start"] for v in replay["views"]] == [0, 1.25]
    assert replay["events"] == []
    assert path.read_bytes() == original
    track = replay["players"][0]["path"]
    assert [p[2] for p in track[:2]] == [0, 1]
    assert all(type(p[2]) is int for p in track[:2])


def test_corrupt_replays_do_not_count_towards_the_limit(client, tmp_path):
    replay = build_rally()
    valid = tmp_path / "valid.rally.json"
    engine.save(replay, valid)
    os.utime(valid, (1, 1))
    player, view = replay["players"][0], replay["views"][0]
    player["airborne"] = []
    view["mediaFps"] = 24
    replay["orientation"] = {"rotated": [2]}
    defects = {
        "nan": (replay, "ball", [[0, 0, float("nan"), "multi"]] * replay["n"]),
        "name": (replay, "name", "Match \ud800"),
        "duplicate": (player, "id", "B6"),
        "truncated": (view["matrices"], 0, [0]),
        "pixel": (view["ball"], 0, 1),
        "position": (player["path"], 0, ["x", 1, 1]),
        "label": (view["ball"], 0, [0, 1, "\ud800"]),
        "flag": (player["path"], 0, [0, 1, "unknown"]),
        "landmark": (view["points"], 0, [42]),
        "reference": (view, "ref", "time"),
        "start": (view, "start", "1.25"),
        "duration": (replay, "fps", 1e-310),
        "events": (replay, "events", [None]),
        "cadence": (view, "mediaFps", "bad"),
        "orientation": (replay, "orientation", {"rotated": "2"}),
        "conflict": (replay, "orientation", {"rotated": [2], "uncertain": [2]}),
        "jump": (player, "airborne", [7]),
        "interval": (player, "airborne", [[-1, 0]]),
    }
    for key, (items, index, value) in defects.items():
        original = items[index]
        items[index] = value
        (tmp_path / f"{key}.rally.json").write_bytes(json.dumps(replay).encode())
        items[index] = original

    assert [key for key, _ in recent(tmp_path, limit=1)] == ["valid"]
    assert [r["key"] for r in client.get("/api/library").json()] == ["valid"]
    for key in defects:
        assert client.get("/api/rally/" + key).status_code == 422


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg required to encode MP4")
def test_demo_media_and_frame_api(client, tmp_path):
    generate(tmp_path)
    for key in ["demo1", "demo2"]:
        frame = client.get(f"/api/frame/{key}?t=2.2")
        assert frame.status_code == 200
        assert frame.headers["content-type"] == "image/jpeg"
        sample = client.get(f"/api/media/{key}", headers={"Range": "bytes=0-100"})
        assert sample.status_code == 206
        assert len(sample.content) == 101
    with pytest.raises(FileExistsError):
        generate(tmp_path)


def test_missing_ffmpeg_cleans_up_upload(client, tmp_path, monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("ffmpeg")

    monkeypatch.setattr(engine.subprocess, "run", missing)
    response = client.post(
        "/api/upload",
        files={"file": ("sample.mp4", b"video")},
        headers={"X-Volley": "local"},
    )
    assert response.status_code == 400
    assert "FFmpeg" in response.json()["detail"]
    assert not list(tmp_path.iterdir())
