import io
import json
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import Mock

import numpy as np
import pytest

import launch
import server
import volley.engine as engine
from benchmarks.demo import build_rally
from benchmarks.sync import FPS, IMPACTS, camera
from volley.geometry import landmarks, project

RECORDINGS = engine.WORK
LOCAL = {"X-Volley": "local"}


def test_multiview_replay_reports_contacts_and_a_possible_swap(client, tmp_path):
    replay = build_rally()
    # Exercise review suggestions for imported matches without any event labels.
    del replay["synthetic"]
    replay["events"] = []
    for player, sign in zip(replay["players"][:2], (1, -1), strict=True):
        player["path"] = [
            [-3, sign * min(4, abs(k - 48) / 12), int(k != 48)]
            for k in range(replay["n"])
        ]
    engine.save(replay, tmp_path / "match.rally.json")
    response = client.get("/api/rally/match")
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["contactCandidates"] == [round(t * FPS) for t, *_ in IMPACTS[1:-1]]
    assert data["identityChecks"] == [{"frame": 48, "ids": ["A1", "A2"]}]


def test_concurrent_saves_publish_only_complete_files(tmp_path, monkeypatch):
    archive = tmp_path / "match.pose.json"
    versions = [{"source": 1}, {"source": 2}]
    ready = Barrier(2, timeout=5)
    replace = type(archive).replace

    def publish(path, destination):
        # Both writers must have finished their temporary file before either publishes.
        if not ready.broken and not archive.exists():
            ready.wait()
        return replace(path, destination)

    monkeypatch.setattr(type(archive), "replace", publish)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda data: engine.save(data, archive), versions))
    assert json.loads(archive.read_bytes()) in versions
    assert list(tmp_path.iterdir()) == [archive]


def test_failed_replacement_preserves_the_archive_and_cleans_up(tmp_path, monkeypatch):
    archive = tmp_path / "match.review.json"
    archive.write_bytes(b"{}")
    monkeypatch.setattr(type(archive), "replace", Mock(side_effect=PermissionError))
    with pytest.raises(PermissionError):
        engine.save({"revision": 1}, archive)
    assert archive.read_bytes() == b"{}"
    assert list(tmp_path.iterdir()) == [archive]


def test_review_is_separate_and_rejects_stale_or_conflicting_edits(client, tmp_path):
    replay = build_rally()
    replay["players"][0]["path"][20] = None
    archive = tmp_path / "demo.rally.json"
    engine.save(replay, archive)
    original = archive.read_bytes()
    url = "/api/review/demo"
    mark = dict(frame=6, kind="Passe", uncertain=True)
    shirt = dict(id="A1", start=21, number=7)
    # Opponents may wear 7 simultaneously. A teammate cannot.
    opponent = dict(id="B1", start=0, number=7)
    edit = dict(revision=0, contacts=[mark], shirts=[shirt, opponent])
    assert client.post(url, json=edit).status_code == 403
    saved = client.post(url, headers=LOCAL, json=edit).json()
    assert saved == dict(edit, revision=1)
    assert client.post(url, headers=LOCAL, json=edit).status_code == 409
    for invalid in (
        {"contacts": [mark, mark]},
        {"contacts": [dict(mark, frame=replay["n"])]},
        {"shirts": [dict(shirt, start=22)]},
        {"shirts": [shirt, dict(shirt, id="A2", start=0)]},
    ):
        response = client.post(url, headers=LOCAL, json=saved | invalid)
        assert response.status_code == 422
    assert client.get("/api/rally/demo").json()["review"] == saved
    sidecar = tmp_path / "demo.review.json"
    sidecar.write_bytes(b"{")
    assert client.get("/api/rally/demo").json()["review"] is None
    assert client.post(url, headers=LOCAL, json=edit).status_code == 409
    assert sidecar.read_bytes() == b"{"
    assert archive.read_bytes() == original


@pytest.mark.recordings
def test_archived_ball_reprojects_onto_the_visible_ball():
    data = json.loads((RECORDINGS / "belgorod.rally.json").read_bytes())
    (view,) = data["views"]
    errors = []
    for point, matrix, pixel in zip(
        data["ball"], view["matrices"], view["ball"], strict=True
    ):
        if point and matrix and pixel:
            q = np.array(matrix) @ np.r_[point[:3], 1.0]
            errors.append(np.linalg.norm(q[:2] / q[2] - pixel[:2]))
    assert len(errors) > 200
    assert np.median(errors) < 6
    assert np.percentile(errors, 90) < 18


@pytest.mark.recordings
def test_recognise_scene_but_reject_unrelated(tmp_path, monkeypatch):
    for suffix in (".mp4", ".rally.json"):
        shutil.copyfile(
            RECORDINGS / ("belgorod" + suffix), tmp_path / ("belgorod" + suffix)
        )
    monkeypatch.setattr(engine, "WORK", tmp_path)
    meta = engine.prepare(tmp_path / "belgorod.mp4")
    assert meta.get("matched")
    assert len(meta["points"]) >= 4
    assert engine.matching_reference(RECORDINGS / "chaumont.mp4", 0, 8) is None


def test_local_only(client):
    assert client.post("/api/upload").status_code == 403
    assert (
        client.get("/api/library", headers={"Host": "external.invalid"}).status_code
        == 400
    )
    assert client.get("/api/media/models.onnx").status_code == 400


def test_launcher_reuses_only_the_current_build(tmp_path, monkeypatch):
    index = tmp_path / "index.html"
    page = b"<title>VolleyLab</title>"
    index.write_bytes(page)
    monkeypatch.setattr(launch, "INDEX", index)
    header = {"X-VolleyLab": launch.library_id(tmp_path)}
    for body, headers, expected in (
        (page, {}, False),
        (page, {"X-VolleyLab": launch.library_id(tmp_path / "other")}, False),
        (page + b" old build", header, False),
        (page, header, True),
    ):
        response = io.BytesIO(body)
        response.headers = headers
        monkeypatch.setattr(
            launch.urllib.request, "urlopen", Mock(return_value=response)
        )
        assert launch.is_volleylab("http://127.0.0.1:8946/", tmp_path) is expected


def test_launcher_reuses_a_higher_port_before_starting_a_second_server(monkeypatch):
    monkeypatch.setattr(launch, "_available", lambda port: port != 8947)
    monkeypatch.setattr(
        launch, "is_volleylab", lambda url: url == "http://127.0.0.1:8947/"
    )
    assert launch.choose_port() == (8947, True)
    monkeypatch.setattr(launch, "is_volleylab", lambda url: False)
    assert launch.choose_port() == (8946, False)


def test_image_tracking_requires_one_source(client):
    views = [dict(key=key, start=0, ref=0, points=[]) for key in ("a", "b")]
    project = dict(views=views, name="Test", duration=1, fps=24, imageOnly=True)
    assert client.post("/api/analyze", headers=LOCAL, json=project).status_code == 400


@pytest.fixture
def uploaded_project(client, numbered_clip, monkeypatch):
    headers = {**LOCAL, "X-Import": str(uuid.uuid4())}
    # The source already has the required format. Keep these tests independent of FFmpeg.
    monkeypatch.setattr(
        server, "transcode", lambda src, dest, **kw: shutil.copyfile(src, dest)
    )
    monkeypatch.setattr(server, "prepare", lambda path: dict(ref=0, points=[]))
    response = client.post(
        "/api/upload",
        files={"file": (numbered_clip.name, numbered_clip.read_bytes())},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    project = dict(
        views=[response.json()], name="Test", duration=0.5, fps=24, imageOnly=True
    )
    return project, headers


def test_rejected_analysis_releases_import_for_retry_and_discard(
    client, uploaded_project, monkeypatch
):
    project, headers = uploaded_project
    waiting = []

    def submit(run):
        waiting.append(run)
        if len(waiting) == 1:
            raise RuntimeError("busy")

    monkeypatch.setattr(server.queue, "submit", submit)
    monkeypatch.setattr(server, "analyze", Mock(side_effect=ValueError("No track")))
    response = client.post("/api/analyze", headers=LOCAL, json=project)
    assert response.status_code == 503
    assert "busy" not in response.text
    assert not server.jobs

    retry = client.post("/api/analyze", headers=LOCAL, json=project).json()
    assert retry["status"] == "queued"
    rejected, accepted = waiting
    rejected()
    server.analyze.assert_not_called()
    assert client.post("/api/discard", headers=headers).status_code == 409
    accepted()
    assert client.get("/api/jobs/" + retry["key"]).json()["status"] == "error"
    assert client.post("/api/discard", headers=headers).json() == {"discarded": 1}


def test_discard_only_releases_unused_uploads_owned_by_the_form(
    client, numbered_clip, uploaded_project, monkeypatch
):
    project, headers = uploaded_project
    another = {**LOCAL, "X-Import": str(uuid.uuid4())}
    media = "/api/media/" + project["views"][0]["key"]
    assert client.post("/api/discard", headers=another).json() == {"discarded": 0}
    assert client.get(media).status_code == 200

    waiting = []
    monkeypatch.setattr(server.queue, "submit", waiting.append)
    monkeypatch.setattr(server, "analyze", Mock(side_effect=ValueError("No track")))
    assert client.post("/api/analyze", headers=LOCAL, json=project).status_code == 200
    assert client.post("/api/analyze", headers=LOCAL, json=project).status_code == 409
    assert client.post("/api/discard", headers=headers).status_code == 409
    assert client.get(media).status_code == 200
    (run,) = waiting
    run()
    assert client.post("/api/discard", headers=headers).json() == {"discarded": 1}
    assert client.post("/api/discard", headers=headers).json() == {"discarded": 0}
    assert client.get(media).status_code == 404
    assert numbered_clip.is_file()


def analyze(client, monkeypatch, project):
    # Wait for the actual worker and restore its sandbox only after it has finished.
    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr(server, "queue", executor)
        response = client.post("/api/analyze", json=project, headers=LOCAL)
        assert response.status_code == 200, response.text
        key = response.json()["key"]
    state = client.get("/api/jobs/" + key).json()
    assert state["status"] == "done", state
    response = client.get("/api/rally/" + key)
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.recordings
def test_video_roundtrip(client, monkeypatch):
    with (RECORDINGS / "paris.mp4").open("rb") as f:
        response = client.post(
            "/api/upload", files={"file": ("source.mp4", f, "video/mp4")}, headers=LOCAL
        )
    assert response.status_code == 200, response.text
    view = response.json()
    assert len(view["points"]) >= 4
    assert client.get("/api/frame/" + view["key"] + "?t=2.2").status_code == 200
    data = analyze(
        client, monkeypatch, dict(name="Test", duration=1.5, fps=12, views=[view])
    )
    assert data["n"] == 18
    assert sum(any(p["path"]) for p in data["players"]) >= 5


@pytest.mark.skipif(
    not shutil.which("ffmpeg"), reason="FFmpeg required to import a clip"
)
def test_import_preserves_offset_and_ground_positions(
    client, numbered_clip, monkeypatch
):
    # Only the detector is simulated. A fixed side camera sees three players
    # at known coordinates. All timestamps, calibration and tracking are real.
    camera_view = camera([0, -18, 8])
    positions = np.array([[-4.0, 0], [-2.0, 0], [3.0, 0]])
    feet = project(camera_view.H, positions)

    class Detector:
        provider = "fixture"

        def __call__(self, frame, quality):
            boxes = [[x, y - 45, 28, 90, 0.95] for x, y in feet]
            return np.array(boxes), []

    monkeypatch.setattr(engine, "Detector", Detector)
    headers = {**LOCAL, "X-Import": str(uuid.uuid4())}
    response = client.post(
        "/api/upload?offset=0.25&length=0.5",
        files={"file": (numbered_clip.name, numbered_clip.read_bytes())},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    view = response.json()
    view.update(fixed=True, points=project(camera_view.H, landmarks()).tolist())
    project_data = dict(
        name="Court", views=[view], duration=0.5, fps=12, automatic=True
    )
    data = analyze(client, monkeypatch, project_data)
    assert client.post("/api/discard", headers=headers).json() == {"discarded": 0}
    assert client.get("/api/media/" + view["key"]).status_code == 200
    assert data["views"][0]["offset"] == 0.25
    assert data["views"][0]["mediaFps"] == 24
    assert data["n"] == 6
    assert len(data["players"]) == 12
    assert all(len(p["path"]) == data["n"] for p in data["players"])
    assert data["net"] == 2.43
    for frame in zip(*(p["path"] for p in data["players"]), strict=True):
        xy = sorted(p[:2] for p in frame if p and p[2])
        np.testing.assert_allclose(xy, positions, atol=0.05)


def test_engine_reports_only_the_team_with_a_complete_spatial_lineup(monkeypatch):
    positions = [(x, y) for x in (-6.75, -2.25) for y in (-3, 0, 3)]
    frame = np.column_stack((positions, np.full((6, 4), 0.9)))
    n = 12
    view = dict(matrices=[None] * n, ball=[None] * n, weak=True)
    monkeypatch.setattr(
        engine, "analyze_view", Mock(return_value=([frame] * n, [None] * n, view))
    )
    data = engine.analyze([{}], "Court", n / FPS, FPS, detector=Mock(provider="test"))
    assert data["spatialTeams"] == ["A"]


def test_analysis_cannot_extend_past_the_recording(client, numbered_clip):
    source = dict(key=numbered_clip.stem, ref=0, start=0.5, points=[])
    project_data = dict(
        name="Test", views=[source], duration=0.6, fps=24, imageOnly=True
    )
    response = client.post("/api/analyze", json=project_data, headers=LOCAL)
    assert response.status_code == 400
    assert not server.jobs
