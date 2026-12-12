import hashlib
from copy import deepcopy
from io import BytesIO
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi.testclient import TestClient

import server
from benchmarks.sync import camera
from volley import model
from volley.geometry import project
from volley.library import IMAGE_IDS
from volley.pose import (
    JOINTS,
    PoseEstimator,
    distinct_people,
    filter_lengths,
    match_boxes,
    reconstruct,
    reject_spikes,
    triangulate_tracks,
    valid_poses,
)


def test_pose_install_checks_weights_inside_archive(tmp_path, monkeypatch):
    weights = b"pose model"
    payload = BytesIO()
    with ZipFile(payload, "w") as archive:
        archive.writestr("folder/end2end.onnx", weights)
        archive.writestr("folder/config.json", b"{}")
    monkeypatch.setattr(model, "urlopen", lambda *a, **kw: BytesIO(payload.getvalue()))
    file = tmp_path / "pose.onnx"
    monkeypatch.setattr(model, "POSE", file)
    with pytest.raises(ValueError, match="SHA-256"):
        model.install(file, pose=True)
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(model, "POSE_SHA256", hashlib.sha256(weights).hexdigest())
    model.install(pose=True)
    assert file.read_bytes() == weights


def test_pose_install_rejects_ambiguous_archives(tmp_path, monkeypatch):
    payload = BytesIO()
    with ZipFile(payload, "w") as archive:
        for folder in ("one", "two"):
            archive.writestr(f"{folder}/end2end.onnx", b"weights")
    monkeypatch.setattr(model, "urlopen", lambda *a, **kw: BytesIO(payload.getvalue()))
    with pytest.raises(ValueError, match="end2end.onnx"):
        model.install(tmp_path / "pose.onnx", pose=True)
    assert not list(tmp_path.iterdir())


def test_match_uses_each_detection_once_and_ignores_interpolations():
    players = [
        dict(id="A1", path=[[85, 205, 1]]),
        dict(id="A2", path=[[100, 205, 1]]),
        dict(id="A3", path=[[500, 205, 0]]),
    ]
    boxes = np.array([[100, 155, 35, 100, 0.9], [500, 155, 45, 100, 0.8]])
    assert list(match_boxes(players, 0, None, boxes, image_only=True)) == ["A2"]
    assert not match_boxes(players, 0, None, boxes, image_only=False)


def test_offscreen_detection_cannot_steal_a_match_at_the_bottom_edge():
    players = [dict(id="P1", path=[[100, 719, 1]])]
    boxes = np.array([[100, 745, 35, 100, 0.9], [104, 670, 35, 100, 0.8]])
    result = match_boxes(players, 0, None, boxes, image_only=True)
    np.testing.assert_array_equal(result["P1"], boxes[1, :4])


def test_overlapping_crops_cannot_assign_the_same_skeleton_twice():
    def person(x):
        return [[x, 30 + 8 * i, 0.9] for i in range(len(JOINTS))]

    poses = {"B2": person(101), "B6": person(102), "B3": person(156)}
    assert distinct_people(poses) == {"B3": poses["B3"]}


def test_crop_restores_source_coordinates_and_drops_uncertain_wrists(monkeypatch):
    net = Mock()
    x, y = np.zeros((1, 17, 384)), np.zeros((1, 17, 512))
    x[:, :, 192], y[:, :, 256] = 0.9, 0.8
    y[:, 9] = 0
    net.run.return_value = x, y
    monkeypatch.setattr("volley.pose.verify", Mock())
    monkeypatch.setattr("volley.pose.create_session", lambda _: net)
    joints = PoseEstimator().estimate(
        np.zeros((400, 600, 3), np.uint8), {"A1": [410, 205, 50, 120]}
    )["A1"]
    assert len(joints) == 12
    assert joints[0] == [410, 205, 0.8]
    assert joints[4] is None


@pytest.fixture
def body():
    return [[x, 0, h] for h in (1.5, 1.2, 0.9, 0.95, 0.55, 0.1) for x in (-0.2, 0.2)]


def projected_views(body, count):
    positions = ((15, 0, 6), (0, 14, 5), (-12, -7, 4))
    views = []
    for pos in positions[:count]:
        cam = camera(pos)
        # RTMPose scores can exceed 1.
        points = [[*xy, 1.05] for xy in project(cam.P, body).tolist()]
        views.append((cam, points))
    return views


def single_frame(views):
    data = dict(
        n=1,
        fps=24,
        players=[dict(id="A1", path=[[0, 0, 1]])],
        views=[dict(matrices=[cam.P]) for cam, _ in views],
    )
    tracks = [{"A1": [points]} for _, points in views]
    return data, tracks


def test_triangulation_requires_distinct_views_and_rejects_an_impossible_wrist(body):
    body[4][0] = -1.32
    views = projected_views(body, 3)
    assert reconstruct(views[:1], [0, 0]) is None
    assert reconstruct([views[0], views[0]], [0, 0]) is None
    assert reconstruct(views, [4, 1]) is None
    views[-1][1][5][0] += 120
    result = reconstruct(views, [0, 0])
    assert result[4] is None
    for j in (0, 1, 2, 5, 7, 10):
        np.testing.assert_allclose(result[j], body[j], atol=0.002)


def test_angle_requires_two_views_of_the_entire_limb(body):
    views = projected_views(body, 3)
    views[1][1][4] = None  # The left wrist is only seen by cameras 1 and 3.
    np.testing.assert_allclose(reconstruct(views, [0, 0])[4], body[4], atol=0.002)

    views[0][1][2] = None  # Only camera 3 can now see the whole left arm.
    points = reconstruct(views, [0, 0])
    assert points[4] is None
    np.testing.assert_allclose(points[2], body[2], atol=0.002)
    np.testing.assert_allclose(points[5], body[5], atol=0.002)

    data, tracks = single_frame(views)
    poses = dict(joints=JOINTS, views=tracks, space={"A1": [points]})
    assert valid_poses(poses, data)
    points[4] = body[4]
    assert not valid_poses(poses, data)


def test_rejects_an_isolated_torso_jump_and_an_overextended_forearm(body):
    path = [deepcopy(body) for _ in range(8)]
    path[2][0][0] += 0.5
    path[4][4][2] -= 0.2
    reject_spikes(path, 24)
    filter_lengths(path)
    assert path[2] is None
    assert path[4][4] is None and path[4][2] and path[4][5]
    assert path[1] == path[3] == path[5] == body


def test_no_3d_tracks_when_only_one_camera_is_reliable(body):
    data, tracks = single_frame(projected_views(body, 2))
    space = triangulate_tracks(data, tracks, Mock())
    np.testing.assert_allclose(space["A1"][0], body, atol=0.002)
    data["views"][1]["weak"] = True
    assert triangulate_tracks(data, tracks, Mock()) == {}


def test_saved_3d_poses_require_two_reliable_views(body):
    data, tracks = single_frame(projected_views(body, 2))
    poses = dict(joints=JOINTS, views=tracks, space={"A1": [body]})
    assert valid_poses(poses, data)
    assert not valid_poses(poses, dict(data, syncWarnings=[1]))
    assert not valid_poses(poses, dict(data, orientation={"uncertain": [2]}))
    tracks[1]["A1"][0][4] = None
    assert not valid_poses(poses, data)
    body[4] = None
    assert valid_poses(poses, data)
    data["views"][1]["weak"] = True
    assert not valid_poses(poses, data)
    poses["space"] = {}
    assert valid_poses(poses, data)


def test_saved_2d_poses_require_observed_players_and_valid_tracks(body):
    data, tracks = single_frame(projected_views(body, 2))
    poses = dict(joints=JOINTS, views=tracks, space={})
    assert valid_poses(poses, data)
    interpolated = dict(id="A1", path=[[0, 0, 0]])
    assert not valid_poses(poses, dict(data, players=[interpolated]))

    tracks[0]["A1"][0][0][2] = 0.1
    assert not valid_poses(poses, data)
    tracks[0]["A1"][0] = [None] * len(JOINTS)
    assert not valid_poses(poses, data)
    tracks[0]["A1"] = []
    assert not valid_poses(poses, data)
    tracks[0]["A1"] = tracks[1]["A1"] = [None]
    assert not valid_poses(poses, data)


def test_pose_job_resumes_and_rejects_results_for_changed_media(tmp_path, monkeypatch):
    clip = tmp_path / "clip.mp4"
    clip.touch()
    weights = tmp_path / "pose.onnx"
    weights.touch()
    players = [
        dict(id=key, path=[None, [100, 200, 1], None]) for key in sorted(IMAGE_IDS)
    ]
    view = dict(key="clip", start=0, mediaFps=24, matrices=[None] * 3, ball=[None] * 3)
    replay = dict(
        name="Match",
        n=3,
        fps=24,
        imageOnly=True,
        players=players,
        views=[view],
        ball=[None] * 3,
    )
    archive = tmp_path / "match.rally.json"
    server.save(replay, archive)
    original = archive.read_bytes()

    tracks = {key: [None] * 3 for key in IMAGE_IDS}
    tracks["P1"][1] = [[100, 150, 0.9]] * len(JOINTS)
    poses = dict(model="RTMPose-s", joints=JOINTS, views=[tracks], space={})
    pending = []
    monkeypatch.setattr(server, "WORK", tmp_path)
    monkeypatch.setattr(server, "POSE", weights)
    monkeypatch.setattr(server, "jobs", {})
    monkeypatch.setattr(server, "queue", Mock(submit=pending.append))
    monkeypatch.setattr(server, "analyze_poses", Mock(return_value=poses))

    url = "/api/poses/match"
    rally = "/api/rally/match"
    with TestClient(server.app, headers={"X-Volley": "local"}) as client:
        with monkeypatch.context() as failed:
            failed.setattr(
                server.queue, "submit", Mock(side_effect=RuntimeError("busy"))
            )
            assert client.post(url).status_code == 503
            assert "poseJob" not in client.get(rally).json()
        job = client.post(url).json()
        assert job["status"] == "queued"
        assert client.post(url).json() == job
        assert client.get(rally).json()["poseJob"] == job["key"]
        assert len(pending) == 1
        pending.pop()()
        assert client.get("/api/jobs/" + job["key"]).json()["status"] == "done"
        loaded = client.get(rally).json()
        assert "poseJob" not in loaded and loaded["poses"] == poses

        cache = tmp_path / "match.pose.json"
        original_poses = cache.read_bytes()
        cache.write_bytes(original_poses.replace(b'"RTMPose-s"', b"NaN"))
        assert client.get(rally).json()["poses"] is None
        cache.write_bytes(original_poses)

        clip.write_bytes(b"new clip")
        assert client.get(rally).json()["poses"] is None
        retry = client.post(url).json()
        clip.write_bytes(b"changed while queued")
        pending.pop()()
        assert client.get("/api/jobs/" + retry["key"]).json()["status"] == "error"
        assert client.get(rally).json()["poses"] is None
    assert archive.read_bytes() == original
