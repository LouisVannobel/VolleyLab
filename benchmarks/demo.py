"""Generate a small two-camera replay locally, without footage or inference."""

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from volley.ball import multi_ball
from volley.engine import WORK, save, transcode
from volley.geometry import landmarks, project

from .sync import FPS, IMPACTS, camera, synthetic_rally


def players(n):
    """Interpolate court positions at the eight touches of the synthetic rally."""
    times = [touch[0] for touch in IMPACTS]
    samples = np.arange(n) / FPS
    offsets = np.array(
        [
            [0, 0],
            [0.2, 0.4],
            [0.8, 0],
            [0.3, 0.6],
            [0, 0.8],
            [-0.5, 0],
            [-0.6, -0.5],
            [0, -0.7],
        ]
    )
    touches = ("B4", "A5", "A2", "A3", "B6", "B2", "B1", None)
    for side, sign in (("A", -1), ("B", 1)):
        for i in range(6):
            label = f"{side}{i + 1}"
            x = 1.6 if i < 3 else 6
            y = (i % 3 - 1) * 2.9
            positions = np.array([x * sign, y]) + offsets * (0.8 + i / 10)
            for k, player in enumerate(touches):
                if player == label:
                    positions[k] = IMPACTS[k][1:3]
            path = np.column_stack(
                [np.interp(samples, times, axis) for axis in positions.T]
            )
            yield dict(id=label, path=[[*point, 1] for point in path.round(3).tolist()])


def build_rally():
    truth = synthetic_rally()
    n = len(truth)
    cameras = [camera([-12, 17, 9]), camera([14, 16, 10])]
    views = []
    for i, cam in enumerate(cameras, 1):
        pixels = project(cam.P, truth).round(2).tolist()
        views.append(
            dict(
                key=f"demo{i}",
                start=0,
                ref=0,
                fixed=True,
                weak=False,
                coverage=1.0,
                error=0.0,
                points=project(cam.H, landmarks()).round(2).tolist(),
                matrices=[cam.P.tolist()] * n,
                ball=[[*p, 1] for p in pixels],
            )
        )
    # Exercise the same ray intersection used on imported matches.
    ball = multi_ball([[cam] * n for cam in cameras], [v["ball"] for v in views])
    return dict(
        name="Simulation · Service et attaque",
        synthetic=True,
        n=n,
        fps=FPS,
        net=2.43,
        credit="Données simulées",
        preview=68,
        players=list(players(n)),
        views=views,
        ball=ball,
        notes="Positions des joueurs simulées. Ballon triangulé à partir de deux projections synthétiques.",
        events=[
            [round(impact[0] * FPS), name]
            for impact, name in zip(
                IMPACTS,
                (
                    "Service",
                    "Réception",
                    "Passe",
                    "Attaque",
                    "Défense",
                    "Passe",
                    "Attaque",
                    "Au sol",
                ),
                strict=True,
            )
        ],
    )


def render(view, tracks, destination: Path):
    floor = np.array(view["matrices"][0])[:, [0, 1, 3]]
    court = np.rint(view["points"]).astype(np.int32)
    base = np.full((720, 1280, 3), (55, 46, 28), np.uint8)
    cv2.fillConvexPoly(base, court[:4], (110, 82, 45), cv2.LINE_AA)
    cv2.polylines(base, [court[:4]], True, (255, 255, 255), 2, cv2.LINE_AA)
    for line in court[4:].reshape(-1, 2, 2):
        cv2.polylines(base, [line], False, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        base,
        "SIMULATION",
        (55, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    dots = [
        (
            project(floor, np.array(p["path"])[:, :2]).round().astype(int),
            (255, 181, 105) if p["id"].startswith("A") else (106, 121, 255),
        )
        for p in tracks
    ]
    avi = destination.with_suffix(".avi")
    writer = cv2.VideoWriter(
        str(avi), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (1280, 720)
    )
    try:
        if not writer.isOpened():
            raise RuntimeError("Encodeur MJPEG indisponible.")
        for k, (x, y, _) in enumerate(view["ball"]):
            frame = base.copy()
            for path, color in dots:
                cv2.circle(frame, tuple(path[k]), 13, color, -1, cv2.LINE_AA)
            cv2.circle(frame, (round(x), round(y)), 7, (70, 220, 255), -1, cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()
    transcode(avi, destination)


def generate(directory: Path = WORK):
    directory.mkdir(exist_ok=True, parents=True)
    data = build_rally()
    files = [directory / (v["key"] + ".mp4") for v in data["views"]]
    metadata = directory / "demo.rally.json"
    if any(p.exists() for p in [metadata, *files]):
        raise FileExistsError("Fichiers de démo déjà présents. Aucun fichier remplacé.")
    with TemporaryDirectory(dir=directory) as tmp:
        for view, path in zip(data["views"], files, strict=True):
            render(view, data["players"], Path(tmp) / path.name)
        for path in files:
            (Path(tmp) / path.name).rename(path)
        save(data, metadata)


if __name__ == "__main__":
    try:
        generate()
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print("Démo disponible dans Séquences.")
