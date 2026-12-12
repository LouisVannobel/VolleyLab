"""Local replay files shared by the library and the camera matcher."""

import json
import logging
import math
import re
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)
KEY = re.compile(r"[a-z0-9]{1,40}")
SUFFIX = ".rally.json"
COURT_IDS = {f"{team}{i}" for team in "AB" for i in range(1, 7)}
IMAGE_IDS = {f"P{i}" for i in range(1, 13)}


def _finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON value: {token}")
    return value


def _valid_text(value):
    # JSON accepts unpaired surrogate escapes that the UTF-8 response cannot encode.
    return isinstance(value, str) and not re.search(r"[\ud800-\udfff]", value)


def _coordinates(values, dimensions):
    return len(values) == dimensions and all(
        type(v) in (int, float) and math.isfinite(v) for v in values
    )


def _valid_track(track, n, dimensions):
    if not isinstance(track, list) or len(track) != n:
        return False
    for point in track:
        if point is None:
            continue
        if not isinstance(point, list) or not _coordinates(point[:-1], dimensions):
            return False
        # A sample ends with a confidence, a detection flag or a source label.
        if not isinstance(point[-1], (int, float)) and not _valid_text(point[-1]):
            return False
    return True


def _valid_view(view, n):
    matrices = view["matrices"]
    if not KEY.fullmatch(view["key"]) or not _valid_track(view["ball"], n, 2):
        return False
    view.setdefault("start", 0)
    for field in ("start", "ref", "offset"):
        seconds = view.get(field, 0)
        if (
            type(seconds) not in (int, float)
            or not math.isfinite(seconds)
            or seconds < 0
        ):
            return False
    rate = view.get("mediaFps", 24)
    if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
        return False
    if any(p is not None and not _coordinates(p, 2) for p in view.get("points", [])):
        return False
    if not isinstance(matrices, list) or len(matrices) != n:
        return False
    available = [matrix for matrix in matrices if matrix is not None]
    if not available:
        return True
    projections = np.asarray(available)
    return (
        projections.shape == (len(available), 3, 4)
        and projections.dtype.kind in "fiu"
        and np.isfinite(projections).all()
    )


def _valid_player(player, n):
    path = player["path"]
    gaps = player.get("airborne", [])
    if not _valid_track(path, n, 2) or not isinstance(gaps, list):
        return False
    for point in path:
        if point is None:
            continue
        if point[2] not in (0, 1, "0", "1"):
            return False
        # Older archives can use booleans or text. Keep the CSV and UI in agreement.
        point[2] = int(point[2])
    for start, end in gaps:
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= n:
            return False
        if any(path[start:end]):
            return False
    return True


def _valid_orientation(orientation, count):
    if not isinstance(orientation, dict):
        return False
    available = set(range(2, count + 1))
    for field in ("rotated", "uncertain"):
        ids = orientation.get(field, [])
        if not isinstance(ids, list):
            return False
        for camera in ids:
            if type(camera) is not int or camera not in available:
                return False
            available.remove(camera)
    return True


def _valid_events(events, n):
    return isinstance(events, list) and all(
        isinstance(event, list)
        and len(event) == 2
        and type(event[0]) is int
        and 0 <= event[0] < n
        and _valid_text(event[1])
        for event in events
    )


def read_json(path: Path):
    return json.loads(
        path.read_bytes(), parse_constant=_finite_float, parse_float=_finite_float
    )


def read_rally(path: Path) -> dict:
    """Check the frame layout before exposing an archive or reusing its views."""
    data = read_json(path)
    try:
        n = data["n"]
        players = data["players"]
        expected = IMAGE_IDS if data.get("imageOnly") else COURT_IDS
        valid = (
            type(n) is int
            and n > 0
            and _valid_text(data["name"])
            and (data.get("credit") is None or _valid_text(data["credit"]))
            and type(data["fps"]) in (int, float)
            and math.isfinite(data["fps"])
            and data["fps"] > 0
            and math.isfinite(n / data["fps"])
            and _valid_events(data.setdefault("events", []), n)
            and _valid_track(data["ball"], n, 3)
            and 1 <= len(data["views"]) <= 4
            and _valid_orientation(data.get("orientation", {}), len(data["views"]))
            and all(_valid_view(v, n) for v in data["views"])
            and len(players) == len(expected)
            and {p["id"] for p in players} == expected
            and all(_valid_player(p, n) for p in players)
        )
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Invalid replay metadata") from exc
    if not valid:
        raise ValueError("Inconsistent replay metadata or track lengths")
    return data


def _entries(directory: Path):
    files = []
    for path in directory.glob("*" + SUFFIX):
        key = path.name.removesuffix(SUFFIX)
        if KEY.fullmatch(key):
            try:
                stat = path.stat()
                files.append((stat.st_mtime_ns, key, path, stat.st_size))
            except OSError as exc:
                logger.warning("Cannot inspect %s (%s)", path.name, exc)
    return sorted(files, reverse=True)


@lru_cache(maxsize=256)
def _summary(path, modified, size):
    data = read_rally(path)
    return dict(
        name=data["name"],
        duration=round(data["n"] / data["fps"], 2),
        views=len(data["views"]),
        imageOnly=data.get("imageOnly", False),
        source=data.get("credit", ""),
    )


def summaries(directory):
    for modified, key, path, size in _entries(directory):
        try:
            yield dict(key=key, **_summary(path, modified, size))
        except (OSError, ValueError) as exc:
            logger.warning("Skipping unreadable replay %s (%s)", path.name, exc)


def recent(directory: Path, limit: int | None = None) -> Iterator[tuple[str, dict]]:
    for _, key, path, _ in _entries(directory):
        if limit is not None and limit <= 0:
            break
        try:
            data = read_rally(path)
        except (OSError, ValueError) as exc:
            logger.warning("Skipping unreadable replay %s (%s)", path.name, exc)
            continue
        yield key, data
        if limit is not None:
            limit -= 1
