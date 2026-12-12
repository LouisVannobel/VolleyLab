"""Import clips, calibrate views and reconstruct short volleyball rallies."""

import json
import subprocess
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from . import ROOT
from .adaptive import select_detector
from .ball import candidates, multi_ball, select_path
from .court import locate
from .depth import annotate
from .detect import Detector, features, match_points, warp
from .extra_view import strengthen
from .flight import fit_view
from .geometry import Camera, calibrate, landmarks, project
from .identity import crossing_checks
from .image_tracks import analyze_image
from .library import recent
from .multi_search import fill as fill_multiview
from .multi_search import reject_outliers
from .orientation import align_views
from .timing import timing_warnings
from .tracks import fuse, observations, remove_stationary_officials, track
from .video import open_video

WORK = ROOT / "work"
WORK.mkdir(exist_ok=True)
cv2.setNumThreads(3)


def _ffmpeg(args):
    try:
        return subprocess.run(args, check=False, capture_output=True, timeout=240)
    except FileNotFoundError as exc:
        raise ValueError("FFmpeg est introuvable. Ajoute ffmpeg au PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError(
            "Conversion interrompue après 4 minutes. Essaie un extrait plus court."
        ) from exc


_FFMPEG_INPUT = ("ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y")
_H264 = "-c:v libx264 -preset veryfast -threads 4 -g 24 -crf 17 -pix_fmt yuv420p -movflags +faststart".split()


def transcode(source, destination, offset=0, duration=120):
    scale = "scale=1280:720:force_original_aspect_ratio=decrease:force_divisible_by=2"
    filters = "pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24"
    inputs = [*_FFMPEG_INPUT, "-ss", str(offset), "-i", str(source)]
    stream = ["-map", "0:v:0", "-an", "-t", str(duration), "-vf"]
    for sar in (":reset_sar=1", ""):
        result = _ffmpeg(
            [*inputs, *stream, f"{scale}{sar},{filters}", *_H264, str(destination)]
        )
        if result.returncode == 0:
            return
        # Older versions of FFmpeg do not support reset_sar on scale.
        if b"reset_sar" not in result.stderr:
            break
    raise ValueError("Impossible de convertir ce fichier vidéo avec FFmpeg.")


def confirmed(samples):
    """Confirm a court using a distinct frame and independent image registration."""
    for best, img, cam in samples[:3]:
        if best["score"] < 0.50 or cam.error > 10:
            continue
        reference = features(img)
        corners = project(cam.H, landmarks()[:4])
        for other, frame, alt in sorted(
            samples, key=lambda a: -abs(a[0]["ref"] - best["ref"])
        ):
            if other["ref"] == best["ref"] or other["score"] < 0.4:
                continue
            matrix = warp(reference, features(frame))
            if matrix is None:
                continue
            # Reversing the axes may exchange corner labels in a head-on view.
            a, b = project(matrix, corners), project(alt.H, landmarks()[:4])
            error = np.linalg.norm(a[:, None] - b[None, :], axis=2)
            if max(error.min(0).max(), error.min(1).max()) <= 24:
                return best
    return None


def prepare(path, start=0.0, duration=25.0):
    best = None
    samples = []
    with open_video(path) as clip:
        if not 0 <= start < clip.duration or duration <= 0:
            raise ValueError("Choisis un début situé à l’intérieur de la vidéo.")
        for t, img in clip.samples(start, duration, 11):
            points, quality = locate(img)
            sample = dict(
                ref=t,
                points=points,
                score=round(quality, 4),
                duration=round(clip.duration, 4),
            )
            if points:
                try:
                    camera = calibrate(points, img.shape[1], img.shape[0])
                except (ValueError, cv2.error, np.linalg.LinAlgError):
                    continue
                samples.append((sample, img, camera))
            if best is None or quality > best["score"]:
                best = sample
    if not best:
        raise ValueError("Choisis un début situé à l’intérieur de la vidéo.")
    validated = confirmed(sorted(samples, key=lambda x: -x[0]["score"]))
    if validated:
        return dict(validated, automatic=True)
    cached = matching_reference(path, start, duration)
    if cached:
        best.update(cached)
    best["automatic"] = bool(best.get("matched"))
    return best


def _reference_views():
    """Only reuse footage with a previous court calibration."""
    for _, data in recent(WORK, limit=10):
        if data.get("imageOnly") or data.get("synthetic"):
            continue
        for src in data["views"]:
            if not src.get("points") or "ref" not in src:
                continue
            media = WORK / (src["key"] + ".mp4")
            if not media.is_file():
                continue
            try:
                with open_video(media) as clip:
                    frame = clip.at(src["ref"])
            except ValueError:
                continue
            if frame is not None:
                yield features(frame), src["points"]


def _match_court(reference, current, landmarks):
    # Reusing a different recording requires stronger evidence than tracking a pan.
    matched = match_points(reference, current, ratio=0.65, minimum=65)
    if matched is None:
        return None
    old, new = matched
    matrix, mask = cv2.findHomography(old, new, cv2.RANSAC, 2.4)
    if matrix is None or mask.sum() < 55 or mask.mean() < 0.50:
        return None
    region = new[mask.ravel() == 1]
    width, height = current.size
    if cv2.contourArea(cv2.convexHull(region)) < width * height * 0.13:
        return None
    points = [project(matrix, p)[0].round(2).tolist() if p else None for p in landmarks]
    try:
        camera = calibrate(points, width, height)
    except (cv2.error, ValueError, np.linalg.LinAlgError):
        return None
    if camera.error > 12 or camera.weak:
        return None
    return dict(
        points=points, score=round(float(mask.sum()) / len(reference.points), 4)
    )


def matching_reference(path, start, duration):
    refs = list(_reference_views())
    if not refs:
        return None
    best = None
    with open_video(path) as clip:
        for t, img in clip.samples(start, duration, 4):
            current = features(img)
            if len(current.points) < 60:
                continue
            for reference, points in refs:
                match = _match_court(reference, current, points)
                if match and (best is None or match["score"] > best["score"]):
                    best = dict(match, ref=t, matched=True)
            if best and best["score"] > 0.40:
                break
    return best


def analyze_view(src, n, fps, det, callback, quality, *, single=False):
    path = WORK / (src["key"] + ".mp4")
    with open_video(path) as clip:
        anchor = clip.at(src["ref"])
        if anchor is None:
            raise ValueError("Image de référence illisible.")
        camera = calibrate(src["points"], anchor.shape[1], anchor.shape[0])
        reference = None if src.get("fixed") else features(anchor)
        if src.get("flip"):
            camera.H[:, :2] *= -1
            camera.P[:, :2] *= -1
        tracks, balls, transforms, cameras = [], [], [], []
        last = None
        previous = None
        for k, frame in enumerate(clip.frames(src.get("start", 0), n, fps)):
            matrix = None
            if frame is not None:
                matrix = (
                    np.eye(3) if reference is None else warp(reference, features(frame))
                )
            if matrix is None:
                cameras.append(None)
                transforms.append(None)
                tracks.append([])
                balls.append([])
                previous = last = None
            else:
                cam = Camera(
                    matrix @ camera.H, matrix @ camera.P, camera.error, camera.weak
                )
                people, objects = det(frame, quality)
                for x, y, radius in src.get("exclude", []):
                    xy = project(matrix, [x, y])[0]
                    people = people[np.linalg.norm(people[:, :2] - xy, axis=1) > radius]
                tracks.append(observations(cam, people, frame, single=single))
                motion = matrix @ np.linalg.inv(last) if last is not None else None
                balls.append(candidates(objects, frame, previous, motion))
                cameras.append(cam)
                transforms.append(matrix)
                previous, last = frame, matrix
            callback(k + 1)
    ball = select_path(balls, transforms, fps)
    info = dict(
        key=src["key"],
        mediaFps=clip.rate,
        start=src.get("start", 0),
        ref=src["ref"],
        points=src["points"],
        error=round(camera.error, 2),
        weak=camera.weak,
        coverage=round(sum(c is not None for c in cameras) / n, 4),
        ball=ball,
        matrices=[c.P.round(6).tolist() if c else None for c in cameras],
    )
    return tracks, cameras, info


def analyze(
    sources,
    name,
    duration,
    fps=12,
    callback=lambda p: None,
    quality=1,
    detector=None,
    *,
    adaptive_ball=False,
    image_only=False,
    automatic=False,
):
    """Try court tracking once, falling back to pixels only for an automatic single view."""
    n = frame_count(duration, fps)
    if (image_only or automatic) and len(sources) != 1:
        raise ValueError("Le mode automatique traite une seule vue à la fois.")
    det = detector or Detector()
    start = 0.0
    if not image_only:
        weight = 0.9 if automatic else 1.0
        result = _track_court(
            sources,
            name,
            n,
            fps,
            det,
            quality,
            adaptive_ball,
            lambda p: callback(weight * p),
        )
        if automatic:
            image_only = not _court_visible(result)
            start = weight
            if not image_only:
                callback(1.0)
    if image_only:
        src = sources[0]
        result = analyze_image(
            WORK / (src["key"] + ".mp4"),
            src,
            name,
            n,
            fps,
            det,
            lambda p: callback(start + (1 - start) * p),
            quality,
            adaptive_ball,
        )
    for view, source in zip(result["views"], sources, strict=True):
        view["offset"] = source.get("offset", 0)
    return note_detectors(result) if adaptive_ball else result


def frame_count(duration, fps):
    # Input durations can be rounded to four decimal places at 24 fps.
    count = int(np.floor(duration * fps + 0.0013))
    if count < 3:
        raise ValueError("L’intervalle commun est trop court.")
    return count


def _court_visible(result):
    """Require calibration in 55% of frames and three direct detections in 35%."""
    if result["views"][0]["coverage"] < 0.55:
        return False
    paths = [pl["path"] for pl in result["players"]]
    counts = [
        sum(bool(p and p[2]) for p in frame) for frame in zip(*paths, strict=True)
    ]
    return sum(count >= 3 for count in counts) >= 0.35 * result["n"]


def _track_court(sources, name, n, fps, det, quality, adaptive_ball, callback):
    raw, cameras, views = [], [], []
    revisit = adaptive_ball and len(sources) >= 2 and fps >= 8
    initial = 0.96 if revisit else 1.0
    weight = (0.9 if adaptive_ball and fps == 24 else 1.0) * initial
    for i, src in enumerate(sources):
        tracks, cams, info = analyze_view(
            src,
            n,
            fps,
            det,
            lambda k, i=i: callback(weight * (i * n + k) / (n * len(sources))),
            quality,
            single=len(sources) == 1,
        )
        if any(len(row) for row in tracks):
            info["excludedOfficials"] = remove_stationary_officials(tracks, cams, fps)
        raw.append(tracks)
        cameras.append(cams)
        views.append(info)
    orientation = align_views(raw, cameras, views, sources, fps)
    spatial_teams = []
    players = track(
        [fuse(group) for group in zip(*raw, strict=True)],
        fps,
        single_view=cameras[0] if len(cameras) == 1 else None,
        spatial_teams=spatial_teams,
    )
    if adaptive_ball:
        for i, view in enumerate(views):
            views[i] = select_detector(
                WORK / (view["key"] + ".mp4"),
                view,
                fps,
                players=players,
                single=len(views) == 1,
            )
            if fps == 24:
                callback(initial * (0.90 + 0.10 * (i + 1) / len(views)))
    ball = multi_ball(cameras, [v["ball"] for v in views])
    reject_outliers(ball, fps)
    warnings = timing_warnings(views) if len(views) > 1 else []
    if revisit and not warnings:
        ball = fill_multiview(
            ball,
            cameras,
            views,
            fps,
            WORK,
            lambda p: callback(initial + (0.02 if len(views) >= 3 else 0.04) * p),
        )
    if len(views) == 1 and not views[0]["weak"]:
        ball, _, _ = fit_view(views[0], fps)
    result = dict(
        name=name,
        fps=fps,
        n=n,
        players=players,
        spatialTeams=spatial_teams,
        ball=ball,
        views=views,
        events=[],
        engine=det.provider,
        net=2.43,
    )
    if orientation:
        result["orientation"] = orientation
    if checks := crossing_checks(players, fps):
        result["identityChecks"] = checks
    if len(views) > 1:
        annotate(result, warnings=warnings)
        if revisit:
            strengthen(result, cameras, WORK)
            callback(1.0)
    return result


def note_detectors(result):
    views = result["views"]
    notes = [result.get("notes", "")]
    if (
        len(views) == 1
        and not result.get("imageOnly")
        and "ball" in result
        and any(
            p and not b for p, b in zip(views[0]["ball"], result["ball"], strict=True)
        )
    ):
        notes.append(
            "La profondeur du ballon reste indéterminée sur une partie du trajet. "
            "Les pointages en pixels restent visibles en vidéo."
        )
    if result.get("ballRefinements"):
        notes.append(
            "Certaines positions ont été recalculées avec des vues supplémentaires. Le JSON conserve les positions initiales."
        )
    if len(views) >= 3:
        notes.append(
            "Les positions confirmées par plusieurs caméras sont prioritaires. Les croisements au filet restent ambigus."
        )
    if any(v.get("excludedOfficials") for v in views):
        notes.append(
            "Le filtre des arbitres peut aussi écarter un joueur immobile près du terrain."
        )
    selected = [
        str(i) for i, v in enumerate(views, 1) if v.get("ballDetector") == "adaptive"
    ]
    if selected:
        label = "Caméra" if len(selected) == 1 else "Caméras"
        notes.append(
            f"{label} {', '.join(selected)} · Le suivi par couleur et mouvement cible les ballons jaunes. Vérifie les pointages en vidéo."
        )
    if any(v.get("ballDetector") == "motion" for v in views):
        notes.append(
            "Suivi expérimental « Mouvement et contraste ». Vérifie les pointages en vidéo."
        )
    if any(v.get("ballFusion") for v in views):
        notes.append(
            "Le suivi par mouvement complète les détections par couleur. La hauteur reste estimée en vue unique."
        )
    recovered = sum(len(v.get("ballSearch", [])) for v in views)
    if recovered:
        notes.append(
            f"La recherche près des arcs de vol a retrouvé {recovered} pointage{'s' if recovered > 1 else ''}. Le flou peut décaler les positions."
        )
    if len(views) > 1 and any(p and p[3] == "guided" for p in result["ball"]):
        notes.append(
            "Les points orange signalent des triangulations aidées par un arc de vol. Vérifie la synchronisation lors des contacts."
        )
    if any(v.get("ballFallbackUnavailable") for v in views):
        notes.append(
            "Le premier suivi a été conservé sur les vues où le second passage a échoué."
        )
    if any(v.get("rejectedNearFeet") for v in views):
        notes.append("Le filtre des chaussures peut aussi écarter un ballon très bas.")
    if any(notes):
        result["notes"] = " ".join(filter(None, notes))
    return result


def save(result, path):
    """Replace one completed archive without sharing partial files across writers."""
    path = Path(path)
    content = json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")
    stream = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(content)
        # Windows can refuse replacement while another process closes the file.
        for delay in (0.01, 0.03, 0.09):
            try:
                tmp.replace(path)
                return
            except PermissionError:
                time.sleep(delay)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
