"""Local-only HTTP server for VolleyLab. Run with the supplied launcher."""

import hashlib
import logging
import os
import shutil
import threading
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, FiniteFloat
from starlette.middleware.trustedhost import TrustedHostMiddleware

from volley.contacts import contact_candidates
from volley.depth import annotate
from volley.engine import ROOT, WORK, analyze, frame_count, prepare, save, transcode
from volley.geometry import calibrate
from volley.identity import crossing_checks
from volley.instance import library_id
from volley.library import KEY, SUFFIX, read_json, read_rally, recent, summaries
from volley.model import POSE
from volley.pose import analyze_poses, has_observations, valid_poses
from volley.review import Review
from volley.video import open_video

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
)
jobs = {}
queue = ThreadPoolExecutor(max_workers=1)
# Only the form that uploaded a clip can discard it before its first saved analysis.
drafts: dict[Path, uuid.UUID] = {}
in_use: set[Path] = set()
uploads_lock = threading.Lock()
review_lock = threading.Lock()
pose_lock = threading.Lock()
PORT = int(os.getenv("VOLLEY_PORT", "8946"))
logger = logging.getLogger(__name__)


@app.middleware("http")
async def local(request, call_next):
    if request.method == "POST" and request.headers.get("x-volley") != "local":
        return Response(status_code=403)
    response = await call_next(request)
    if request.url.path == "/":
        response.headers["X-VolleyLab"] = library_id(WORK)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


def path_for(key, ext):
    if not KEY.fullmatch(key):
        raise HTTPException(400, "Nom de séquence incorrect.")
    path = WORK / (key + ext)
    if not path.is_file():
        raise HTTPException(404, "Séquence introuvable.")
    return path


@app.get("/api/library")
def library():
    return list(summaries(WORK))


def load_rally(key):
    try:
        data = read_rally(path_for(key, SUFFIX))
        if not data.get("imageOnly") and not data.get("synthetic"):
            data["identityChecks"] = crossing_checks(data["players"], data["fps"])
        return data
    except (ValueError, OSError) as exc:
        raise HTTPException(422, "Cette analyse est incomplète ou illisible.") from exc


@app.post("/api/review/{key}")
def save_review(key: str, review: Review):
    data = load_rally(key)
    path = WORK / f"{key}.review.json"
    try:
        review.check(data)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    with review_lock:
        try:
            current = Review.read(path, data)
        except (ValueError, OSError) as exc:
            raise HTTPException(
                409, "Annotations illisibles. Fichier conservé."
            ) from exc
        if current.revision != review.revision:
            raise HTTPException(
                409, "Annotations modifiées ailleurs. Recharge la séquence."
            )
        review.revision += 1
        review.contacts.sort(key=lambda c: c.frame)
        save(review.model_dump(), path)
    return review


@app.get("/api/rally/{key}")
def rally(key: str):
    data = load_rally(key)
    try:
        data["review"] = Review.read(WORK / f"{key}.review.json", data).model_dump()
    except (ValueError, OSError):
        data["review"] = None
        logger.warning("Cannot load annotations for %s", key)
    for view in data["views"]:
        media = WORK / (view["key"] + ".mp4")
        if "mediaFps" not in view and media.is_file():
            try:
                with open_video(media) as clip:
                    view["mediaFps"] = clip.rate
            except (ValueError, cv2.error, OSError):
                logger.warning("Cannot read video rate for %s", media.name)
    annotate(data)
    if not data.get("imageOnly") and not data.get("synthetic"):
        if len(data["views"]) > 1:
            data["contactCandidates"] = contact_candidates(data)
    if not data.get("synthetic"):
        data["poses"] = saved_poses(key, data)
        task = jobs.get("pose-" + key)
        if task and task["status"] in ("queued", "running"):
            data["poseJob"] = task["key"]
    try:
        return JSONResponse(data)
    except ValueError as exc:
        raise HTTPException(
            422, "Cette analyse contient des données illisibles."
        ) from exc


def pose_signature(key, data):
    digest = hashlib.sha256((WORK / (key + SUFFIX)).read_bytes())
    for view in data["views"]:
        stat = (WORK / (view["key"] + ".mp4")).stat()
        digest.update(f"{stat.st_size}/{stat.st_mtime_ns};".encode())
    return digest.hexdigest()


def saved_poses(key, data):
    path = WORK / (key + ".pose.json")
    if not path.is_file():
        return None
    try:
        saved = read_json(path)
        if saved["source"] == pose_signature(key, data) and valid_poses(
            saved["poses"], data
        ):
            poses = saved["poses"]
            if not has_observations([poses["space"]]):
                poses["space"] = {}
            return poses
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        logger.warning("Ignoring unreadable pose data for %s", key)
    return None


def submit_job(job, run, pending=()):
    # ThreadPoolExecutor can enqueue the callback before worker startup fails.
    def dispatch():
        if job["status"] == "queued":
            run()

    try:
        queue.submit(dispatch)
    except Exception as exc:
        job["status"] = "error"
        if pending:
            with uploads_lock:
                in_use.difference_update(pending)
        logger.exception("Could not queue job %s", job["key"])
        raise HTTPException(
            503, "Impossible de lancer le calcul. Réessaie dans un instant."
        ) from exc
    jobs[job["key"]] = job
    return job.copy()


@app.post("/api/poses/{key}")
def start_poses(key: str):
    data = load_rally(key)
    if data.get("synthetic"):
        raise HTTPException(
            400, "Choisis une vidéo de match pour estimer les articulations."
        )
    if not POSE.is_file():
        raise HTTPException(
            409,
            "Installe le modèle local avec « uv run --locked python -m volley.model --pose ».",
        )
    for view in data["views"]:
        path_for(view["key"], ".mp4")
    task = "pose-" + key
    job = dict(key=task, status="queued", progress=0)

    def run():
        try:
            job["status"] = "running"
            annotate(data)
            poses = analyze_poses(
                data, WORK, lambda p: job.update(progress=round(p * 100))
            )
            if not has_observations(poses["views"]):
                raise ValueError(
                    "Aucune posture suffisamment visible dans cet extrait."
                )
            if signature != pose_signature(key, data):
                raise ValueError("La séquence a changé pendant le calcul. Recharge-la.")
            save(dict(source=signature, poses=poses), WORK / (key + ".pose.json"))
            job.update(status="done", progress=100)
        except (ValueError, FileNotFoundError) as error:
            job.update(status="error", detail=str(error))
        except Exception:
            logger.exception("Pose estimation for %s failed", key)
            job.update(status="error", detail="Calcul des articulations interrompu.")

    with pose_lock:
        previous = jobs.get(task)
        if previous and previous["status"] in ("queued", "running"):
            return previous.copy()
        signature = pose_signature(key, data)
        return submit_job(job, run)


@app.get("/api/media/{key}")
def media(key: str):
    return FileResponse(path_for(key, ".mp4"), media_type="video/mp4")


@app.get("/api/frame/{key}")
def frame(key: str, t: FiniteFloat):
    try:
        with open_video(path_for(key, ".mp4")) as clip:
            img = clip.at(t)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if img is None:
        raise HTTPException(400, "Image indisponible.")
    return Response(
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tobytes(),
        media_type="image/jpeg",
    )


@app.post("/api/upload")
def upload(
    file: UploadFile,
    offset: float = 0,
    length: float = 120,
    x_import: Annotated[uuid.UUID | None, Header()] = None,
):
    if not (0 <= offset < 86400 and 0.125 <= length <= 120):
        raise HTTPException(400, "Vérifie le début et la durée de l’extrait.")
    if file.size is None or file.size > 600 * 1024 * 1024:
        raise HTTPException(400, "Limite de 600 Mo par extrait.")
    key = uuid.uuid4().hex
    try:
        with TemporaryDirectory(dir=WORK) as folder:
            source = Path(folder) / "original"
            video = Path(folder) / "clip.mp4"
            with source.open("wb") as out:
                shutil.copyfileobj(file.file, out)
            transcode(source, video, offset=offset, duration=length)
            metadata = prepare(video)
            path = WORK / (key + ".mp4")
            with uploads_lock:
                video.replace(path)
                if x_import is not None:
                    drafts[path] = x_import
        return dict(key=key, start=0, offset=offset, **metadata)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/discard")
def discard(x_import: Annotated[uuid.UUID, Header()]):
    with uploads_lock:
        paths = [
            p for p, owner in drafts.items() if owner == x_import and p.parent == WORK
        ]
        if in_use.intersection(paths):
            raise HTTPException(409, "Une analyse utilise encore cet import.")
        if not paths:
            return {"discarded": 0}
        # A replay can also have been saved by another server on this PC.
        used = {v["key"] for _, data in recent(WORK) for v in data["views"]}
        removed = 0
        for path in paths:
            if path.stem in used:
                del drafts[path]
                continue
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                raise HTTPException(
                    409, "Vidéo encore ouverte. Réessaie dans un instant."
                ) from exc
            del drafts[path]
            removed += 1
    return {"discarded": removed}


class Source(BaseModel):
    key: str
    offset: float = Field(default=0, ge=0, lt=86400)
    ref: float = Field(ge=0, le=121)
    start: float = Field(ge=0, le=120)
    points: list[tuple[float, float] | None] = Field(max_length=10)
    fixed: bool = False
    flip: bool = False
    autoOrient: bool = True


class Project(BaseModel):
    name: str = Field(max_length=90, min_length=1)
    views: list[Source] = Field(min_length=1, max_length=4)
    duration: float = Field(gt=0, le=60)
    fps: int = Field(ge=6, le=24)
    imageOnly: bool = False
    automatic: bool = False


@app.post("/api/prepare/{key}")
def retry(key: str, start: float = 0, duration: float = 25):
    if not (0 <= start < 120 and 0 < duration <= 60):
        raise HTTPException(400, "Intervalle de recherche invalide.")
    try:
        return prepare(path_for(key, ".mp4"), start, duration)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


def validate_sources(project: Project) -> bool:
    """Validate the shared interval, returning whether to track in image space."""
    if (project.imageOnly or project.automatic) and len(project.views) != 1:
        raise ValueError("Aligne les repères et le début des différentes vues.")
    n = frame_count(project.duration, project.fps)
    for view in project.views:
        with open_video(path_for(view.key, ".mp4")) as clip:
            last = clip.index(view.start + (n - 1) / project.fps)
            if (
                view.start + project.duration > clip.duration + 0.025
                or view.ref >= clip.duration
                or last >= clip.count
            ):
                raise ValueError("La durée dépasse la plage commune.")
        if project.imageOnly:
            continue
        try:
            calibrate(view.points, 1280, 720)
        except (ValueError, cv2.error, np.linalg.LinAlgError) as e:
            if project.automatic:
                return True
            raise ValueError(
                str(e) if isinstance(e, ValueError) else "Vérifie les repères."
            ) from e
    return project.imageOnly


@app.post("/api/analyze")
def start(project: Project):
    with uploads_lock:
        try:
            image_only = validate_sources(project)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        pending = drafts.keys() & {WORK / (v.key + ".mp4") for v in project.views}
        if in_use.intersection(pending):
            raise HTTPException(409, "Analyse de cet import déjà en cours.")
        in_use.update(pending)
    key = uuid.uuid4().hex
    job = dict(status="queued", progress=0, key=key)

    def run():
        try:
            job["status"] = "running"
            result = analyze(
                [s.model_dump() for s in project.views],
                project.name,
                project.duration,
                project.fps,
                lambda p: job.update(progress=round(p * 100)),
                adaptive_ball=True,
                image_only=image_only,
                automatic=project.automatic,
            )
            if not any(any(player["path"]) for player in result["players"]) and not any(
                any(v["ball"]) for v in result["views"]
            ):
                raise ValueError(
                    "Aucune personne ni trajectoire de ballon détectée. Essaie un autre passage."
                )
            save(result, WORK / (key + SUFFIX))
            with uploads_lock:
                for path in pending:
                    drafts.pop(path)
                job.update(status="done", progress=100)
        except (ValueError, FileNotFoundError) as e:
            job.update(status="error", detail=str(e))
        except Exception:
            logger.exception("Analysis %s failed", key)
            job.update(
                status="error",
                detail="Erreur d’analyse. Consulte le journal du serveur.",
            )
        finally:
            with uploads_lock:
                in_use.difference_update(pending)

    return submit_job(job, run, pending)


@app.get("/api/jobs/{key}")
def get_job(key: str):
    if key not in jobs:
        raise HTTPException(404, "Analyse introuvable.")
    return jobs[key].copy()


if (ROOT / "dist/index.html").is_file():
    app.mount("/", StaticFiles(directory=ROOT / "dist", html=True), name="app")
else:

    @app.get("/")
    def missing_frontend():
        return Response(
            "Interface absente. Exécute npm ci puis npm run build et redémarre le serveur.",
            status_code=503,
            media_type="text/plain",
        )


if __name__ == "__main__":
    import sys

    if "--open" in sys.argv:
        threading.Timer(
            1.7, lambda: webbrowser.open(f"http://127.0.0.1:{PORT}/")
        ).start()
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
