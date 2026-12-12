"""Install verified YOLOX or RTMPose weights outside the analysis server."""

import argparse
import hashlib
import shutil
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from . import ROOT

MODEL = ROOT / "models/yolox.onnx"
URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/object_detection_yolox/object_detection_yolox_2022nov.onnx"
)
SHA256 = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"

POSE = ROOT / "models/rtmpose-s.onnx"
POSE_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip"
)
POSE_SHA256 = "9aeb635b83f86aea45cf45d85798f7eba1a162de8e0d721c44e54fe5eebaf47d"


def verify(path: Path, expected: str | None = None) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != (expected or SHA256):
            raise ValueError(f"Empreinte SHA-256 incorrecte pour {path.name}.")


def install(destination: Path | None = None, *, pose: bool = False) -> None:
    default, url, digest = (
        (POSE, POSE_URL, POSE_SHA256) if pose else (MODEL, URL, SHA256)
    )
    if destination is None:
        destination = default
    if destination.exists():
        verify(destination, digest)
        return
    destination.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with urlopen(url, timeout=60) as response, partial.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        if pose:
            with ZipFile(partial) as archive:
                members = [
                    name
                    for name in archive.namelist()
                    if name.endswith("/end2end.onnx")
                ]
                if len(members) != 1:
                    raise ValueError(
                        "L’archive RTMPose doit contenir un seul fichier end2end.onnx."
                    )
                weights = archive.read(members[0])
            partial.write_bytes(weights)
        verify(partial, digest)
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pose", action="store_true", help="Installer RTMPose pour les articulations"
    )
    pose = parser.parse_args().pose
    path = POSE if pose else MODEL
    try:
        install(pose=pose)
    except (OSError, ValueError, BadZipFile) as error:
        sys.exit(f"Installation interrompue. {error}")
    print(f"Modèle vérifié dans {path}")
