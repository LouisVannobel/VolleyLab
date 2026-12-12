import hashlib
import os

from . import ROOT


def _backend_id():
    digest = hashlib.sha256((ROOT / "server.py").read_bytes())
    for path in sorted((ROOT / "volley").glob("*.py")):
        digest.update(path.read_bytes())
    return digest.digest()


_BUILD = _backend_id()


def library_id(folder):
    """Distinguish servers with the same page but different data or loaded code."""
    location = os.path.normcase(folder.resolve())
    return hashlib.sha256(_BUILD + os.fsencode(location)).hexdigest()
