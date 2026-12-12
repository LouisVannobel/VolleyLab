"""Open the local build, reusing an existing server when available."""

import socket
import threading
import time
import urllib.request
import webbrowser
from http.client import HTTPException
from pathlib import Path

from volley import ROOT
from volley.instance import library_id

INDEX = Path(__file__).resolve().parent / "dist" / "index.html"
HOST = "127.0.0.1"


def is_volleylab(url, directory=ROOT / "work"):
    """Probe the built page without reading every saved match."""
    try:
        page = INDEX.read_bytes()
        with urllib.request.urlopen(url, timeout=2) as response:
            return (
                response.headers.get("X-VolleyLab") == library_id(directory)
                and bool(page)
                and response.read(len(page) + 1) == page
            )
    except (OSError, HTTPException):
        return False


def _available(port):
    with socket.socket() as sock:
        try:
            sock.bind((HOST, port))
        except OSError:
            return False
        return True


def choose_port():
    """Prefer a running instance even if a lower port has since become free."""
    first_free = None
    for port in range(8946, 8956):
        if _available(port):
            if first_free is None:
                first_free = port
        elif is_volleylab(f"http://{HOST}:{port}/"):
            return port, True
    if first_free is None:
        raise SystemExit("Aucun port disponible.")
    return first_free, False


if __name__ == "__main__":
    if not INDEX.is_file():
        raise SystemExit("Interface absente. Exécute npm ci puis npm run build.")
    port, running = choose_port()
    url = f"http://{HOST}:{port}/"
    if running:
        webbrowser.open(url)
        raise SystemExit(0)
    print("Chargement de VolleyLab...", flush=True)
    import uvicorn

    from server import app

    print("Garde cette fenetre ouverte pendant ton analyse.", url, flush=True)

    def open_browser():
        for _ in range(60):
            if is_volleylab(url):
                webbrowser.open(url)
                return
            time.sleep(0.2)

    threading.Thread(target=open_browser, daemon=True).start()
    uvicorn.run(app, host=HOST, port=port, log_level="warning")
