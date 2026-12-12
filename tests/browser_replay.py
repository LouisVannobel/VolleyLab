"""Opt-in browser regression. Build the client first and use a local Chrome."""

import csv
import os
import socket
from threading import Thread

import pytest
import uvicorn
from playwright.sync_api import expect, sync_playwright

import launch
import server
from benchmarks.demo import generate
from benchmarks.sync import FPS


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "WORK", tmp_path)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        local = uvicorn.Server(uvicorn.Config(server.app, log_level="warning"))
        thread = Thread(target=local.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{sock.getsockname()[1]}/"
        finally:
            local.should_exit = True
            thread.join(timeout=5)


def check_background_import(page):
    pending = []
    page.route("**/api/upload**", pending.append, times=1)
    page.route(
        "**/api/analyze",
        lambda route: route.fulfill(status=400, json={"detail": "Import invalide"}),
        times=1,
    )
    page.click("#firstImport")
    page.set_input_files(
        "#files", {"name": "demo.mp4", "mimeType": "video/mp4", "buffer": b"demo"}
    )
    with page.expect_request("**/api/upload**"):
        page.click("#auto")
    page.click("#close")
    expect(page.locator("#import")).to_be_disabled()
    page.click("#guide")
    pending[0].fulfill(json={"key": "demo", "points": [], "duration": 2})
    expect(page.locator("#notice")).to_contain_text("Import invalide")
    expect(page.locator("#import")).to_be_enabled()
    expect(page.locator("#modal h2")).to_have_text("Lire une analyse")


def check_annotations(page):
    page.click("#home")
    page.click("#forward")
    page.click("#contacts")
    page.select_option("#kind", "Passe")
    page.check("#uncertain")
    page.click("#reviewForm .accent")
    expect(page.locator("#contacts")).to_contain_text("Contacts · 1")
    page.click("#shirt")
    page.fill("#number", "8")
    page.click("#reviewForm .accent")
    expect(page.locator("#shirt")).to_have_text("N° 8")
    page.reload()
    page.click("#B")
    page.click('[data-id="B4"]')
    expect(page.locator("#shirt")).to_have_text("N° 8")
    expect(page.locator("#labels .selected")).to_have_text("B4 · 8")
    page.click("#contacts")
    page.get_by_role("button", name="0,04 s · Passe ?").click()
    expect(page.locator("#time")).to_have_value("1")
    page.click("#contacts")
    page.get_by_role("button", name="Retirer").click()
    expect(page.locator("#contacts")).to_have_text("Contacts")


def check_missing_camera(page):
    page.route("**/api/media/demo1", lambda route: route.fulfill(status=404), times=1)
    page.click("#home")
    page.click("#play")
    expect(page.locator("#time")).not_to_have_value("0")
    page.select_option("#camera", "0")
    expect(page.locator("#notice")).to_contain_text("Lecture impossible")
    expect(page.locator("#play")).to_have_attribute("aria-pressed", "false")
    page.select_option("#camera", "1")
    expect(page.locator("#notice")).to_be_hidden()


def test_replay(library, tmp_path):
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="chrome", args=["--enable-unsafe-swiftshader"]
        )
        page = browser.new_page(viewport={"width": 1440, "height": 940}, locale="fr-FR")
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(library)
        assert launch.is_volleylab(library, server.WORK)
        assert not launch.is_volleylab(library)
        expect(page.locator("#empty")).to_be_visible()
        check_background_import(page)
        generate(tmp_path)
        page.goto(library + "?sequence=absente")
        expect(page.locator("#notice")).to_contain_text("Séquence introuvable")
        expect(page.locator("#export")).to_be_hidden()
        page.route(
            "**/api/rally/demo",
            lambda route: route.fulfill(
                status=422, json={"detail": "Analyse indisponible"}
            ),
            times=1,
        )
        page.goto(library)
        expect(page.locator("#notice")).to_have_text("Analyse indisponible")
        expect(page.locator("#export")).to_be_hidden()
        page.click("#library")
        page.click("#modal [data-key]")
        expect(page.locator("#roster button")).to_have_count(6)
        expect(page).to_have_url(library + "?sequence=demo")
        expect(page.locator("#notice")).to_be_hidden()
        expect(page.locator("#world canvas")).to_be_visible()
        expect(page.locator("#status")).to_have_text("Simulé")
        page.wait_for_function("document.fonts.status === 'loaded'")
        if screenshot := os.environ.get("VOLLEY_SCREENSHOT"):
            page.screenshot(path=screenshot, full_page=True)
        play = page.locator("#play")
        expect(play.locator("svg:visible")).to_have_count(1)
        initial = page.locator("#time").input_value()
        play.click()
        expect(play).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#time")).not_to_have_value(initial)
        play.click()
        expect(play).to_have_attribute("aria-pressed", "false")
        page.click("#d2")
        page.click("#B")
        page.click('[data-id="B4"]')
        expect(page.locator("#who")).to_have_text("Trajet de B4")
        check_annotations(page)
        page.click("#peakJump")
        expect(play).to_have_attribute("aria-pressed", "true")
        expect(play).to_have_attribute("aria-pressed", "false", timeout=8000)
        peak_frame = int(page.locator("#time").input_value())
        expect(page.locator("#movie")).to_be_visible()
        for i in range(2):
            page.select_option("#camera", str(i))
            page.wait_for_function(
                """key => {
                    const video = document.querySelector('#movie video')
                    return video.currentSrc.endsWith(key) && video.readyState >= 2 && !video.seeking
                }""",
                arg=f"/api/media/demo{i + 1}",
            )
        check_missing_camera(page)
        page.click("#home")
        play.click()
        expect(page.locator("#time")).not_to_have_value("0")
        play.click()
        page.wait_for_function(
            """() => {
                const v = document.querySelector('#movie video')
                return !v.seeking && v.paused &&
                    Math.floor(v.currentTime * 24) === document.querySelector('#time').valueAsNumber
            }"""
        )
        page.locator("#movie video").evaluate(
            """video => { video.play = () => Promise.reject(new DOMException('blocked', 'NotAllowedError')) }"""
        )
        play.click()
        expect(page.locator("#notice")).to_contain_text("Lecture impossible")
        expect(play).to_have_attribute("aria-pressed", "false")
        page.click("#export")
        with page.expect_download() as download:
            page.click("#summary")
        summary = download.value.path().read_text(encoding="utf-8-sig").splitlines()
        assert summary[0].endswith(";maillot")
        rows = csv.DictReader(summary, delimiter=";")
        b4 = next(row for row in rows if row["id"] == "B4")
        assert b4["maillot"] == "8"
        peak_seconds = float(b4["debut_pointe_s"].replace(",", "."))
        assert peak_frame == round(peak_seconds * FPS)
        browser.close()
    assert not errors
