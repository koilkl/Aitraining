"""Headless checks for the 04 PREVIEW fixes in the real shell.

  signPreviewBar  hidden in webcam/device, visible only for upload
  accuracy        1.0 renders as 100 % (never `Trained · 1.0%`)
  ROI geometry    boxes projected onto the LETTERBOXED image rect
  slot dividers   one crisp #00e676 box per detected slot, no orange thirds
  validity        an invalid detection hides the overlay

Uses the shell's `?test=1` probe (`window.AIoScoutTest`).  Requires a
system Chrome:

    .venv/bin/python -m pytest tests/test_preview_roi_hud_spa.py -q
"""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SHELL = ROOT / "AIoScout_UI_Shell.html"

playwright = pytest.importorskip("playwright.sync_api")
sync_playwright = playwright.sync_playwright

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
if not Path(CHROME).exists():
    pytest.skip("system Chrome is required", allow_module_level=True)

from PIL import Image  # noqa: E402


def _png_data_url(width: int, height: int) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (232, 232, 232)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


PRED = {
    "roi_valid": True,
    "crop": [0.1, 0.1, 0.5, 0.4],
    "slots": [
        {"box_norm": [0.1, 0.1, 0.2, 0.3]},
        {"box_norm": [0.25, 0.1, 0.35, 0.3]},
        {"box_norm": [0.4, 0.1, 0.5, 0.3]},
    ],
}


@pytest.fixture(scope="module")
def page():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        pg = browser.new_page(viewport={"width": 1400, "height": 900})
        errors: list[str] = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(SHELL.resolve().as_uri() + "?test=1")
        pg.wait_for_timeout(600)
        assert pg.evaluate("() => !!window.AIoScoutTest"), "shell test hook missing"
        yield pg, errors
        assert errors == [], errors
        browser.close()


def _frame(pg, pred=PRED, size=(200, 200)):
    pg.evaluate(
        "(a) => { window.AIoScoutTest.setPreview({}, {source: 'upload', roiOn: false, inputOn: true});"
        " window.AIoScoutTest.setPreviewFrame(a[0], a[1]); }",
        [_png_data_url(*size), pred],
    )
    pg.wait_for_timeout(400)
    return pg.evaluate("() => window.AIoScoutTest.roiState()")


def test_sign_preview_bar_is_upload_only(page):
    pg, _errors = page
    for source, hidden in (("webcam", True), ("device", True), ("upload", False)):
        state = pg.evaluate(
            "(src) => window.AIoScoutTest.setPreview({project_type: 'sign_ocr'}, "
            "{source: src, roiOn: false, inputOn: true})",
            source,
        )
        assert state["signBarHidden"] is hidden, (source, state)

    # A non-sign project never shows the synth controls.
    state = pg.evaluate(
        "() => window.AIoScoutTest.setPreview({project_type: 'image', type: 'image'}, {source: 'upload'})"
    )
    assert state["signBarHidden"] is True, state


def test_perfect_accuracy_is_one_hundred_percent(page):
    pg, _errors = page
    state = pg.evaluate(
        "() => window.AIoScoutTest.setPreview({project_type: 'sign_ocr', accuracy: 1.0}, {source: 'upload'})"
    )
    assert state["accuracy"] == pytest.approx(100.0), state
    assert pg.evaluate("() => window.AIoScoutTest.accPercent(1)") == pytest.approx(100.0)


def test_roi_box_maps_onto_the_letterboxed_image_rect(page):
    pg, _errors = page
    roi = _frame(pg)
    assert roi["hidden"] is False, roi
    rect = roi["contentRect"]
    assert rect and rect["width"] > 0 and rect["height"] > 0, roi
    # The image is square inside a 4:3 stage, so it IS letterboxed:
    # content is narrower than the stage and centred horizontally.
    assert rect["top"] == pytest.approx(0.0, abs=0.6), rect
    assert rect["left"] > 0, rect
    # Slot union = [0.1, 0.1, 0.5, 0.3] of the content rect.
    assert roi["left"] == pytest.approx(rect["left"] + 0.1 * rect["width"], abs=0.75), roi
    assert roi["top"] == pytest.approx(rect["top"] + 0.1 * rect["height"], abs=0.75), roi
    assert roi["width"] == pytest.approx(0.4 * rect["width"], abs=0.75), roi
    assert roi["height"] == pytest.approx(0.2 * rect["height"], abs=0.75), roi


def test_slot_dividers_are_green_and_real(page):
    pg, _errors = page
    roi = _frame(pg)
    assert roi["slotCount"] == 3, roi
    assert roi["slotLayerHidden"] is False, roi
    assert roi["slotColor"] == "rgb(0, 230, 118)", roi
    # The old hard-coded thirds were orange ::before/::after pseudo-lines.
    pseudo = pg.evaluate(
        """() => {
          const el = document.getElementById('roiOverlay');
          const before = getComputedStyle(el, '::before');
          const after = getComputedStyle(el, '::after');
          return [before.content, after.content, before.backgroundColor, after.backgroundColor];
        }"""
    )
    assert pseudo[0] in ("none", "normal") and pseudo[1] in ("none", "normal"), pseudo
    assert pseudo[2] not in ("rgb(255, 122, 0)",) and pseudo[3] not in ("rgb(255, 122, 0)",), pseudo


def test_invalid_detection_hides_the_overlay(page):
    pg, _errors = page
    _frame(pg)
    # ROI ON is the crop/strip view: no box.
    hidden = pg.evaluate(
        "() => { window.AIoScoutTest.setPreview({}, {roiOn: true, source: 'upload'});"
        " return window.AIoScoutTest.roiState().hidden; }"
    )
    assert hidden is True
    # No plate contour: the frame reports roi_valid=false and the box goes.
    roi = _frame(pg, pred={"roi_valid": False, "crop": [0.1, 0.1, 0.5, 0.4]})
    assert roi["hidden"] is True, roi
    assert roi["slotCount"] == 0, roi
