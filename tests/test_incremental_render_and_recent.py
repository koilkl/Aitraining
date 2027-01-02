"""Regression tests for the black-flash fixes and desktop restart persistence.

Three contracts are pinned here:

1. 01 COLLECT captures PREPEND a node.  The 23 already-decoded
   ``.recent-thumb`` tiles (and their ``<img>`` elements) must survive.
2. 02 EDIT sample navigation toggles classes on existing gallery nodes.  Only
   a class/view/filename change may rebuild the gallery, and saving ROI or
   thresholds must not re-version every raw ``/sample_image`` URL.
3. A project created and edited without ⌘S is still in Recent Projects after
   the Python process restarts, because the MRU + Tier-1 sidecar are on disk
   and ``/projects/recent`` merges them with a shallow directory scan.
"""
from __future__ import annotations

import base64
import io
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

SHELL = ROOT.parent / "AIoScout_UI_Shell.html"

pytestmark = pytest.mark.skipif(
    not SHELL.exists(), reason="AIoScout_UI_Shell.html is not available"
)

playwright_api = pytest.importorskip("playwright.sync_api")
sync_playwright = playwright_api.sync_playwright


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as pw:
        instance = pw.chromium.launch()
        try:
            yield instance
        finally:
            instance.close()


@pytest.fixture()
def page(browser):
    pg = browser.new_page(viewport={"width": 1280, "height": 900})
    errors: list[str] = []
    pg.on("pageerror", lambda error: errors.append(str(error)))
    pg.goto(SHELL.resolve().as_uri() + "?test=1")
    pg.wait_for_timeout(350)
    yield pg
    assert not errors, errors
    pg.close()


def _create_project(page, project_type: str, name: str) -> None:
    page.click("#btnNew")
    page.click(f'[data-type-action="start"][data-type="{project_type}"]')
    page.wait_for_selector(".modal")
    page.fill("#createProjectName", name)
    page.click(".modal-footer .btn-primary")
    page.wait_for_selector("#workspaceView:not([hidden])")
    page.wait_for_timeout(350)


def _seed_image_samples(page, *, hold_ms: int = 2600) -> None:
    page.click("#btnAddClass")
    page.wait_for_timeout(250)
    page.locator("#classBoard .class-card").first.click()
    page.wait_for_timeout(200)
    page.keyboard.down("Space")
    page.wait_for_timeout(hold_ms)
    page.keyboard.up("Space")
    page.wait_for_timeout(600)


def test_collect_capture_preserves_existing_thumb_nodes(page):
    _create_project(page, "image", "inc_collect")
    _seed_image_samples(page)
    count = page.locator("#recentStrip .recent-thumb").count()
    assert count >= 2, count

    page.evaluate(
        """() => {
          window.__keepNodes = [...document.querySelectorAll('#recentStrip .recent-thumb')];
          window.__keepImgs = window.__keepNodes.map((node) => node.querySelector('img'));
          window.__keepFirst = window.__keepNodes[0].dataset.filename;
        }"""
    )

    # Two single-shot captures (keydown+keyup < hold threshold prepends one
    # sample each in the offline demo path).
    for _ in range(2):
        page.keyboard.press("Space")
        page.wait_for_timeout(500)

    result = page.evaluate(
        """() => ({
          nodesConnected: window.__keepNodes.every((node) => node.isConnected),
          imgsSame: window.__keepImgs.every(
            (img, i) => img.isConnected && window.__keepNodes[i].querySelector('img') === img
          ),
          newFirst: (document.querySelector('#recentStrip .recent-thumb') || {}).dataset?.filename || '',
          firstChanged: ((document.querySelector('#recentStrip .recent-thumb') || {}).dataset?.filename || '') !== window.__keepFirst,
          count: document.querySelectorAll('#recentStrip .recent-thumb').length,
          lazy: [...document.querySelectorAll('#recentStrip img')]
            .some((img) => img.getAttribute('loading') === 'lazy'),
        })"""
    )
    assert result["nodesConnected"], "capture rebuilt the strip (node identity lost)"
    assert result["imgsSame"], "capture re-decoded existing thumbnails"
    assert result["firstChanged"], "the new sample was not prepended"
    assert result["count"] <= 24
    assert not result["lazy"], "visible strip thumbnails must not lazy-load"


def test_edit_navigation_and_save_keep_gallery_nodes(page):
    _create_project(page, "image", "inc_edit")
    _seed_image_samples(page, hold_ms=3600)
    page.evaluate('document.querySelector(\'.page-tab[data-page="edit"]\').click()')
    page.wait_for_selector("#editGallery .ed-gallery-item")
    page.wait_for_timeout(350)
    assert page.locator("#editGallery .ed-gallery-item").count() >= 2

    page.evaluate(
        """() => {
          window.__gallery = [...document.querySelectorAll('#editGallery .ed-gallery-item')];
          window.__galleryImgs = window.__gallery.map((node) => node.querySelector('img'));
          window.__currentIndex = Number(
            (document.querySelector('#editGallery .ed-gallery-item.is-current') || {}).dataset?.galleryItem
          );
          window.__cacheVersion = window.AIoScoutImageCache.version();
        }"""
    )

    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(350)
    moved = page.evaluate(
        """() => ({
          sameNodes: window.__gallery.every((node) => node.isConnected),
          sameImgs: window.__galleryImgs.every(
            (img, i) => img.isConnected && window.__gallery[i].querySelector('img') === img
          ),
          currentIndex: Number(
            (document.querySelector('#editGallery .ed-gallery-item.is-current') || {}).dataset?.galleryItem
          ),
        })"""
    )
    assert moved["sameNodes"], "sample navigation rebuilt the gallery"
    assert moved["sameImgs"], "sample navigation re-decoded gallery images"
    assert moved["currentIndex"] != page.evaluate("() => window.__currentIndex")

    page.eval_on_selector(
        "#editLum",
        "el => { el.value = 170; el.dispatchEvent(new Event('input', { bubbles: true })); }",
    )
    page.wait_for_timeout(200)
    page.click("#edSaveSample")
    page.wait_for_timeout(500)
    saved = page.evaluate(
        """() => ({
          sameNodes: window.__gallery.every((node) => node.isConnected),
          sameImgs: window.__galleryImgs.every(
            (img, i) => img.isConnected && window.__gallery[i].querySelector('img') === img
          ),
          cacheVersion: window.AIoScoutImageCache.version(),
          before: window.__cacheVersion,
        })"""
    )
    assert saved["sameNodes"], "saving rebuilt the gallery"
    assert saved["sameImgs"], "saving re-decoded gallery images"
    assert saved["cacheVersion"] == saved["before"], "raw sample URLs were globally re-versioned"


def test_auto_manual_roi_toggle_controls_inputs(page):
    _create_project(page, "image", "inc_roi")
    _seed_image_samples(page, hold_ms=1500)
    page.evaluate('document.querySelector(\'.page-tab[data-page="edit"]\').click()')
    page.wait_for_selector("#editGallery .ed-gallery-item")
    page.wait_for_timeout(350)

    auto_state = page.evaluate(
        """() => ({
          autoPressed: document.querySelector('[data-edit-mode="auto"]').getAttribute('aria-pressed'),
          roiDisabled: document.getElementById('roiX1').disabled,
          dashed: document.getElementById('editRoi').classList.contains('is-auto'),
        })"""
    )
    assert auto_state["autoPressed"] == "true"
    assert auto_state["roiDisabled"] is True
    assert auto_state["dashed"] is True

    page.click('[data-edit-mode="manual_roi"]')
    page.wait_for_timeout(200)
    manual_state = page.evaluate(
        """() => ({
          manualPressed: document.querySelector('[data-edit-mode="manual_roi"]').getAttribute('aria-pressed'),
          roiDisabled: document.getElementById('roiX1').disabled,
          dashed: document.getElementById('editRoi').classList.contains('is-auto'),
        })"""
    )
    assert manual_state["manualPressed"] == "true"
    assert manual_state["roiDisabled"] is False
    assert manual_state["dashed"] is False

    page.click('[data-edit-mode="auto"]')
    page.wait_for_timeout(200)
    assert page.evaluate("() => document.getElementById('roiX1').disabled") is True


def test_dirty_switch_prompts_save_discard_and_cancel(page):
    _create_project(page, "image", "dirty_switch")
    _seed_image_samples(page, hold_ms=4200)
    page.evaluate('document.querySelector(\'.page-tab[data-page="edit"]\').click()')
    page.wait_for_selector("#editGallery .ed-gallery-item")
    page.wait_for_timeout(350)
    assert page.locator("#editGallery .ed-gallery-item").count() >= 2

    def current_index():
        return int(page.evaluate(
            "() => Number((document.querySelector('#editGallery .ed-gallery-item.is-current') || {}).dataset?.galleryItem)"
        ))

    def make_dirty(value):
        page.eval_on_selector(
            "#editLum",
            "(el, value) => { el.value = String(value); el.dispatchEvent(new Event('input', { bubbles: true })); }",
            value,
        )
        page.wait_for_timeout(150)

    start = current_index()
    make_dirty(175)
    page.keyboard.press("ArrowRight")
    page.wait_for_selector("#modalRoot .modal")
    page.wait_for_timeout(220)
    body = page.locator("#modalRoot .modal-body").inner_text()
    assert "Unsaved ROI / Threshold" in body
    page.keyboard.press("Enter")  # Save & Switch
    page.wait_for_timeout(1200)
    assert page.locator("#modalRoot .modal").count() == 0
    assert current_index() != start

    after_save = current_index()
    make_dirty(190)
    page.keyboard.press("ArrowLeft")
    page.wait_for_selector("#modalRoot .modal")
    page.wait_for_timeout(220)
    page.keyboard.press("d")  # Discard
    page.wait_for_timeout(600)
    assert page.locator("#modalRoot .modal").count() == 0
    assert current_index() != after_save
    assert page.locator("#edSaveSample").is_disabled()

    stay = current_index()
    make_dirty(205)
    page.keyboard.press("ArrowRight")
    page.wait_for_selector("#modalRoot .modal")
    page.wait_for_timeout(220)
    page.keyboard.press("Escape")  # Stay
    page.wait_for_timeout(350)
    assert page.locator("#modalRoot .modal").count() == 0
    assert current_index() == stay
    assert not page.locator("#edSaveSample").is_disabled()


def test_roi_mode_segments_are_pixel_identical_widths(page):
    _create_project(page, "image", "seg_width")
    _seed_image_samples(page, hold_ms=1500)
    page.evaluate('document.querySelector(\'.page-tab[data-page="edit"]\').click()')
    page.wait_for_selector("#editGallery .ed-gallery-item")
    page.wait_for_timeout(300)
    widths = page.evaluate(
        """() => [...document.querySelectorAll('[data-edit-mode]')]
          .map((el) => el.getBoundingClientRect().width)"""
    )
    assert len(widths) == 2
    assert abs(widths[0] - widths[1]) <= 1, widths


def test_launcher_resize_grips_drive_cocoa_api(page):
    grips = page.locator("#launcherView [data-resize-edge]")
    assert grips.count() == 8
    page.evaluate(
        """() => {
          window.__resizeCalls = [];
          window.pywebview = { api: {
            begin_window_resize: (edge) => window.__resizeCalls.push(['begin', edge]),
            window_resize_to: (dx, dy) => window.__resizeCalls.push(['to', dx, dy])
          } };
        }"""
    )
    box = page.locator('[data-resize-edge="se"]').bounding_box()
    assert box
    page.mouse.move(box["x"] + 5, box["y"] + 5)
    page.mouse.down()
    page.mouse.move(box["x"] + 45, box["y"] + 35, steps=4)
    page.mouse.up()
    page.wait_for_timeout(150)
    calls = page.evaluate("() => window.__resizeCalls")
    assert calls and calls[0] == ["begin", "se"]
    assert any(call[0] == "to" for call in calls)


def test_recent_mru_prunes_ephemeral_paths_and_is_isolated(monkeypatch):
    import record_controller as rc

    app_data = rc.app_data_dir()
    assert "Library/Application Support/TFLiteTraining" not in str(app_data)
    assert str(rc._recent_projects_mru_path()).startswith(str(app_data))

    monkeypatch.delenv("TFLITE_ALLOW_TEMP_PROJECTS", raising=False)
    monkeypatch.setattr(rc, "_allow_ephemeral_projects", lambda: False)
    rc._recent_mru_save([
        {"path": "/private/var/folders/x/ws/ws.tmproj", "folder": "/private/var/folders/x/ws"},
        {"path": "/private/var/folders/y/ws/ws.tmproj", "folder": "/private/var/folders/y/ws"},
    ])
    assert rc._recent_mru_load() == []
    raw = json.loads(rc._recent_projects_mru_path().read_text(encoding="utf-8"))
    assert raw.get("projects") == []


def test_sign_collect_plate_deck_is_single_consolidated_row(page):
    _create_project(page, "car", "inc_plates")
    page.wait_for_timeout(250)

    assert page.locator("#btnAddClass").is_hidden()
    assert page.locator("#plateQuickInput").count() == 0
    assert page.locator(".plate-editor").count() == 0
    assert page.locator('[data-class-add-plate]').count() == 0
    assert page.locator("#plateWhitelistDeck .plate-deck-manage").count() == 1

    page.click("#plateWhitelistDeck .plate-deck-manage")
    page.wait_for_selector("#licenseInput")
    plates = ["A12", "B34", "C56", "D78", "E90", "F11", "G22", "H33"]
    for plate in plates:
        page.fill("#licenseInput", plate)
        page.click("#licenseAddBtn")
        page.wait_for_timeout(150)
    assert page.locator("#licenseRows .license-row").count() == len(plates)
    page.keyboard.press("Escape")
    page.wait_for_timeout(300)

    chips = page.locator("#plateWhitelistDeck .plate-chip")
    assert chips.count() == 6
    more = page.locator("#plateWhitelistDeck .plate-chip-more")
    assert more.count() == 1
    assert "+2 more" in more.inner_text()
    # The strip slides to include the ACTIVE plate (the last one added), so
    # its first chip is not necessarily the first whitelisted plate.
    active_chip = page.locator("#plateWhitelistDeck .plate-chip.is-active")
    assert active_chip.count() == 1
    assert "H33" in active_chip.inner_text().replace(" ", "").replace("\n", "")


# ── Backend: Recent Projects survives a process restart ────────────────────
def _post(base: str, path: str, body: dict) -> dict:
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return json.loads(err.read().decode("utf-8"))


def test_recent_project_survives_restart_without_manual_save(tmp_path, monkeypatch):
    monkeypatch.setenv("TFLITE_TRAINING_DATA_DIR", str(tmp_path / "app"))
    from PIL import Image, ImageDraw

    import record_controller as rc

    projects_root = tmp_path / "Projects"
    projects_root.mkdir(parents=True)

    controller = rc.RecordController()
    controller.start()
    try:
        base = f"http://127.0.0.1:{controller.port}"
        created = _post(base, "/project/new", {
            "type": "sign_ocr",
            "folderName": "RestartProof",
            "parent": str(projects_root),
            "classes": [],
        })
        assert created.get("ok") == "1", created
        assert Path(created["path"]).is_file(), "project/new must write the archive"
        session = created["session"]

        assert _post(base, "/classes/sync_ocr", {
            "session": session,
            "sign_sequences": ["A12"],
            "reading_order": "ltr",
        }).get("ok") == "1"

        image = Image.new("L", (120, 120), 255)
        draw = ImageDraw.Draw(image)
        draw.rectangle([40, 30, 80, 90], fill=0)
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        uploaded = _post(base, "/upload", {
            "session": session,
            "class": "A",
            "image_b64": b64,
            "state": 0,
        })
        assert uploaded.get("ok") == "1", uploaded

        touched = _post(base, "/project/touch", {"session": session})
        assert touched.get("ok") == "1", touched
        assert (Path(created["folder"]) / "tm_project_state.json").is_file()
        assert rc._recent_projects_mru_path().is_file()
    finally:
        controller.release_all_resources()

    # New controller == new process: no in-memory session survives.
    fresh = rc.RecordController()
    try:
        payload = rc._recent_projects_payload(20)
        entries = [item for item in payload["projects"] if item["name"].startswith("RestartProof")]
        assert entries, payload
        entry = entries[0]
        assert [cls["name"] for cls in entry["classes"]] == ["A", "1", "2"]
        assert entry["classes"][0]["samples"] == 1
    finally:
        fresh.release_all_resources()
