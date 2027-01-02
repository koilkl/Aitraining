"""Phase 2 wiring: real backend for the Hardware Bar, 01 COLLECT and 02 EDIT.

Two layers:

* HTTP integration — starts the real :class:`RecordController` on a loopback
  port and drives project bind, path import, class CRUD, preprocessing save
  and the live config/activate/close contract.
* Playwright — serves the real shell from that controller and proves the UI
  hydrates a bound project, switches stages with one live worker, calls
  ``/preprocess/preview`` while editing, and persists Dark/Lum + ROI across a
  reopen.

The browser layer is skipped when Chromium is unavailable; the HTTP layer
always runs.
"""

from __future__ import annotations

import base64
import json
import shutil
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SHELL = REPO_ROOT / "AIoScout_UI_Shell.html"


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------


def _call(base: str, path: str, payload: dict | None = None, method: str | None = None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(
        base + path,
        data=data,
        headers=headers,
        method=method or ("POST" if data is not None else "GET"),
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as res:
            return res.status, json.loads(res.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        try:
            body = json.loads(body)
        except Exception:
            pass
        return exc.code, body


def _png(path: Path, tone: int = 40) -> Path:
    from PIL import Image

    Image.new("RGB", (96, 96), (tone, tone + 6, tone + 12)).save(path)
    return path


@pytest.fixture(scope="module")
def live_controller():
    from record_controller import RecordController

    ctl = RecordController()
    ctl.start()
    try:
        yield ctl
    finally:
        ctl.stop()


@pytest.fixture()
def workdir():
    root = Path(tempfile.mkdtemp(prefix="aioscout_phase2_"))
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


@pytest.fixture()
def image_project(live_controller, workdir):
    base = f"http://127.0.0.1:{live_controller._port}"
    status, data = _call(
        base,
        "/project/new",
        {
            "type": "image",
            "folderName": "phase2_image",
            "parent": str(workdir),
            "classes": ["Class 1", "Class 2"],
        },
    )
    assert status == 200 and data.get("ok") == "1", data
    sample = _png(workdir / "sample.png")
    status, imported = _call(
        base,
        "/samples/import_paths",
        {"session": data["session"], "class": "Class 1", "paths": [str(sample)]},
    )
    assert status == 200 and imported.get("ok") == "1", imported
    return {
        "base": base,
        "session": data["session"],
        "path": data["path"],
        "folder": data.get("folder") or str(Path(data["path"]).parent),
        "sample": sample,
        "imported": imported,
        "controller": live_controller,
    }


# ---------------------------------------------------------------------------
# Static contract
# ---------------------------------------------------------------------------


def test_shell_wires_phase2_routes_and_has_no_mock_controls():
    text = SHELL.read_text(encoding="utf-8")
    for marker in (
        "/project/bind",
        "/samples/import_paths",
        "/preprocess/preview",
        "/classes/save_config",
        "/classes/sync_ocr",
        "/samples/seed_emnist",
        "/preview/ood",
        "/train/config",
        "backendUploadImages",
        "edQueueBackendPreview(80)",
        "armLiveStage",
        "livePending",
        "serial_frame_side",
    ):
        assert marker in text, f"shell is missing Phase 2 wiring marker: {marker}"
    # Mock-only affordances must be gone from Collect.
    assert "FRAME 000000" not in text
    assert "synthetic5" not in text
    assert "Add 5 Synthetic Samples" not in text
    # Edit keyboard contract: S saves; Delete/Backspace/K/D delete and
    # auto-advance; arrows move samples; [ ] / Alt+Arrow / PageUp-Down switch
    # classes; Space toggles multi-select; ⌘A selects all.
    assert "lower === 's'" in text
    assert "key === 'Delete' || key === 'Backspace' || lower === 'k' || lower === 'd'" in text
    assert "key === 'ArrowLeft'" in text
    assert "edMoveSample" in text
    assert "edGalleryColumns" in text
    assert "edCycleClass" in text
    assert "edToggleCurrentSelection" in text
    assert "edSelectAllSamples" in text


# ---------------------------------------------------------------------------
# HTTP integration
# ---------------------------------------------------------------------------


def test_import_paths_returns_url_not_main_thread_base64(image_project):
    saved = image_project["imported"]["saved"]
    assert saved and saved[0]["filename"].endswith(".png")
    assert saved[0]["src"].startswith("/sample_image?")
    assert not saved[0]["src"].startswith("data:")
    assert saved[0]["thumb_b64"]


def test_bind_attaches_live_dataset_and_keeps_preprocess(image_project):
    base = image_project["base"]
    session = image_project["session"]
    filename = image_project["imported"]["saved"][0]["filename"]
    cfg = {
        "mode": "manual_roi",
        "manual_roi": [0.1, 0.1, 0.8, 0.8],
        "bg_dark_thresh": 200,
        "bg_lum_thresh": 255,
    }
    status, saved = _call(
        base,
        "/classes/save_config",
        {
            "session": session,
            "class_preprocess": {"Class 1": cfg},
            "sample_preprocess": {"Class 1": {filename: cfg}},
        },
    )
    assert status == 200 and saved.get("ok") == "1", saved
    assert saved["state"]["dataset_dirty_since_train"] is True

    status, _ = _call(
        base,
        "/project/save",
        {
            "session": session,
            "save_path": image_project["path"],
            "project_state": {
                "classes": ["Class 1", "Class 2"],
                "class_preprocess": {"Class 1": cfg},
                "sample_preprocess": {"Class 1": {filename: cfg}},
                "train_cfg": {"img_size": 160, "reading_order": "ltr"},
            },
        },
    )
    assert status == 200

    # Simulate a relaunch: no session, only the folder on disk.
    image_project["controller"]._configs.pop(session, None)
    status, bound = _call(
        base,
        "/project/bind",
        {"path": image_project["path"], "folder": image_project["folder"]},
    )
    assert status == 200 and bound.get("ok") == "1", bound
    assert bound.get("session")
    assert bound["state"]["classes"] == ["Class 1", "Class 2"]
    assert bound["state"]["counts"]["Class 1"] == 1

    bound_session = bound["session"]
    status, state = _call(
        base, f"/class_state?session={bound_session}&class=Class%201&limit=24"
    )
    assert status == 200 and state["count"] == "1"
    stored = state["sample_preprocess"][state["filenames"][0]]
    assert stored["mode"] == "manual_roi"
    assert stored["bg_dark_thresh"] == 200
    assert stored["bg_lum_thresh"] == 255
    assert stored["manual_roi"][:2] == [0.1, 0.1]


def test_live_config_and_single_active_contract(image_project):
    base = image_project["base"]
    session = image_project["session"]
    status, cfg = _call(
        base,
        "/live/config",
        {
            "session": session,
            "fps": 15,
            "serial_baud": 921600,
            "serial_sync": "0xAA55",
            "img_size": 96,
            "serial_frame_side": 96,
            "serial_channels": 1,
        },
    )
    assert status == 200 and cfg.get("ok") == "1", cfg
    assert cfg["fps"] == "15.0"
    assert cfg["serial_baud"] == "921600"
    assert cfg["serial_sync"] == "0xAA55"
    assert cfg["img_size"] == "96"
    assert cfg["serial_frame_side"] == "96"
    assert cfg["serial_channels"] == "1"

    status, status_payload = _call(base, f"/live/status?session={session}")
    assert status == 200 and status_payload.get("ok") == "1"
    assert status_payload.get("active_source", "") in {"", "webcam", "device"}

    # Project Settings → Save persists the OOD gates as well.
    status, ood = _call(
        base,
        "/preview/ood",
        {
            "session": session,
            "ood_sign_pct_min": 1.5,
            "ood_sign_pct_max": 80,
            "ood_max_prob_min": 0.55,
            "ood_entropy_ratio_max": 0.8,
        },
    )
    assert status == 200 and ood.get("ok") == "1", ood
    assert ood["ood_max_prob_min"] == pytest.approx(0.55)

    status, closed = _call(base, "/live/close", {"session": session})
    assert status == 200 and closed.get("ok") == "1"

    status, ports = _call(base, "/serial/ports")
    assert status == 200 and ports.get("ok") == "1"
    assert int(ports["expires_in"]) >= 0
    status, cams = _call(base, "/webcam/options")
    assert status == 200 and cams.get("ok") == "1"
    assert isinstance(cams.get("options"), list)


def test_class_mutations_return_runtime_state(image_project):
    base = image_project["base"]
    session = image_project["session"]
    status, added = _call(
        base, "/classes/add_named", {"session": session, "names": ["Signal A"]}
    )
    assert status == 200 and added["classes"][-1] == "Signal A"
    assert "counts" in added and "sample_previews" in added

    status, renamed = _call(
        base,
        "/classes/rename",
        {"session": session, "old_name": "Class 1", "new_name": "Sign One"},
    )
    assert status == 200 and "Sign One" in renamed["classes"]
    # The samples moved with the label.
    assert renamed["counts"]["Sign One"] == 1

    status, reordered = _call(
        base,
        "/classes/reorder",
        {"session": session, "classes": ["Signal A", "Sign One", "Class 2"]},
    )
    assert status == 200 and reordered["classes"][0] == "Signal A"
    assert reordered["counts"]["Sign One"] == 1

    status, deleted = _call(
        base, "/classes/delete", {"session": session, "name": "Signal A"}
    )
    assert status == 200 and "Signal A" not in deleted["classes"]
    assert "counts" in deleted


def test_ocr_emnist_aliases_seed_offline(live_controller, workdir):
    base = f"http://127.0.0.1:{live_controller._port}"
    status, new = _call(
        base,
        "/project/new",
        {
            "type": "ocr",
            "folderName": "phase2_ocr",
            "parent": str(workdir),
            "classes": ["A", "B"],
        },
    )
    assert status == 200 and new.get("ok") == "1", new
    session = new["session"]
    for path in ("/classes/seed_emnist", "/samples/seed_emnist"):
        status, seeded = _call(
            base,
            path,
            {"session": session, "classes": ["A", "B"], "count": 4, "only_empty": True},
        )
        assert status == 200 and seeded.get("ok") == "1", (path, seeded)
        if seeded.get("counts"):
            assert seeded["counts"]["A"] >= 4


# ---------------------------------------------------------------------------
# Browser integration
# ---------------------------------------------------------------------------


def _launch_browser():
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    try:
        manager = sync_playwright().start()
        browser = manager.chromium.launch(headless=True)
    except (PlaywrightError, Exception) as exc:  # pragma: no cover - env dependent
        pytest.skip(f"Chromium unavailable for Playwright: {exc}")
    return manager, browser


def test_shell_collect_edit_round_trip(image_project):
    manager, browser = _launch_browser()
    base = image_project["base"]
    tag = Path(image_project["path"]).name
    project_entry = {
        "id": "phase2-e2e",
        "name": tag,
        "type": "image",
        "project_type": "image",
        "time": "now",
        "path": image_project["path"],
        "folder": image_project["folder"],
        "exportsDir": str(Path(image_project["folder"]) / "exports"),
        "backupDir": str(Path(image_project["folder"]) / "backup"),
        "backups": [],
        "trained": False,
        "classes": [
            {"id": "c1", "name": "Class 1", "samples": 1, "glyph": "CL1"},
            {"id": "c2", "name": "Class 2", "samples": 0, "glyph": "CL2"},
        ],
        "settings": {
            "frameSide": "160 × 160",
            "channels": 3,
            "reading_order": "ltr",
            "fps": 8,
            "camera": "ESP32-P4 Serial or USB Webcam (UVC)",
            "port": "",
            "baud": 115200,
            "syncWord": "AA 55 AA",
            "ood": {"maxProb": 0.4, "entropy": 0.85, "signMin": 0.3, "signMax": 70},
            "emnist": {"enabled": True, "perClass": 200},
        },
        "train_cfg": {"reading_order": "ltr", "sign_sequences": []},
        "licenses": [],
    }
    network = []
    try:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.on(
            "request",
            lambda req: network.append((req.url, req.post_data or ""))
            if any(part in req.url for part in ("/live/", "/preprocess/", "/upload", "/classes/"))
            else None,
        )
        page.route(
            "**/projects/recent**",
            lambda route: route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"ok": "1", "projects": [project_entry]}),
            ),
        )
        page.goto(base, wait_until="load")
        row = page.locator("#recentRows .recent-row").filter(has_text=tag).first
        row.wait_for(state="visible", timeout=20000)
        row.click()

        page.wait_for_function(
            "() => document.querySelectorAll('#classBoard .class-card').length >= 2",
            timeout=20000,
        )
        class_one = page.locator("#classBoard .class-card").filter(has_text="Class 1").first
        assert class_one.locator("[data-class-count]").inner_text().startswith("1")
        live_src = page.evaluate(
            "() => { const i = document.querySelector('#liveStageImg'); return i ? i.getAttribute('src') : ''; }"
        )
        assert "/live/mjpeg" in (live_src or "")

        # Hardware bar persists the input geometry through /live/config.
        page.select_option("#toolbarInputSize", "96 × 96")
        page.select_option("#toolbarChannels", "1")
        page.wait_for_timeout(900)
        configs = [body for url, body in network if "/live/config" in url]
        assert any('"img_size":96' in body for body in configs)
        assert any('"serial_channels":1' in body for body in configs)
        # The P4 capture geometry stays at its own value; it must not follow
        # the model tensor size.
        assert not any('"serial_frame_side":96' in body for body in configs)

        # Source switches close the previous worker before opening the next.
        page.locator('[data-toolbar-source="local"]').click()
        page.wait_for_timeout(500)
        page.locator('[data-toolbar-source="webcam"]').click()
        page.wait_for_timeout(700)
        toggles = [
            url.split("/")[-1]
            for url, _ in network
            if "/live/activate" in url or "/live/close" in url
        ]
        assert "close" in toggles and "activate" in toggles
        assert toggles.index("close") < len(toggles) - 1

        # Drag-and-drop goes to /upload, never a client-side fake sample.
        page.locator('[data-toolbar-source="local"]').click()
        page.wait_for_timeout(500)
        b64 = base64.b64encode(image_project["sample"].read_bytes()).decode("ascii")
        page.evaluate(
            """async ({b64}) => {
              const bin = atob(b64);
              const bytes = new Uint8Array(bin.length);
              for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
              const file = new File([bytes], 'drop.png', {type: 'image/png'});
              const dt = new DataTransfer();
              dt.items.add(file);
              const box = document.getElementById('uploadBox');
              box.dispatchEvent(new DragEvent('dragover', {bubbles: true, dataTransfer: dt}));
              box.dispatchEvent(new DragEvent('drop', {bubbles: true, dataTransfer: dt}));
            }""",
            {"b64": b64},
        )
        page.wait_for_timeout(1800)
        assert any(url.rstrip("/").endswith("/upload") for url, _ in network)
        assert (
            page.locator("#classBoard .class-card")
            .filter(has_text="Class 1")
            .first.locator("[data-class-count]")
            .inner_text()
            .startswith("2")
        )

        # Page switches also stop the inactive worker: re-open Collect on the
        # webcam, then leave for 02 EDIT and expect a /live/close.
        page.locator('[data-toolbar-source="webcam"]').click()
        page.wait_for_timeout(800)
        page.evaluate('document.querySelector(\'.page-tab[data-page="edit"]\').click()')
        page.wait_for_timeout(900)
        page_toggles = [
            url.split("/")[-1]
            for url, _ in network
            if "/live/activate" in url or "/live/close" in url
        ]
        assert page_toggles[-1] == "close"

        # 02 EDIT — backend preview debounce, save, and reopen persistence.
        page.evaluate('document.querySelector(\'.page-tab[data-page="edit"]\').click()')
        page.wait_for_function(
            "() => !document.getElementById('pageEdit').hidden && document.querySelectorAll('#editGallery .ed-gallery-item').length >= 1",
            timeout=20000,
        )
        # The processed pane must keep the last BACKEND frame while a fader
        # moves; a raw client crop painted synchronously here is the flash.
        page.wait_for_function(
            "() => document.getElementById('editProcessed').dataset.hasFrame === '1'",
            timeout=20000,
        )
        before_frame = page.evaluate("() => document.getElementById('editProcessed').toDataURL()")
        immediate_frame = page.evaluate(
            """() => {
              const input = document.getElementById('editDarkNum');
              input.value = '180';
              input.dispatchEvent(new Event('input', { bubbles: true }));
              return document.getElementById('editProcessed').toDataURL();
            }"""
        )
        assert immediate_frame == before_frame, "threshold input painted a raw client frame"
        center = page.evaluate(
            """() => {
              const c = document.getElementById('editProcessed');
              const d = c.getContext('2d').getImageData(
                Math.floor(c.width / 2), Math.floor(c.height / 2), 1, 1
              ).data;
              return [d[0], d[1], d[2]];
            }"""
        )
        assert max(center) - min(center) <= 2, center
        page.locator("#editDarkNum").fill("200")
        page.locator("#editDarkNum").dispatch_event("input")
        page.locator("#editLumNum").fill("250")
        page.locator("#editLumNum").dispatch_event("input")
        # Auto Search disables the numeric ROI inputs (the backend owns the
        # box); a manual crop requires the explicit mode switch.
        page.locator('[data-edit-mode="manual_roi"]').click()
        page.wait_for_timeout(200)
        page.locator("#roiX1").fill("0.10")
        page.locator("#roiX1").dispatch_event("change")
        page.wait_for_timeout(700)
        assert any("/preprocess/preview" in url for url, _ in network)
        page.locator("#edSaveSample").click()
        page.wait_for_timeout(1200)

        response = page.request.get(
            f"{base}/class_state?session={image_project['session']}&class=Class%201&limit=24"
        )
        state = response.json()
        stored = list(state["sample_preprocess"].values())[0]
        assert stored["bg_dark_thresh"] == 200
        assert stored["bg_lum_thresh"] == 250
        assert stored["manual_roi"][0] == pytest.approx(0.1)

        page.reload(wait_until="load")
        row = page.locator("#recentRows .recent-row").filter(has_text=tag).first
        row.wait_for(state="visible", timeout=20000)
        row.click()
        page.wait_for_function(
            "() => document.querySelectorAll('#classBoard .class-card').length >= 2",
            timeout=20000,
        )
        page.evaluate('document.querySelector(\'.page-tab[data-page="edit"]\').click()')
        page.wait_for_timeout(1500)
        assert page.locator("#editDarkNum").input_value() == "200"
        assert page.locator("#editLumNum").input_value() == "250"
        assert page.locator("#roiX1").input_value() == "0.10"

        # Leaving the project releases BOTH producers, clears the live hosts,
        # and no delayed MJPEG retry may reopen the camera.
        page.locator("#btnReturnHome").click()
        page.wait_for_timeout(3200)
        assert page.evaluate("() => document.getElementById('studioBody').innerHTML === ''")
        assert page.evaluate("() => document.getElementById('stageScene').innerHTML === ''")
        close_bodies = [body for url, body in network if "/live/close" in url]
        assert any('"all":true' in body.replace(" ", "") for body in close_bodies), close_bodies
        status, live_status = _call(
            base, f"/live/status?session={image_project['session']}"
        )
        assert status == 200
        assert live_status.get("webcam_open") is False
        assert live_status.get("serial_open") is False
        mjpeg_before = sum(1 for url, _ in network if "/live/mjpeg" in url)
        page.wait_for_timeout(3000)
        mjpeg_after = sum(1 for url, _ in network if "/live/mjpeg" in url)
        assert mjpeg_after == mjpeg_before, "a stale MJPEG retry resurrected the camera"
    finally:
        browser.close()
        manager.stop()
