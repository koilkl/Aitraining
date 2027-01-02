"""Phase 4: real 04 PREVIEW inference, ./exports/ bundle and dataset export.

HTTP tests run against the real controller + trained tiny models.  Playwright
proves the Preview board is structurally stable across frames (the
zero-innerHTML iron rule), both themes render, and the export dialogs read the
REAL files from ./exports/.
"""

from __future__ import annotations

import base64
import json
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SHELL = REPO_ROOT / "AIoScout_UI_Shell.html"
SPEC = REPO_ROOT / "AItraining" / "TFLiteTraining.spec"


def _call(base: str, path: str, payload: dict | None = None, timeout: int = 240):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(
        base + path,
        data=data,
        headers=headers,
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            return res.status, json.loads(res.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        try:
            body = json.loads(body)
        except Exception:
            pass
        return exc.code, body


def _wait_done(base: str, session: str, timeout_s: float = 180.0) -> dict:
    deadline = time.time() + timeout_s
    status: dict = {}
    while time.time() < deadline:
        _status, status = _call(base, f"/train/status?session={session}")
        if status.get("done") == "1" or status.get("error"):
            return status
        time.sleep(0.3)
    raise AssertionError(f"training did not finish: {status}")


@pytest.fixture(scope="module")
def live_controller():
    from record_controller import RecordController

    ctl = RecordController()
    ctl.start()
    try:
        yield ctl
    finally:
        ctl.stop()


@pytest.fixture(scope="module")
def workroot():
    root = Path(tempfile.mkdtemp(prefix="aioscout_phase4_"))
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


@pytest.fixture(scope="module")
def image_project(live_controller, workroot):
    from PIL import Image

    base = f"http://127.0.0.1:{live_controller._port}"
    status, new = _call(
        base,
        "/project/new",
        {"type": "image", "folderName": "p4_img", "parent": str(workroot), "classes": ["red", "blue"]},
    )
    assert status == 200 and new.get("ok") == "1", new
    session = new["session"]
    for i in range(4):
        for name, color in (("red", (220, 20, 20)), ("blue", (20, 20, 220))):
            p = workroot / f"p4_img_{name}_{i}.png"
            Image.new("RGB", (96, 96), color).save(p)
            _call(base, "/samples/import_paths", {"session": session, "class": name, "paths": [str(p)]})
    _call(
        base,
        "/train/start",
        {"session": session, "cfg": {
            "img_size": 96, "epochs": 3, "batch_size": 2,
            "auto_adjust_batch_and_epochs": False,
            "color_mode": "rgb", "channels": 3,
        }},
    )
    final = _wait_done(base, session)
    assert final.get("done") == "1" and not final.get("error"), final
    test_image = workroot / "p4_test_image.png"
    Image.new("RGB", (96, 96), (210, 25, 25)).save(test_image)
    project = dict(new["project"])
    project["trained"] = True
    project.setdefault("settings", {})["frameSide"] = "96 × 96"
    return {
        "base": base,
        "session": session,
        "path": new["path"],
        "folder": new.get("folder") or str(Path(new["path"]).parent),
        "project": project,
        "test_image": test_image,
        "controller": live_controller,
    }


@pytest.fixture(scope="module")
def sign_project(live_controller, workroot):
    base = f"http://127.0.0.1:{live_controller._port}"
    status, new = _call(
        base,
        "/project/new",
        {"type": "car", "folderName": "p4_sign", "parent": str(workroot), "classes": ["X", "Y"]},
    )
    assert status == 200 and new.get("ok") == "1", new
    session = new["session"]
    _call(base, "/classes/sync_ocr", {"session": session, "sign_sequences": ["A12"], "reading_order": "ltr"})
    for cls in ("A", "1", "2"):
        _call(base, "/samples/seed_emnist", {"session": session, "classes": [cls], "count": 12, "only_empty": True})
    _call(
        base,
        "/train/start",
        {"session": session, "cfg": {
            "img_size": 28, "epochs": 3, "batch_size": 2,
            "auto_adjust_batch_and_epochs": False,
            "color_mode": "grayscale", "channels": 1,
            "sign_sequences": ["A12"], "reading_order": "ltr",
            "ocr_emnist_enabled": False, "ocr_transfer_learning": False,
        }},
    )
    final = _wait_done(base, session)
    assert final.get("done") == "1" and not final.get("error"), final
    project = dict(new["project"])
    project["trained"] = True
    return {
        "base": base,
        "session": session,
        "path": new["path"],
        "folder": new.get("folder") or str(Path(new["path"]).parent),
        "project": project,
    }


def test_preview_stage_image_matches_roi_orig_matrix(sign_project):
    """All four (ROI, Orig) pairs return the exact requested stage frame."""
    import io

    from PIL import Image

    base = sign_project["base"]
    session = sign_project["session"]

    # One synthesized sign frame; all four views must describe THAT frame.
    # (The synth endpoint redraws per call, so comparing its separate calls
    # would compare different signs/ROIs.)
    status, seed = _call(
        base,
        "/preview/synthesize_sign",
        {
            "session": session,
            "sign_sequences": ["A12"],
            "reading_order": "ltr",
            "variant": "match",
            "view_roi": 0,
            "view_orig": 1,
        },
    )
    assert status == 200 and seed.get("ok") == "1", seed
    fixed_image = str(seed.get("orig_b64") or "")
    assert fixed_image

    def upload(view_roi: int, view_orig: int):
        status, body = _call(
            base,
            "/preview/upload",
            {
                "session": session,
                "image_b64": fixed_image,
                "sign_sequences": ["A12"],
                "reading_order": "ltr",
                "view_roi": view_roi,
                "view_orig": view_orig,
            },
        )
        assert status == 200 and body.get("ok") == "1", body
        raw = str(body.get("stage_image_b64") or "")
        assert raw, body
        image = Image.open(io.BytesIO(base64.b64decode(raw)))
        return raw, image.size

    full_raw, full_raw_size = upload(0, 1)
    full_proc, full_proc_size = upload(0, 0)
    crop_raw, crop_raw_size = upload(1, 1)
    crop_proc, crop_proc_size = upload(1, 0)

    # Full-frame pairs share the source dimensions.  ROI ON is the SEGMENTED
    # 3-SLOT STRIP (three 28x28 panels at 3x = 84 px tall), not the ROI
    # rectangle — ROI ON and ROI OFF used to render the same full frame and
    # the toggle looked dead.
    assert full_raw_size == full_proc_size
    # PIL size is (width, height): every strip is 84 px tall.
    assert crop_raw_size[1] == 84 and crop_proc_size[1] == 84, (crop_raw_size, crop_proc_size)
    # Three panels side by side (the raw strips are narrower than the
    # canonical 84 px ones; widths follow the glyphs' own aspect).
    assert crop_raw_size[0] > 84 and crop_proc_size[0] >= 3 * 84, (crop_raw_size, crop_proc_size)
    # (roi=0, orig=1) is the untouched uploaded frame.
    assert full_raw == fixed_image
    # Four distinct pixels/frames.
    assert len({full_raw, full_proc, crop_raw, crop_proc}) == 4


# ---------------------------------------------------------------------------
# Static contract
# ---------------------------------------------------------------------------


def test_shell_preview_is_real_and_export_names_match():
    text = SHELL.read_text(encoding="utf-8")
    for marker in (
        "/preview/upload_path",
        "/preview/synthesize_sign",
        "/preview/ood",
        "applyPreviewPrediction",
        "schedulePreviewTick",
        "model_model_data.h",
        "model_model_data.cpp",
    ):
        assert marker in text, f"shell is missing Phase 4 marker: {marker}"
    # The synthetic preview loops are gone.
    assert "Math.sin(state.previewFrame" not in text
    assert "paintSignSlotCrop" not in text
    assert "state.previewFrame += 1" not in text
    # The static export card advertises the real bundle.
    assert '<span class="export-file">.tflite</span>' not in text
    assert '<span class="export-file">model.tflite</span>' in text


def test_pyinstaller_spec_bundles_shell_and_needs_no_missing_assets():
    spec = SPEC.read_text(encoding="utf-8")
    assert "AIoScout_UI_Shell.html" in spec, "spec must bundle the shell"
    shell = SHELL.read_text(encoding="utf-8")
    # Every non-inline asset the shell requests must be bundled too.
    refs = set(re.findall(r'(?:src|href)="(/assets/[^"]+)"', shell))
    assert not refs, f"shell references assets but spec has no asset entry: {sorted(refs)}"


# ---------------------------------------------------------------------------
# HTTP integration
# ---------------------------------------------------------------------------


def test_preview_image_path_upload_and_ood(image_project):
    base = image_project["base"]
    session = image_project["session"]
    test_image = image_project["test_image"]
    status, pred = _call(
        base,
        "/preview/upload_path",
        {
            "session": session,
            "path": str(test_image),
            "bg_dark": 0,
            "bg_lum": 100,
            "ood_max_prob": 0.4,
            "ood_entropy_max": 0.85,
            "ood_sign_min": 0.3,
            "ood_sign_max": 70,
        },
    )
    assert status == 200 and pred.get("ok") == "1", pred
    assert pred.get("labels") and pred.get("probs")
    assert pred.get("image_b64")
    assert pred.get("processed_image_b64")
    assert pred.get("model_source") in {"latest", "deployed"}
    assert pred.get("crop")

    b64 = base64.b64encode(test_image.read_bytes()).decode("ascii")
    status, drag = _call(
        base,
        "/preview/upload",
        {"session": session, "image_b64": b64, "filename": "p4_test_image.png",
         "bg_dark": 0, "bg_lum": 100, "ood_max_prob": 0.4, "ood_entropy_max": 0.85},
    )
    assert status == 200 and drag.get("ok") == "1", drag
    assert drag.get("orig_b64") == drag.get("image_b64")
    assert drag.get("roi_b64") == drag.get("processed_image_b64")

    status, ood = _call(
        base,
        "/preview/ood",
        {"session": session, "ood_sign_pct_min": 1.0, "ood_sign_pct_max": 60.0,
         "ood_max_prob_min": 0.52, "ood_entropy_ratio_max": 0.81},
    )
    assert status == 200 and ood.get("ok") == "1", ood
    assert ood["ood_max_prob_min"] == pytest.approx(0.52)


def test_sign_synthesis_slots_and_verdict(sign_project):
    base = sign_project["base"]
    session = sign_project["session"]
    status, match = _call(
        base,
        "/preview/synthesize_sign",
        {
            "session": session,
            "variant": "match",
            "sign_sequences": ["A12"],
            "reading_order": "ltr",
            "plate_index": 0,
            "bg_dark": 0,
            "bg_lum": 100,
            "ood_max_prob": 0.4,
            "ood_entropy_max": 0.85,
            "ood_sign_min": 0.3,
            "ood_sign_max": 70,
        },
    )
    assert status == 200 and match.get("ok") == "1", match
    slots = match.get("slots") or []
    assert len(slots) == 3
    assert [str(s.get("char")) for s in slots] == ["A", "1", "2"]
    assert all("label" in s and "prob" in s and "accepted" in s and "ood" in s and "box_norm" in s for s in slots)
    assert len(match.get("slot_images_b64") or []) == 3
    assert isinstance(match.get("sign_box"), list) and len(match["sign_box"]) == 4
    assert match.get("match") is True
    assert "WHITELIST" in str(match.get("match_text") or "").upper() or "MATCH" in str(match.get("match_text") or "").upper()

    status, mismatch = _call(
        base,
        "/preview/synthesize_sign",
        {"session": session, "variant": "mismatch", "sign_sequences": ["A12"], "reading_order": "ltr"},
    )
    assert status == 200 and mismatch.get("ok") == "1", mismatch
    assert mismatch.get("match") is False


def test_export_bundle_constants_and_dataset_export(sign_project, workroot):
    base = sign_project["base"]
    session = sign_project["session"]
    export_dir = workroot / "p4_exports"
    payload = {
        "session": session,
        "export_dir": str(export_dir),
        "model_name": "model",
        "array_name": "g_model",
        "ood_sign_min": 1.0,
        "ood_sign_max": 60.0,
        "ood_max_prob": 0.55,
        "ood_entropy_max": 0.80,
        "sign_sequence": "A12",
        "sign_sequences": ["A12"],
        "reading_order": "rtl",
        "capture_frame_side": 96,
        "preprocess_frame_side": 96,
    }
    status, exported = _call(base, "/export/run", payload)
    assert status == 200 and exported.get("ok") == "1", exported
    files = {p.name for p in export_dir.iterdir() if p.is_file()}
    assert files == {
        "labels.txt",
        "model.tflite",
        "model_model_data.cpp",
        "model_model_data.h",
        "model_resolver.h",
        "model_settings.cpp",
        "model_settings.h",
    }
    header = (export_dir / "model_settings.h").read_text(encoding="utf-8")
    assert "#define TM_TARGET_SIGN" in header and '"A12"' in header
    assert "kSignMatchMinProb = 0.550000f" in header
    assert "kSignReadingOrder = 1" in header
    assert "TM_MODEL_INPUT_SIDE 28" in header
    assert "TM_PREPROCESS_FRAME_SIDE 96" in header
    assert "TM_CAPTURE_FRAME_SIDE 96" in header
    assert "kNumChannels = 1" in header

    # A second export without overwrite must ask for confirmation, then
    # succeed with overwrite=1.
    status, conflict = _call(base, "/export/run", payload)
    assert status == 409 and conflict.get("needs_confirm") == "1", conflict
    status, overwritten = _call(base, "/export/run", dict(payload, overwrite=True))
    assert status == 200 and overwritten.get("ok") == "1", overwritten

    dataset_dir = workroot / "p4_dataset_export"
    status, dataset = _call(base, "/dataset/export", {"session": session, "export_dir": str(dataset_dir)})
    assert status == 200 and dataset.get("ok") == "1", dataset
    out = Path(dataset["export_dir"])
    assert out.is_dir()
    assert (out / "labels.txt").is_file()
    assert (out / "labels.json").is_file()
    assert {p.name for p in out.iterdir() if p.is_dir()} == {"A", "1", "2"}


# ---------------------------------------------------------------------------
# Browser integration
# ---------------------------------------------------------------------------


def _launch(exc_handler=None):
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    try:
        manager = sync_playwright().start()
        browser = manager.chromium.launch(headless=True)
    except (PlaywrightError, Exception) as exc:  # pragma: no cover - env dependent
        pytest.skip(f"Chromium unavailable for Playwright: {exc}")
    return manager, browser


def _open_project(page, base, project_entry):
    page.route(
        "**/projects/recent**",
        lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps({"ok": "1", "projects": [project_entry]}),
        ),
    )
    page.goto(base, wait_until="load")
    row = page.locator("#recentRows .recent-row").filter(has_text=project_entry["name"]).first
    row.wait_for(state="visible", timeout=20000)
    row.click()
    page.wait_for_function(
        "() => document.querySelectorAll('#classBoard .class-card').length >= 2",
        timeout=20000,
    )


def test_preview_board_is_structurally_stable_and_export_is_real(image_project):
    manager, browser = _launch()
    base = image_project["base"]
    entry = dict(image_project["project"])
    entry["name"] = Path(image_project["path"]).name
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    # A 404 from /preview/predict is the expected "no physical camera" path
    # in CI; only real script errors fail the test.
    page.on(
        "console",
        lambda m: errors.append("C:" + m.text)
        if m.type == "error" and "Failed to load resource" not in m.text
        else None,
    )
    try:
        _open_project(page, base, entry)
        page.evaluate('document.querySelector(\'.page-tab[data-page="preview"]\').click()')
        page.wait_for_timeout(800)
        assert page.locator("#previewLocked").is_hidden()

        b64 = base64.b64encode(image_project["test_image"].read_bytes()).decode("ascii")
        page.evaluate(
            """async ({b64}) => {
              const bin = atob(b64);
              const bytes = new Uint8Array(bin.length);
              for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
              const file = new File([bytes], 'p4_probe.png', {type: 'image/png'});
              const dt = new DataTransfer();
              dt.items.add(file);
              const stage = document.getElementById('previewStage');
              stage.dispatchEvent(new DragEvent('dragover', {bubbles: true, dataTransfer: dt}));
              stage.dispatchEvent(new DragEvent('drop', {bubbles: true, dataTransfer: dt}));
            }""",
            {"b64": b64},
        )
        page.wait_for_function(
            "() => { const i = document.getElementById('previewFrameImg'); return i && i.src.startsWith('data:image'); }",
            timeout=60000,
        )
        page.wait_for_timeout(700)
        assert page.locator("#outputRows .out-row").count() >= 2
        assert page.locator("#modelSourceChip").inner_text().startswith("MODEL ·")
        assert "RGB" in page.locator("#stageFormat").inner_text() or "GRAY" in page.locator("#stageFormat").inner_text()

        # IRON RULE: frames only mutate style/text/src — identical nodes.
        page.evaluate(
            "() => { window.__row0 = document.querySelector('#outputRows .out-row'); window.__rowCount = document.getElementById('outputRows').childNodes.length; }"
        )
        page.wait_for_timeout(2600)
        assert page.evaluate("() => window.__row0 === document.querySelector('#outputRows .out-row')")
        assert page.evaluate("() => window.__rowCount === document.getElementById('outputRows').childNodes.length")

        # Orig swaps pixels only.  ROI OFF is the full-frame + green-box state.
        raw_before = page.evaluate("() => document.getElementById('previewFrameImg').src")
        page.locator('.hud-toggle[data-hud="orig"]').click()
        page.wait_for_timeout(800)
        raw_after = page.evaluate("() => document.getElementById('previewFrameImg').src")
        assert raw_before != raw_after
        roi_btn = page.locator('.hud-toggle[data-hud="roi"]')
        if "is-active" in (roi_btn.get_attribute("class") or ""):
            roi_btn.click()
        page.wait_for_timeout(1400)
        assert page.locator("#roiOverlay").is_hidden() is False

        # Light/dark both keep the same structure.
        theme_before = page.evaluate("() => document.documentElement.dataset.theme || ''")
        page.evaluate("() => window.AIoScoutNativeMenu && window.AIoScoutNativeMenu.dispatch && window.AIoScoutNativeMenu.dispatch('toggle-theme')")
        page.wait_for_timeout(400)
        theme_after = page.evaluate("() => document.documentElement.dataset.theme || ''")
        assert theme_after and theme_after != theme_before
        assert page.locator("#outputRows .out-row").count() >= 2

        # Real export from the modal.
        page.locator("#btnExport").click()
        page.wait_for_timeout(400)
        assert page.locator("#modalRoot .export-file").count() == 7
        export_dir = Path(image_project["folder"]) / "exports_e2e"
        page.locator("#exportPathPreview").fill(str(export_dir) + "/")
        page.locator('#modalRoot [data-modal-action="1"]').click()
        page.wait_for_timeout(2500)
        files = {p.name for p in export_dir.iterdir()} if export_dir.exists() else set()
        assert "model.tflite" in files and "model_settings.h" in files and "labels.txt" in files

        # "Preview Headers" / "Browse exports" are intentionally gone from
        # the Export card (04 PREVIEW keeps path + files + Export Model).
        # The /fs routes those actions used are still verified directly.
        header_text = page.evaluate(
            "async (p) => (await fetch('/fs/file?path=' + encodeURIComponent(p))).text()",
            str(export_dir / "model_settings.h"),
        )
        assert "kModelInputSide" in header_text and "kNumChannels" in header_text and "Auto-generated" in header_text
        listing = page.evaluate(
            "async (p) => await (await fetch('/fs/list?path=' + encodeURIComponent(p))).json()",
            str(export_dir),
        )
        assert len([e for e in listing.get("entries", []) if not e.get("is_dir")]) >= 7, listing
        assert errors[:3] == []
    finally:
        browser.close()
        manager.stop()


def test_sign_preview_synth_and_mismatch(sign_project):
    manager, browser = _launch()
    base = sign_project["base"]
    entry = dict(sign_project["project"])
    entry["name"] = Path(sign_project["path"]).name
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    errors: list[str] = []
    preview_requests: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda req: preview_requests.append(req.url) if "/preview/" in req.url else None)
    try:
        _open_project(page, base, entry)
        page.evaluate('document.querySelector(\'.page-tab[data-page="preview"]\').click()')
        page.wait_for_timeout(800)
        # Synthetic plate controls live on the sign preview card; the global
        # toolbar switch maps Local -> the upload/synth surface.
        page.evaluate("() => document.querySelector('[data-toolbar-source=\"local\"]').click()")
        page.wait_for_timeout(300)
        page.locator('[data-fs-cancel="1"]').click()
        page.wait_for_timeout(200)
        assert page.locator("#signPreviewBar").is_visible()
        page.locator('.pv-synth[data-preview-synth="match"]').click()
        page.wait_for_function(
            "() => [...document.querySelectorAll('.signmatch-slot [data-slot-read]')].length === 3"
            " && [...document.querySelectorAll('.signmatch-slot [data-slot-read]')].every(n => n.textContent !== '—')",
            timeout=90000,
        )
        assert page.locator(".signmatch-slot").count() == 3
        assert page.locator(".signmatch-slot [data-slot-want]").all_inner_texts() == ["A", "1", "2"]
        assert page.locator("#resultVerdict").inner_text() == "YES — WHITELIST MATCH"
        assert "WANT A12" in page.locator("#resultClass").inner_text()
        assert "3×28×28" in page.locator("#stageFormat").inner_text().replace(" ", "")

        # Vertical fader bank: six tall tracks; dragging up raises the value.
        tracks = page.locator("#pagePreview .fader-track")
        assert tracks.count() == 6
        track_box = tracks.first.bounding_box()
        assert track_box and track_box["height"] > track_box["width"], track_box
        dark_before = int(page.locator("#darkSlider").input_value())
        cx = track_box["x"] + track_box["width"] / 2
        page.mouse.move(cx, track_box["y"] + track_box["height"] - 12)
        page.mouse.down()
        page.mouse.move(cx, track_box["y"] + 12, steps=6)
        page.mouse.up()
        page.wait_for_timeout(300)
        assert int(page.locator("#darkSlider").input_value()) > dark_before

        # Put the window back inside the sign's ink range.  An impossible
        # Dark above every plate pixel is a genuine "no contour" frame, and
        # the overlay is now deliberately hidden for it (see below).
        page.evaluate(
            """() => {
              const el = document.getElementById('darkSlider');
              el.value = '40';
              el.dispatchEvent(new Event('input', {bubbles: true}));
            }"""
        )
        page.wait_for_timeout(1400)

        # SPEC 1: ROI OFF = FULL frame + green box (any Orig);
        # ROI ON = the SEGMENTED 3-SLOT STRIP, no box; Orig swaps pixels.
        roi_btn = page.locator('[data-hud="roi"]')
        orig_btn = page.locator('[data-hud="orig"]')
        if "is-active" in (roi_btn.get_attribute("class") or ""):
            roi_btn.click()  # ROI OFF
        page.wait_for_timeout(1400)
        assert page.locator("#roiOverlay").evaluate("el => el.hidden") is False
        border = page.evaluate(
            "() => getComputedStyle(document.getElementById('roiOverlay')).borderTopColor"
        )
        assert border == "rgb(0, 230, 118)", border
        # One crisp green divider per detected slot, never orange thirds.
        assert page.locator("#roiSlotLayer .roi-slot").count() == 3
        slot_color = page.evaluate(
            "() => getComputedStyle(document.querySelector('#roiSlotLayer .roi-slot')).borderTopColor"
        )
        assert slot_color == "rgb(0, 230, 118)", slot_color
        full_roi_off = page.locator("#previewFrameImg").get_attribute("src") or ""
        full_w = page.evaluate(
            "() => document.getElementById('previewFrameImg').naturalWidth"
        )

        # ROI OFF + Orig ON: full raw frame, box still visible.
        orig_btn.click()
        page.wait_for_timeout(1400)
        raw_roi_off = page.locator("#previewFrameImg").get_attribute("src") or ""
        assert raw_roi_off != full_roi_off
        assert page.locator("#roiOverlay").evaluate("el => el.hidden") is False
        assert page.evaluate(
            "() => document.getElementById('previewFrameImg').naturalWidth"
        ) == full_w

        # ROI ON + Orig ON: the raw 3-slot strip, box hidden.
        roi_btn.click()
        page.wait_for_timeout(1400)
        assert page.locator("#roiOverlay").evaluate("el => el.hidden") is True
        crop_raw = page.locator("#previewFrameImg").get_attribute("src") or ""
        crop_h = page.evaluate(
            "() => document.getElementById('previewFrameImg').naturalHeight"
        )
        assert crop_h == 84, crop_h

        # ROI ON + Orig OFF: cropped processed frame, box hidden, pixels differ.
        orig_btn.click()
        page.wait_for_timeout(1400)
        assert page.locator("#roiOverlay").evaluate("el => el.hidden") is True
        crop_proc = page.locator("#previewFrameImg").get_attribute("src") or ""
        assert crop_proc != crop_raw

        # Upload mode is a static test image: the Live Input gate is hidden
        # and input is forced ON so the frame always renders.
        assert page.locator('[data-hud="input"]').is_hidden()
        assert page.locator("#previewStageStatus").evaluate("el => el.hidden") is True
        assert page.locator("#previewFrameImg").evaluate("el => el.hidden") is False
        assert page.locator("#previewUploadBtn").inner_text().strip() == "Upload Test Image…"

        # The toolbar's 3-way switch owns the preview source after every
        # re-render (the in-card Web/Device/Upload tabs were removed).
        page.evaluate("() => document.querySelector('[data-toolbar-source=\"device\"]').click()")
        page.wait_for_timeout(300)
        assert page.get_attribute("#toolbarSourceSwitch", "data-source") == "device"
        assert page.locator('[data-toolbar-source="device"]').evaluate(
            "el => el.classList.contains('is-active')"
        )
        page.evaluate("() => document.querySelector('[data-toolbar-source=\"local\"]').click()")
        page.wait_for_timeout(500)
        cancel = page.locator('[data-fs-cancel="1"]')
        if cancel.count():
            cancel.click()
            page.wait_for_timeout(200)
        assert page.get_attribute("#toolbarSourceSwitch", "data-source") == "local"
        assert page.locator('[data-toolbar-source="local"]').evaluate(
            "el => el.classList.contains('is-active')"
        )
        assert page.locator("#signPreviewBar").is_visible()

        page.evaluate(
            "() => { window.__slot0 = document.querySelector('.signmatch-slot'); window.__slotCount = document.getElementById('signSlots').childNodes.length; }"
        )
        page.wait_for_timeout(2200)
        assert page.evaluate("() => window.__slot0 === document.querySelector('.signmatch-slot')")
        assert page.evaluate("() => window.__slotCount === document.getElementById('signSlots').childNodes.length")

        page.locator('.pv-synth[data-preview-synth="mismatch"]').click()
        page.wait_for_function(
            "() => document.getElementById('resultVerdict').textContent === 'NO — REJECTED'",
            timeout=90000,
        )
        assert page.locator("#resultVerdict").inner_text() == "NO — REJECTED"
        assert "ood" in (page.locator("#resultBanner").get_attribute("class") or "")
        assert errors[:3] == []
    finally:
        browser.close()
        manager.stop()
