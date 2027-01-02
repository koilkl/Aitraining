"""Phase 3: real 03 TRAIN telemetry, cooperative cancel, and ./backup/ snapshots.

The HTTP layer drives the real controller + trainer on tiny 32×32 datasets.
The browser layer proves the shell renders the REAL history/confusion/KPIs and
that Backup + Cancel reach the backend routes.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SHELL = REPO_ROOT / "AIoScout_UI_Shell.html"


def _call(base: str, path: str, payload: dict | None = None, timeout: int = 180):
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


def _png(path: Path, color=(200, 30, 30), side: int = 32) -> Path:
    from PIL import Image

    Image.new("RGB", (side, side), color).save(path)
    return path


def _wait_done(base: str, session: str, timeout_s: float = 120.0) -> dict:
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


@pytest.fixture()
def workdir():
    root = Path(tempfile.mkdtemp(prefix="aioscout_phase3_"))
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _make_project(base: str, root: Path, name: str, per_class: int = 4):
    status, new = _call(
        base,
        "/project/new",
        {
            "type": "image",
            "folderName": name,
            "parent": str(root),
            "classes": ["red", "blue"],
        },
    )
    assert status == 200 and new.get("ok") == "1", new
    session = new["session"]
    for i in range(per_class):
        red = _png(root / f"{name}_r{i}.png", (220, 30, 30))
        blue = _png(root / f"{name}_b{i}.png", (30, 30, 220))
        _call(base, "/samples/import_paths", {"session": session, "class": "red", "paths": [str(red)]})
        _call(base, "/samples/import_paths", {"session": session, "class": "blue", "paths": [str(blue)]})
    return {"session": session, "path": new["path"], "folder": new.get("folder") or str(Path(new["path"]).parent)}


# ---------------------------------------------------------------------------
# Static contract
# ---------------------------------------------------------------------------


def test_shell_has_no_synthetic_training_timers():
    text = SHELL.read_text(encoding="utf-8")
    # The old patch invented accuracy/loss curves and a hash-based matrix.
    assert "TYPE_META" not in text
    assert "buildMatrix" not in text
    assert "Math.exp(-patch.progress" not in text
    for marker in (
        "/train/cancel",
        "/train/status",
        "confusion_matrix",
        "tflite_size_bytes",
        "latency_ms",
        "/backup/list",
        "/backup/restore_class",
        "hydrateStatus",
    ):
        assert marker in text, f"shell is missing Phase 3 wiring marker: {marker}"


# ---------------------------------------------------------------------------
# HTTP integration
# ---------------------------------------------------------------------------


def test_train_status_reports_real_history_matrix_and_kpis(live_controller, workdir):
    base = f"http://127.0.0.1:{live_controller._port}"
    project = _make_project(base, workdir, "p3_rgb")
    session = project["session"]
    cfg = {
        "img_size": 32,
        "epochs": 3,
        "batch_size": 2,
        "validation_split": 0.25,
        "auto_adjust_batch_and_epochs": False,
        "color_mode": "rgb",
        "channels": 3,
        "learning_rate": 0.001,
    }
    status, started = _call(base, "/train/start", {"session": session, "cfg": cfg})
    assert status == 200 and started.get("ok") == "1", started
    final = _wait_done(base, session)
    assert final.get("running") == "0" and final.get("done") == "1"
    assert final.get("cancelled") == "0" and not final.get("error")

    history = final.get("history") or []
    assert len(history) >= 1
    for entry in history:
        assert "epoch" in entry and "loss" in entry
        assert "accuracy" in entry
        assert "val_loss" in entry or "val_accuracy" in entry

    labels = final.get("confusion_labels") or []
    matrix = final.get("confusion_matrix") or []
    assert labels == ["red", "blue"] or sorted(labels) == ["blue", "red"]
    assert len(matrix) == 2 and all(len(row) == 2 for row in matrix)
    assert sum(sum(row) for row in matrix) == 8  # 4 red + 4 blue self-check

    assert final.get("tensor_shape") == [32, 32, 3]
    assert int(final.get("tflite_size_bytes") or 0) > 0
    assert float(final.get("latency_ms") or 0) > 0
    assert float(final["metrics"]["val_accuracy"]) >= 0.0
    assert final.get("dataset_dirty_since_train") == "0"

    # TRAIN snapshots are intentionally packaged OFF the training thread
    # (done='1' is set first so Preview can open immediately), so poll for
    # the archive instead of racing it right after `done`.
    deadline = time.time() + 15.0
    while True:
        status, backups = _call(base, f"/backup/list?session={session}")
        assert status == 200 and backups.get("ok") == "1"
        if any(entry["trigger"] == "TRAIN" for entry in backups["backups"]):
            break
        if time.time() >= deadline:
            raise AssertionError(f"TRAIN backup not packaged within 15s: {backups}")
        time.sleep(0.25)

    # RGB vs Gray parity: the SAME project trains a 1-channel tensor when the
    # request says grayscale, and a dataset edit is cleared only on success.
    extra = _png(workdir / "p3_rgb_extra.png", (200, 10, 10))
    _call(base, "/samples/import_paths", {"session": session, "class": "red", "paths": [str(extra)]})
    _status, dirty = _call(base, f"/train/status?session={session}")
    assert dirty.get("dataset_dirty_since_train") == "1"

    gray_cfg = dict(cfg, color_mode="grayscale", channels=1, epochs=2)
    _status, started = _call(base, "/train/start", {"session": session, "cfg": gray_cfg})
    assert started.get("ok") == "1", started
    gray = _wait_done(base, session)
    assert gray.get("tensor_shape") == [32, 32, 1]
    assert gray.get("dataset_dirty_since_train") == "0"


def test_train_cancel_removes_partial_run(live_controller, workdir):
    base = f"http://127.0.0.1:{live_controller._port}"
    project = _make_project(base, workdir, "p3_cancel")
    session = project["session"]
    workspace = Path(project["folder"])
    runs_dir = workspace / "runs"
    before = sorted(p.name for p in runs_dir.iterdir()) if runs_dir.exists() else []

    cfg = {
        "img_size": 32,
        "epochs": 300,
        "batch_size": 2,
        "validation_split": 0.25,
        "auto_adjust_batch_and_epochs": False,
        "color_mode": "rgb",
        "channels": 3,
    }
    status, started = _call(base, "/train/start", {"session": session, "cfg": cfg})
    assert status == 200 and started.get("ok") == "1", started
    time.sleep(0.4)
    status, cancel = _call(base, "/train/cancel", {"session": session})
    assert status == 200 and cancel.get("ok") == "1", cancel

    final = _wait_done(base, session, timeout_s=90)
    assert final.get("cancelled") == "1", final
    assert final.get("error") == ""
    assert final.get("running") == "0" and final.get("done") == "1"
    after = sorted(p.name for p in runs_dir.iterdir()) if runs_dir.exists() else []
    assert after == before  # the partial run directory was deleted


def test_backup_snapshot_lifecycle(live_controller, workdir):
    base = f"http://127.0.0.1:{live_controller._port}"
    project = _make_project(base, workdir, "p3_backup", per_class=2)
    session = project["session"]

    status, saved = _call(
        base,
        "/project/save",
        {"session": session, "save_path": project["path"], "project_state": {"classes": ["red", "blue"]}},
    )
    assert status == 200 and saved.get("ok") == "1"
    status, listing = _call(base, f"/backup/list?session={session}")
    assert status == 200 and listing.get("ok") == "1"
    snapshot = next(entry for entry in listing["backups"] if entry["trigger"] == "SAVE")
    assert snapshot["filename"].startswith("backup_")
    assert snapshot["filename"].endswith(".tmproj")
    assert snapshot["timestamp"]
    assert snapshot["sample_count"] == 4
    assert snapshot["class_count"] == 2
    assert snapshot["manifest"]["runtime_config"]["project_type"] == "image"
    assert snapshot["manifest"]["runtime_config"]["img_size"] == 160

    # Add a sample, then restore ONLY the class from the snapshot.
    extra = _png(workdir / "p3_backup_extra.png", (150, 10, 10))
    _call(base, "/samples/import_paths", {"session": session, "class": "red", "paths": [str(extra)]})
    status, restored = _call(
        base,
        "/backup/restore_class",
        {"session": session, "path": snapshot["path"], "class": "red"},
    )
    assert status == 200 and restored.get("ok") == "1", restored
    assert restored["restored"] == 2
    assert restored["counts"]["red"] == 2

    # Clear a class, then restore the WHOLE snapshot.
    _call(base, "/samples/clear", {"session": session, "class": "blue"})
    _status, cleared = _call(base, f"/class_state?session={session}&class=blue")
    assert cleared["count"] == "0"
    status, full = _call(
        base,
        "/backup/restore",
        {"session": session, "path": snapshot["path"], "confirm": "1"},
    )
    assert status == 200 and full.get("ok") == "1", full
    assert full["state"]["counts"]["blue"] == 2

    # Delete safely, then prove retention keeps only the configured count.
    status, deleted = _call(base, "/backup/delete", {"session": session, "path": snapshot["path"]})
    assert status == 200 and deleted.get("ok") == "1"
    _status, listing = _call(base, f"/backup/list?session={session}")
    assert all(entry["path"] != snapshot["path"] for entry in listing["backups"])

    for _ in range(7):
        _call(
            base,
            "/project/save",
            {"session": session, "save_path": project["path"], "project_state": {"classes": ["red", "blue"]}},
        )
    _status, settings = _call(base, "/settings/global")
    limit = int(float(str((settings.get("settings") or {}).get("retention") or 5)))
    _status, listing = _call(base, f"/backup/list?session={session}")
    assert len(listing["backups"]) <= max(1, limit)


# ---------------------------------------------------------------------------
# Browser integration
# ---------------------------------------------------------------------------


@pytest.fixture()
def browser_page(live_controller, workdir):
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    base = f"http://127.0.0.1:{live_controller._port}"
    project = _make_project(base, workdir, "p3_ui")
    _status, new = _call(base, "/project/state?session=" + project["session"])
    entry = {
        "id": "phase3-e2e",
        "name": Path(project["path"]).name,
        "type": "image",
        "project_type": "image",
        "time": "now",
        "path": project["path"],
        "folder": project["folder"],
        "exportsDir": str(Path(project["folder"]) / "exports"),
        "backupDir": str(Path(project["folder"]) / "backup"),
        "backups": [],
        "trained": False,
        "classes": [
            {"id": "c1", "name": "red", "samples": 4, "glyph": "RED"},
            {"id": "c2", "name": "blue", "samples": 4, "glyph": "BLU"},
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
    try:
        manager = sync_playwright().start()
        browser = manager.chromium.launch(headless=True)
    except (PlaywrightError, Exception) as exc:  # pragma: no cover - env dependent
        pytest.skip(f"Chromium unavailable for Playwright: {exc}")
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    requests: list[tuple[str, str]] = []
    page.on(
        "request",
        lambda req: requests.append((req.url, req.post_data or ""))
        if "/train/" in req.url or "/backup/" in req.url
        else None,
    )
    page.route(
        "**/projects/recent**",
        lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps({"ok": "1", "projects": [entry]}),
        ),
    )
    page.goto(base, wait_until="load")
    row = page.locator("#recentRows .recent-row").filter(has_text=entry["name"]).first
    row.wait_for(state="visible", timeout=20000)
    row.click()
    page.wait_for_function(
        "() => document.querySelectorAll('#classBoard .class-card').length >= 2",
        timeout=20000,
    )
    try:
        yield page, requests, project
    finally:
        browser.close()
        manager.stop()


def test_train_page_renders_real_telemetry_and_cancels(browser_page):
    page, requests, _project = browser_page
    # Keep the toy run fast; the backend's auto-adjust still bounds it.
    page.select_option("#toolbarInputSize", "96 × 96")
    page.evaluate('document.querySelector(\'.page-tab[data-page="train"]\').click()')
    page.wait_for_timeout(1200)
    page.locator("#btnTrain").click()
    page.wait_for_function(
        "() => /Model Trained|Retrain Recommended/.test(document.getElementById('statusText').textContent)",
        timeout=180000,
    )
    page.wait_for_timeout(400)
    assert "/train/start" in "\n".join(url for url, _ in requests)
    start_bodies = [body for url, body in requests if "/train/start" in url]
    assert any('"color_mode":"rgb"' in body for body in start_bodies)

    acc_points = (page.get_attribute("#accLine", "points") or "").split()
    loss_points = (page.get_attribute("#lossLine", "points") or "").split()
    assert len(acc_points) >= 2 and len(loss_points) >= 2
    assert page.locator("#trainConfusion .tr-conf-cell").count() >= 4
    assert page.locator("#trainConfusionMeta").inner_text().endswith("VALIDATED")
    assert page.locator("#kpiAcc").inner_text().endswith("%")
    assert page.locator("#kpiLoss").inner_text() != "—"
    assert page.locator("#kpiFlash").inner_text() != "—"
    assert page.locator("#kpiLatency").inner_text() != "—"
    assert "epoch" in page.locator("#trainConsole").inner_text().lower()
    assert "96 × 96 × 3" in page.locator("#trainTensorShape").inner_text()

    # The real TRAIN snapshot is packaged asynchronously after done='1'.
    # 01 COLLECT's Backup source tab is gone by design (Project Backups now
    # live behind the System Menu / ⌘K), so verify the backend contract the
    # UI consumes directly.
    page.wait_for_function(
        """async () => {
          const s = window.AIoScoutBridge && window.AIoScoutBridge.session;
          if (!s) return false;
          const r = await fetch('/backup/list?session=' + encodeURIComponent(s));
          const d = await r.json();
          return d.ok === '1' && (d.backups || []).some(
            (b) => String(b.trigger || '').toUpperCase() === 'TRAIN'
          );
        }""",
        timeout=30000,
    )
    assert any("/backup/list" in url for url, _ in requests)

    # Stop / Cancel Run is wired to POST /train/cancel.
    page.evaluate('document.querySelector(\'.page-tab[data-page="train"]\').click()')
    page.wait_for_timeout(600)
    page.locator("#btnTrain").click()
    page.wait_for_timeout(1200)
    page.locator("#btnTrain").click()  # now labelled Stop / Cancel Run
    page.wait_for_function(
        "() => { const p = window.AIoScoutTrainPatch && window.AIoScoutTrainPatch.state; return !!p && !p.running; }",
        timeout=120000,
    )
    assert any("/train/cancel" in url for url, _ in requests)
