"""Freeze/deadlock regression: MJPEG generation, burst capture, stage churn.

The WKWebView HTTP/1.1 pool is only six connections wide.  A stale MJPEG
generator, a hung /live/* request, or a lock held across camera open/read can
consume those sockets and freeze every later request.  These tests drive the
real RecordController with synthetic live frames, then (where Chromium is
available) the real shell over that controller.
"""
from __future__ import annotations

import io
import json
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SHELL = REPO_ROOT / "AIoScout_UI_Shell.html"


def _png_bytes(color=(50, 60, 70), size=(96, 96)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _jpeg_bytes() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (96, 96), (50, 60, 70)).save(buf, format="JPEG")
    return buf.getvalue()


def _request(base: str, path: str, payload: dict | None = None, timeout: float = 10.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(
        base + path,
        data=data,
        headers=headers,
        method="POST" if data is not None else "GET",
    )
    started = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as res:
        raw = res.read()
        status = res.status
        elapsed = time.monotonic() - started
    try:
        body = json.loads(raw.decode("utf-8"))
    except Exception:
        body = {}
    return status, body, elapsed


def _get(base: str, path: str, timeout: float = 5.0):
    return _request(base, path, None, timeout)


@pytest.fixture()
def controller_and_project():
    from record_controller import RecordController

    root = Path(tempfile.mkdtemp(prefix="aioscout_stress_"))
    ctl = RecordController()
    ctl.start()
    base = f"http://127.0.0.1:{ctl._port}"
    try:
        status, data, _ = _request(
            base,
            "/project/new",
            {
                "type": "image",
                "folderName": "stress_project",
                "parent": str(root),
                "classes": ["Class 1", "Class 2"],
            },
        )
        assert status == 200 and data.get("ok") == "1", data
        session = data["session"]
        png = _png_bytes()
        jpeg = _jpeg_bytes()

        # Synthetic live producer: no camera hardware is needed, but every
        # /live/{status,mjpeg,capture} path runs through the real handlers.
        ctl._ensure_live = lambda *args, **kwargs: None
        ctl._get_live_jpeg = lambda session_id, source: jpeg
        ctl._get_live_capture_fresh = lambda session_id, source, timeout_s=0.4: png
        key = ctl._live_key(session, "webcam")
        with ctl._lock:
            ctl._active_source[session] = "webcam"
            ctl._live[key] = {
                "running": True,
                "gen": 1,
                "last_touch": time.time(),
                "_preview_ts": time.time(),
                "_capture_ts": time.time(),
                "preview_png": png,
                "capture_png": png,
                "preview_jpeg": jpeg,
                "_jpeg_ts": time.time(),
                "error": "",
                "actual": {},
                "source": "webcam",
                "cfg": ctl._configs.get(session),
            }
        # New architecture: /live/capture consumes this in-memory frame.
        with ctl._latest_frame_lock:
            ctl._latest_capture_frames[key] = {
                "kind": "png",
                "data": png,
                "ts": time.time(),
            }
        yield {
            "controller": ctl,
            "base": base,
            "session": session,
            "path": data.get("path"),
            "folder": data.get("folder") or str(Path(data["path"]).parent),
            "png": png,
            "jpeg": jpeg,
        }
    finally:
        try:
            ctl.stop()
        except Exception:
            pass
        shutil.rmtree(root, ignore_errors=True)


def _open_mjpeg(base: str, session: str, timeout: float = 1.0):
    import http.client

    conn = http.client.HTTPConnection("127.0.0.1", int(base.rsplit(":", 1)[1]), timeout=timeout)
    conn.request("GET", f"/live/mjpeg?session={quote(session)}&source=webcam")
    response = conn.getresponse()
    assert response.status == 200, response.status
    first = response.read(2048)
    assert first
    return conn, response, first


def _read_to_eof(response, timeout_s: float = 1.0) -> float:
    started = time.monotonic()
    try:
        response.read()
    except Exception:
        pass
    return time.monotonic() - started


def test_mjpeg_generation_token_closes_old_stream_fast(controller_and_project):
    base = controller_and_project["base"]
    session = controller_and_project["session"]
    ctl = controller_and_project["controller"]
    baseline_threads = threading.active_count()
    c1, r1, _ = _open_mjpeg(base, session)
    time.sleep(0.05)
    c2, r2, _ = _open_mjpeg(base, session)
    # Starting stream 2 must invalidate stream 1 within ~one 20 ms tick.
    elapsed = _read_to_eof(r1)
    assert elapsed < 0.3, elapsed
    assert ctl.active_mjpeg_streams <= 1
    started = time.monotonic()
    status, body, _ = _request(base, "/live/close", {"session": session, "source": "webcam"})
    assert status == 200 and body.get("ok") == "1"
    elapsed = _read_to_eof(r2)
    assert elapsed < 0.3, elapsed
    assert ctl.active_mjpeg_streams == 0
    assert time.monotonic() - started < 0.5
    time.sleep(0.3)
    assert threading.active_count() <= baseline_threads + 2, (
        baseline_threads, threading.active_count()
    )
    c1.close()
    c2.close()


def test_burst_capture_and_live_api_latency(controller_and_project):
    base = controller_and_project["base"]
    session = controller_and_project["session"]
    ctl = controller_and_project["controller"]

    def capture(_index: int):
        return _get(
            base,
            f"/live/capture?session={quote(session)}&source=webcam&class={quote('Class 1')}",
            timeout=5.0,
        )

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(capture, range(15)))
    assert all(status == 200 and body.get("ok") == "1" for status, body, _ in results)
    assert max(elapsed for _, _, elapsed in results) < 0.2, max(elapsed for _, _, elapsed in results)

    for _ in range(10):
        status, body, elapsed = _get(base, f"/live/status?session={quote(session)}")
        assert status == 200 and body.get("ok") == "1"
        assert elapsed < 0.2, elapsed
        _request(base, "/live/close", {"session": session, "source": "webcam"})
        # Fake producer remains available for the next status/capture round.
        key = ctl._live_key(session, "webcam")
        with ctl._lock:
            ctl._active_source[session] = "webcam"
            ctl._live[key]["running"] = True
            ctl._live[key]["_capture_ts"] = time.time()

    status, body, elapsed = _get(base, f"/live/status?session={quote(session)}")
    assert status == 200 and elapsed < 0.2
    assert ctl.active_mjpeg_streams == 0


def _launch_browser():
    from playwright.sync_api import sync_playwright

    manager = sync_playwright().start()
    browser = manager.chromium.launch(headless=True)
    return manager, browser


def test_shell_survives_rapid_stage_switch_and_reopen(controller_and_project):
    if not SHELL.exists():
        pytest.skip("shell unavailable")
    base = controller_and_project["base"]
    session = controller_and_project["session"]
    ctl = controller_and_project["controller"]
    try:
        manager, browser = _launch_browser()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"Chromium unavailable: {exc}")

    project_entry = {
        "id": "stress-e2e",
        "name": Path(controller_and_project["path"]).name,
        "type": "image",
        "project_type": "image",
        "time": "now",
        "path": controller_and_project["path"],
        "folder": controller_and_project["folder"],
        "session": session,
        "exportsDir": str(Path(controller_and_project["folder"]) / "exports"),
        "backupDir": str(Path(controller_and_project["folder"]) / "backup"),
        "backups": [],
        "trained": False,
        "classes": [
            {"id": "c1", "name": "Class 1", "samples": 0, "glyph": "CL1"},
            {"id": "c2", "name": "Class 2", "samples": 0, "glyph": "CL2"},
        ],
        "settings": {
            "frameSide": "96 × 96",
            "channels": 1,
            "reading_order": "ltr",
            "fps": 8,
            "camera": "ESP32-P4 Serial or USB Webcam (UVC)",
            "port": "",
            "baud": 921600,
            "syncWord": "0xAA55",
            "ood": {"maxProb": 0.4, "entropy": 0.85, "signMin": 0.3, "signMax": 70},
            "emnist": {"enabled": True, "perClass": 200},
        },
        "train_cfg": {"reading_order": "ltr", "sign_sequences": []},
        "licenses": [],
    }
    errors: list[str] = []
    failed: list[str] = []
    page = None
    try:
        page = browser.new_page(viewport={"width": 1280, "height": 820})
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("requestfailed", lambda request: failed.append(request.url))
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

        # Burst 15 captures while the shell owns the live stream.
        def capture(_index: int):
            return _get(
                base,
                f"/live/capture?session={quote(session)}&source=webcam&class={quote('Class 1')}",
                timeout=5.0,
            )

        with ThreadPoolExecutor(max_workers=5) as pool:
            results = list(pool.map(capture, range(15)))
        assert all(status == 200 and body.get("ok") == "1" for status, body, _ in results)
        assert page.evaluate("1 + 1") == 2

        # Rapid 01 -> 02 -> 03 -> 04 -> 01 churn.
        for stage in ("edit", "train", "preview", "collect"):
            page.evaluate(f'document.querySelector(\'.page-tab[data-page="{stage}"]\').click()')
            page.wait_for_timeout(120)
            assert page.evaluate("1 + 1") == 2
        page.wait_for_timeout(300)

        # Back to Launcher, then reopen the same project.
        page.click("#btnReturnHome")
        page.wait_for_function("() => !document.querySelector('#launcherView').hidden", timeout=10000)
        page.wait_for_timeout(500)
        assert ctl.active_mjpeg_streams == 0, ctl.active_mjpeg_streams

        row = page.locator("#recentRows .recent-row").filter(has_text=project_entry["name"]).first
        row.wait_for(state="visible", timeout=10000)
        row.click()
        page.wait_for_function("() => !document.querySelector('#workspaceView').hidden", timeout=10000)
        assert page.evaluate("1 + 1") == 2
        assert not errors, errors
        # Intentional MJPEG abort on stage changes is not a failed API call;
        # any other failed request would be a real freeze symptom.
        unexpected = [url for url in failed if "/live/mjpeg" not in url]
        assert not unexpected, unexpected
    finally:
        if page is not None:
            page.close()
        browser.close()
        manager.stop()

def test_window_drag_ipc_is_throttled_and_inflight_guarded():
    """The launcher drag must never flood the synchronous pywebview bridge."""
    try:
        manager, browser = _launch_browser()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"Chromium unavailable: {exc}")
    page = None
    try:
        page = browser.new_page(viewport={"width": 1100, "height": 800})
        page.goto(SHELL.resolve().as_uri(), wait_until="load")
        page.wait_for_selector("#launcherDragStrip")
        page.evaluate(
            """() => {
              window.__dragCalls = 0;
              window.pywebview = { api: {
                begin_window_drag: () => Promise.resolve(true),
                window_drag_to: () => {
                  window.__dragCalls += 1;
                  return new Promise((resolve) => setTimeout(resolve, 25));
                }
              }};
            }"""
        )
        result = page.evaluate(
            """async () => {
              const strip = document.querySelector('#launcherDragStrip');
              const rect = strip.getBoundingClientRect();
              strip.dispatchEvent(new MouseEvent('mousedown', {
                bubbles: true, button: 0, buttons: 1,
                clientX: rect.left + 5, clientY: rect.top + 5
              }));
              const started = performance.now();
              for (let i = 1; i <= 120; i += 1) {
                document.dispatchEvent(new MouseEvent('mousemove', {
                  bubbles: true, buttons: 1,
                  clientX: rect.left + 5 + i,
                  clientY: rect.top + 5 + (i % 3)
                }));
                if (i % 6 === 0) await new Promise((resolve) => setTimeout(resolve, 20));
              }
              await new Promise((resolve) => setTimeout(resolve, 250));
              window.dispatchEvent(new MouseEvent('mouseup', {
                bubbles: true, button: 0, buttons: 0
              }));
              return {
                calls: window.__dragCalls,
                elapsed: performance.now() - started,
                active: window.AIoScoutWindowDrag.active
              };
            }"""
        )
        assert result["calls"] >= 1
        # <20 bridge calls/sec: even with a long synthetic gesture this stays
        # far below the old requestAnimationFrame rate.
        assert result["calls"] <= 16, result
        assert result["elapsed"] >= 400
        assert result["active"] is False

        # A never-resolving bridge call must stop all further moves.
        page.evaluate(
            """() => {
              window.__dragCalls = 0;
              window.pywebview.api.window_drag_to = () => {
                window.__dragCalls += 1;
                return new Promise(() => {});
              };
            }"""
        )
        stuck = page.evaluate(
            """async () => {
              const strip = document.querySelector('#launcherDragStrip');
              const rect = strip.getBoundingClientRect();
              strip.dispatchEvent(new MouseEvent('mousedown', {
                bubbles: true, button: 0, buttons: 1,
                clientX: rect.left + 5, clientY: rect.top + 5
              }));
              for (let i = 1; i <= 60; i += 1) {
                document.dispatchEvent(new MouseEvent('mousemove', {
                  bubbles: true, buttons: 1,
                  clientX: rect.left + 5 + i,
                  clientY: rect.top + 5
                }));
                if (i % 4 === 0) await new Promise((resolve) => setTimeout(resolve, 20));
              }
              await new Promise((resolve) => setTimeout(resolve, 300));
              const calls = window.__dragCalls;
              window.dispatchEvent(new MouseEvent('mouseup', {
                bubbles: true, button: 0, buttons: 0
              }));
              return { calls, active: window.AIoScoutWindowDrag.active };
            }"""
        )
        assert stuck["calls"] <= 1, stuck
        assert stuck["active"] is False
    finally:
        if page is not None:
            page.close()
        browser.close()
        manager.stop()

def test_preview_and_training_optimizations_are_wired():
    """Static contract for the 04 PREVIEW and 03 TRAIN fast paths."""
    shell = SHELL.read_text(encoding="utf-8")
    controller = (REPO_ROOT / "AItraining" / "record_controller.py").read_text(encoding="utf-8")
    trainer = (REPO_ROOT / "AItraining" / "trainer.py").read_text(encoding="utf-8")

    assert "const period = preview.source === 'device' ? 45 : 52;" in shell
    assert "period - elapsed" in shell
    assert "transition:width .06s linear" in shell
    assert "pred.unchanged === '1'" in shell
    assert "pendingImmediateTick" in shell
    assert "loop_token" in shell

    assert "num_threads=4" in controller
    assert "frame_seq" in controller
    assert "_preview_sig" in controller
    assert "TRAIN TIMING" in controller
    assert "train-backup" in controller
    assert "_sample_src_url" in controller

    assert "_BACKBONE_MODEL_CACHE" in (REPO_ROOT / "AItraining" / "ocr_trainer.py").read_text(encoding="utf-8")
    assert "min(32" in trainer
    assert "device_ctx" in trainer
    assert 'timings["fit_ms"]' in trainer
