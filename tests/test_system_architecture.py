"""Architecture regressions: training progress, zero-latency capture, menus.

These pin the three live-hardware failures:
1. 80-sample training must not plateau at "Preparing ROI dataset..." 1%.
2. /live/capture must answer from the latest in-memory frame with an inline
   thumbnail and no camera wait.
3. The native macOS menu must be deduplicated and the in-app ≡ must remain
   available.
"""
from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SHELL = REPO_ROOT / "AIoScout_UI_Shell.html"
LAUNCHER = REPO_ROOT / "AItraining" / "desktop_launcher.py"


def _post(base: str, path: str, body: dict):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get(base: str, path: str, timeout: float = 10.0):
    started = time.monotonic()
    with urllib.request.urlopen(base + path, timeout=timeout) as resp:
        raw = resp.read()
    return json.loads(raw.decode("utf-8")), time.monotonic() - started


# ---------------------------------------------------------------------------
# FIX 1 — 80-sample training must progress 1% -> 15% -> 100%
# ---------------------------------------------------------------------------


def test_train_80_samples_streams_progress_and_finishes(tmp_path):
    from PIL import Image

    import record_controller as rc

    dataset = tmp_path / "dataset"
    for cls, color in (("A", (40, 90, 180)), ("B", (210, 180, 40))):
        (dataset / cls).mkdir(parents=True)
        for index in range(40):
            Image.new(
                "RGB",
                (160, 160),
                (color[0] - index % 25, color[1] - index % 20, color[2] - index % 15),
            ).save(dataset / cls / f"{cls.lower()}_{index:03d}.png")

    cfg = rc.SessionConfig(
        dataset_root=dataset,
        serial_port="",
        serial_baud=115200,
        serial_sync="AA 55 AA",
        serial_frame_side=96,
        serial_channels=3,
        webcam_index=0,
        fps=8.0,
        crop_box=None,
        img_size=160,
        project_type=rc.PROJECT_TYPE_IMAGE,
    )
    ctl = rc.RecordController()
    ctl.set_config("s", cfg)
    ctl._classes_save(dataset, ["A", "B"])
    started = time.monotonic()
    ctl._start_train(
        session_id="s",
        cfg={
            "img_size": 160,
            "color_mode": "rgb",
            "channels": 3,
            "batch_size": 16,
            "epochs": 1,
            "validation_split": 0.25,
            "auto_adjust_batch_and_epochs": False,
            "crop_mode": "auto_search",
            "preprocess_mode": "auto_by_label",
            "class_names_order": ["A", "B"],
        },
    )
    progress_seen: list[float] = []
    status = {}
    try:
        while time.monotonic() - started < 60.0:
            status = ctl._train_status_payload("s")
            progress_seen.append(float(status.get("progress") or 0.0))
            if str(status.get("done")) == "1":
                break
            time.sleep(0.05)
    finally:
        ctl.release_all_resources()

    elapsed = time.monotonic() - started
    assert status and str(status.get("done")) == "1", status
    assert not status.get("error"), status
    assert float(status.get("progress") or 0.0) >= 0.999, status
    assert elapsed < 60.0, elapsed

    history = list(status.get("message_history") or [])
    assert any(msg.startswith("Preparing ROI dataset (") for msg in history), history
    assert any(
        msg.startswith("Splitting train/val") or msg.startswith("Building INT8 model")
        for msg in history
    ), history
    # It must never be pinned at the 1% plateau.
    assert max(progress_seen) > 0.15, progress_seen
    print(
        f"TRAIN80 elapsed={elapsed:.2f}s progress_max={max(progress_seen):.3f} "
        f"messages={len(history)}"
    )


# ---------------------------------------------------------------------------
# FIX 2 — capture from latest frame, inline thumb, decoupled FPS
# ---------------------------------------------------------------------------


def test_capture_is_in_memory_and_returns_inline_thumbnail(tmp_path):
    from PIL import Image

    import record_controller as rc

    ctl = rc.RecordController()
    ctl.start()
    try:
        base = f"http://127.0.0.1:{ctl.port}"
        project = _post(base, "/project/new", {
            "type": "image",
            "folderName": "capture_arch",
            "parent": str(tmp_path),
            "classes": ["A"],
        })
        assert project.get("ok") == "1", project
        session = project["session"]

        # Fake producer frame, no hardware.
        ctl._ensure_live = lambda *args, **kwargs: None
        key = ctl._live_key(session, "webcam")
        image = Image.new("RGB", (640, 480), (30, 90, 170))
        preview = np.asarray(image.resize((360, 270)))
        with ctl._latest_frame_lock:
            ctl._latest_capture_frames[key] = {
                "kind": "pil",
                "image": image,
                "preview_image": preview,
                "ts": time.time(),
            }
        with ctl._lock:
            ctl._active_source[session] = "webcam"
            ctl._live[key] = {"running": True, "preview_png": b"", "error": ""}

        url = (
            f"/live/capture?session={urllib.parse.quote(session)}"
            f"&source=webcam&class=A&image=0"
        )
        # Warm-up (HTTP + first import), then measure real captures.
        first, _ = _get(base, url)
        assert first.get("ok") == "1", first
        body, elapsed = _get(base, url)
        assert body.get("ok") == "1", body
        assert body.get("thumb_b64"), body
        thumb_bytes = base64.b64decode(body["thumb_b64"])
        thumb = Image.open(io.BytesIO(thumb_bytes))
        assert thumb.format == "JPEG"
        assert max(thumb.size) <= 96
        assert "image_b64" not in body
        assert elapsed < 0.15, elapsed

        def capture(_index: int):
            return _get(base, url)

        with ThreadPoolExecutor(max_workers=5) as pool:
            results = list(pool.map(capture, range(10)))
        assert all(body.get("ok") == "1" for body, _ in results), results
        latencies = sorted(elapsed for _, elapsed in results)
        print(
            f"CAPTURE latencies ms min={latencies[0] * 1000:.2f} "
            f"median={latencies[len(latencies) // 2] * 1000:.2f} "
            f"max={latencies[-1] * 1000:.2f} "
            f"thumb_bytes={len(thumb_bytes)}"
        )
        assert ctl._flush_capture_writes(timeout=10.0) is True
        files = list((Path(project["folder"]) / "dataset" / "A").glob("*.png"))
        assert len(files) >= 11, len(files)
    finally:
        ctl.release_all_resources()


def test_view_and_capture_fps_are_decoupled(tmp_path):
    import record_controller as rc

    cfg = rc.SessionConfig(
        dataset_root=tmp_path / "dataset",
        serial_port="",
        serial_baud=115200,
        serial_sync="AA 55 AA",
        serial_frame_side=96,
        serial_channels=1,
        webcam_index=0,
        fps=8.0,
        crop_box=None,
        img_size=96,
        project_type=rc.PROJECT_TYPE_IMAGE,
    )
    assert cfg.view_fps == 20.0
    assert cfg.capture_fps == 6.0
    ctl = rc.RecordController()
    ctl.set_config("s", cfg)
    updated = ctl.update_config("s", view_fps=24.0, capture_fps=10.0)
    assert updated.view_fps == 24.0
    assert updated.capture_fps == 10.0
    ctl.stop()


# ---------------------------------------------------------------------------
# FIX 3 — deduplicated native menu + in-app ≡ fallback
# ---------------------------------------------------------------------------


def test_native_menu_is_deduplicated_with_app_settings():
    import desktop_launcher

    class FakeWindow:
        def evaluate_js(self, *_args):
            return None

    menus = desktop_launcher._build_macos_menu(FakeWindow())
    titles = [str(menu.title) for menu in menus]
    assert titles[0] == "__app__", titles
    assert titles.count("Edit") == 1, titles
    assert titles.count("View") == 1, titles
    assert {"File", "Edit", "View", "Settings", "Help"}.issubset(set(titles)), titles
    app_items = [item for menu in menus if menu.title == "__app__" for item in menu.items]
    assert any("Settings" in str(getattr(item, "title", "")) for item in app_items)
    launcher_src = LAUNCHER.read_text(encoding="utf-8")
    assert 'SHOW_DEFAULT_MENUS"] = False' in launcher_src
    assert "setMenuBarVisible_(True)" in launcher_src


def test_in_app_menu_fallback_stays_visible():
    shell = SHELL.read_text(encoding="utf-8")
    assert "wrap.hidden = nativeMenuMounted" not in shell
    assert "if (wrap) wrap.hidden = false;" in shell
