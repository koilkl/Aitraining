"""Hardware-release contract for the live webcam / ESP32 serial workers.

A closed project must release ``cv2.VideoCapture`` and ``serial.Serial`` and a
late MJPEG/preview GET must never reopen them.  These tests use fake handles so
they do not touch the real camera.
"""
from __future__ import annotations

import json
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest


def _call(base: str, path: str, payload: dict | None = None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        base + path,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as res:
            return res.status, json.loads(res.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        try:
            body = json.loads(body)
        except Exception:
            pass
        return exc.code, body


class FakeCap:
    def __init__(self):
        self.released = False

    def release(self):
        self.released = True


class FakeReader:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def test_live_close_all_releases_handles_and_blocks_stale_get():
    from record_controller import RecordController

    ctl = RecordController()
    ctl.start()
    try:
        base = f"http://127.0.0.1:{ctl.port}"
        with tempfile.TemporaryDirectory(prefix="aioscout_live_") as td:
            status, project = _call(base, "/project/new", {
                "type": "image",
                "folderName": "live_release",
                "parent": td,
                "classes": ["A"],
            })
            assert status == 200 and project.get("ok") == "1", project
            session = project["session"]

            cap, reader = FakeCap(), FakeReader()
            with ctl._lock:
                ctl._live[f"{session}:webcam"] = {"running": True, "_cap": cap}
                ctl._live[f"{session}:device"] = {"running": True, "_serial_reader": reader}
                ctl._active_source[session] = "webcam"

            status, closed = _call(base, "/live/close", {"session": session, "all": True})
            assert status == 200 and closed.get("ok") == "1", closed
            assert cap.released, "cv2 capture was not released"
            assert reader.closed, "serial reader was not closed"

            status, live = _call(base, f"/live/status?session={session}")
            assert status == 200, live
            assert live.get("webcam_open") is False, live
            assert live.get("serial_open") is False, live
            assert live.get("running") is False, live

            # A delayed collect-page retry must not resurrect the worker.
            status, body = _call(base, f"/live/mjpeg?session={session}&source=webcam")
            assert status == 409, body
            with ctl._lock:
                live_state = ctl._live.get(f"{session}:webcam") or {}
            assert not live_state.get("running")
            assert live_state.get("_cap") is None
    finally:
        ctl.stop()


def test_closed_session_requires_explicit_activate():
    from record_controller import PROJECT_TYPE_IMAGE, RecordController, SessionConfig

    with tempfile.TemporaryDirectory(prefix="aioscout_live_") as td:
        dataset = Path(td) / "dataset"
        dataset.mkdir()
        ctl = RecordController()
        ctl.set_config("s", SessionConfig(
            dataset_root=dataset,
            serial_port="",
            serial_baud=115200,
            serial_sync="AA 55 AA",
            serial_frame_side=96,
            serial_channels=3,
            webcam_index=0,
            fps=8.0,
            crop_box=None,
            img_size=96,
            project_type=PROJECT_TYPE_IMAGE,
        ))
        # Never touch real hardware if the worker does start.
        ctl._live_webcam = lambda *args, **kwargs: None
        try:
            ctl._live_closed_at["s"] = time.time()
            with pytest.raises(RuntimeError, match="closed"):
                ctl._ensure_live("s", "webcam")
            assert "s:webcam" not in ctl._live

            ctl._ensure_live("s", "webcam", explicit=True)
            assert "s" not in ctl._live_closed_at
            ctl._stop_live("s", None, wait=True, timeout_s=1.0)
        finally:
            ctl.stop()
