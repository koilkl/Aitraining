"""Baud alignment + automatic USB stream mode switching ("send bit") + presets.

The ESP32-P4 sketches boot in standalone `mode infer` (on-board inference +
9-byte UART packets to the S3).  When the desktop app uses the `device`
source it must flip the board into `mode gray` / `mode rgb` frame streaming
over USB Serial, and flip it BACK to `mode infer` before the port closes —
otherwise the board keeps streaming to a dead port instead of running
standalone inference.

Checked here:
  baud       serial_device.DEFAULT_BAUD == 921600 == every sketch kDebugBaud,
             and new/bound sessions default to serial_baud 921600
  activate   starting the device worker writes "\\nmode gray\\n" (or
             "\\nmode rgb\\n" for an RGB image project) over the port
  deactivate closing the device stream (close / switch away) writes
             "\\nmode infer\\n" BEFORE the port closes
  safe       a failing / timing-out serial write never blocks or raises
  presets    POST /preview/presets + .tmproj save/reopen round-trips
             filter_presets without marking dataset_dirty_since_train

Run with:
    .venv/bin/python -m pytest tests/test_presets_and_serial_mode.py -q
or, with no test runner installed:
    .venv/bin/python tests/test_presets_and_serial_mode.py
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import record_controller as rc
import serial_device as sd


# ── helpers ────────────────────────────────────────────────────────────────
@contextlib.contextmanager
def _isolated_app_data():
    old_data = os.environ.get("TFLITE_TRAINING_DATA_DIR")
    old_temp = os.environ.get("TFLITE_ALLOW_TEMP_PROJECTS")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        os.environ["TFLITE_TRAINING_DATA_DIR"] = str(Path(td) / "appdata")
        os.environ["TFLITE_ALLOW_TEMP_PROJECTS"] = "1"
        try:
            yield Path(td)
        finally:
            if old_data is None:
                os.environ.pop("TFLITE_TRAINING_DATA_DIR", None)
            else:
                os.environ["TFLITE_TRAINING_DATA_DIR"] = old_data
            if old_temp is None:
                os.environ.pop("TFLITE_ALLOW_TEMP_PROJECTS", None)
            else:
                os.environ["TFLITE_ALLOW_TEMP_PROJECTS"] = old_temp


def _png(value: int = 120) -> bytes:
    return rc._to_png_bytes(Image.fromarray(np.full((96, 96), value, np.uint8), mode="L"))


def _session(ctrl: rc.RecordController, dataset: Path, *, project_type: str = "ocr",
             channels: int = 1, frame_side: int = 8, serial_port: str = "/dev/fake-tty",
             session_id: str = "s") -> str:
    ctrl.set_config(session_id, rc.SessionConfig(
        dataset_root=dataset,
        serial_port=serial_port,
        serial_baud=sd.DEFAULT_BAUD,
        serial_sync="AA 55 AA",
        serial_frame_side=frame_side,
        serial_channels=channels,
        webcam_index=0,
        fps=8.0,
        crop_box=None,
        img_size=96,
        project_type=project_type,
    ))
    return session_id


def _workspace(root: Path, *, classes=("A", "1")) -> tuple:
    ws = root / "proj"
    dataset = ws / "dataset"
    dataset.mkdir(parents=True)
    for name in classes:
        (dataset / name).mkdir()
        (dataset / name / "capture_1.png").write_bytes(_png(120))
    return ws, dataset


class _FakeSerial:
    """Stand-in for serial.Serial that records every call, in order."""

    instances: list = []

    # per-instance behaviour knobs (class-level, reset in _install_fake_serial)
    fail_write: BaseException | None = None

    def __init__(self) -> None:
        self.port = None
        self.baudrate = None
        self.timeout = None
        self.write_timeout = None
        self.dtr = True
        self.rts = True
        self.dtr_at_open = None
        self.rts_at_open = None
        self.opened = False
        self.closed = False
        self.writes: list = []
        self.events: list = []       # ("open",) / ("write", text) / ("close",)
        _FakeSerial.instances.append(self)

    def open(self) -> None:
        self.opened = True
        self.dtr_at_open = self.dtr
        self.rts_at_open = self.rts
        self.events.append(("open",))

    def reset_input_buffer(self) -> None:
        pass

    def write(self, data: bytes) -> int:
        if type(self).fail_write is not None:
            raise type(self).fail_write
        self.writes.append(bytes(data))
        self.events.append(("write", bytes(data)))
        return len(data)

    def flush(self) -> None:
        pass

    def read(self, n: int = 1) -> bytes:
        if self.closed:
            import serial as _s
            raise _s.SerialException("port closed")
        time.sleep(0.002)
        return b""

    def close(self) -> None:
        self.closed = True
        self.events.append(("close",))


@contextlib.contextmanager
def _fake_serial(fail_write: BaseException | None = None):
    import serial as _serial_mod

    real = _serial_mod.Serial
    _FakeSerial.instances = []
    _FakeSerial.fail_write = fail_write
    _serial_mod.Serial = _FakeSerial
    try:
        yield _FakeSerial
    finally:
        _serial_mod.Serial = real
        _FakeSerial.fail_write = None


def _wait_for(cond, timeout_s: float = 5.0):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        value = cond()
        if value:
            return value
        time.sleep(0.01)
    raise AssertionError("condition not reached in time")


# ── baud alignment ────────────────────────────────────────────────────────
def test_default_serial_baud_is_921600_everywhere():
    assert sd.DEFAULT_BAUD == 921600
    assert rc.DEFAULT_SERIAL_BAUD == 921600
    # every sketch boots its USB debug/stream port at 921600
    for rel in ("TFLite/TFLite.ino", "TFLite_OCR/TFLite_OCR.ino", "TFLite_Sign/TFLite_Sign.ino"):
        src = (ROOT.parent / rel).read_text(encoding="utf-8")
        assert "kDebugBaud = 921600" in src, rel

    reader = sd.SerialFrameReader(port="/dev/fake-tty")
    assert reader._baud == 921600

    with _isolated_app_data() as td:
        ctrl = rc.RecordController()
        try:
            parent = td / "projects"
            parent.mkdir()
            res = ctrl._create_project({
                "type": "image", "folderName": "baud_proj",
                "parent": str(parent), "classes": [],
            })
            assert res.get("ok") == "1", res
            cfg = ctrl.get_config(res["session"])
            assert cfg is not None and int(cfg.serial_baud) == 921600
            # the recent-entry settings advertise the same default
            assert int((res.get("project") or {}).get("settings", {}).get("baud") or 0) == 921600
        finally:
            ctrl.stop()


# ── "send bit": mode command on activate / deactivate ─────────────────────
def test_device_activate_sends_mode_gray_and_close_sends_mode_infer():
    with _isolated_app_data() as td:
        ctrl = rc.RecordController()
        ws, dataset = _workspace(td)
        _session(ctrl, dataset, project_type="ocr", channels=1)
        with _fake_serial() as fake_cls:
            try:
                ctrl._ensure_live("s", "device")
                _wait_for(lambda: fake_cls.instances and fake_cls.instances[-1].writes)
                fake = fake_cls.instances[-1]
                joined = b"".join(fake.writes)
                assert b"\nmode gray\n" in joined, joined
                # DTR/RTS are deasserted before the port is opened (no reset)
                assert fake.dtr_at_open is False and fake.rts_at_open is False
                assert float(fake.write_timeout) == 0.3

                # closing the device stream writes mode infer BEFORE close
                ctrl._stop_live("s", "device", wait=True, timeout_s=1.0)
                events = fake.events
                close_idx = next(i for i, e in enumerate(events) if e[0] == "close")
                writes_before_close = [e[1] for e in events[:close_idx] if e[0] == "write"]
                assert writes_before_close, events
                assert writes_before_close[-1] == b"\nmode infer\n", writes_before_close
                assert fake.closed is True
            finally:
                try:
                    ctrl._stop_live("s", "device", wait=True, timeout_s=1.0)
                except Exception:
                    pass
                ctrl.stop()


def test_device_activate_sends_mode_rgb_for_rgb_image_projects():
    with _isolated_app_data() as td:
        ctrl = rc.RecordController()
        ws, dataset = _workspace(td)
        _session(ctrl, dataset, project_type="image", channels=3)
        with _fake_serial() as fake_cls:
            try:
                ctrl._ensure_live("s", "device")
                _wait_for(lambda: fake_cls.instances and fake_cls.instances[-1].writes)
                fake = fake_cls.instances[-1]
                joined = b"".join(fake.writes)
                assert b"\nmode rgb\n" in joined, joined
                assert b"mode gray" not in joined
            finally:
                try:
                    ctrl._stop_live("s", "device", wait=True, timeout_s=1.0)
                except Exception:
                    pass
                ctrl.stop()
    # non-image / grayscale projects always get "gray"
    cfg_img1 = rc.SessionConfig(
        dataset_root=Path("/tmp/x"), serial_port="", serial_baud=921600, serial_sync="AA 55 AA",
        serial_frame_side=96, serial_channels=1, webcam_index=0, fps=8.0, crop_box=None,
        project_type="image",
    )
    assert rc.RecordController._device_stream_mode(cfg_img1) == "gray"
    cfg_ocr = rc.SessionConfig(
        dataset_root=Path("/tmp/x"), serial_port="", serial_baud=921600, serial_sync="AA 55 AA",
        serial_frame_side=96, serial_channels=3, webcam_index=0, fps=8.0, crop_box=None,
        project_type="ocr",
    )
    assert rc.RecordController._device_stream_mode(cfg_ocr) == "gray"


def test_switching_device_to_webcam_sends_mode_infer():
    with _isolated_app_data() as td:
        ctrl = rc.RecordController()
        ws, dataset = _workspace(td)
        _session(ctrl, dataset, project_type="ocr", channels=1)
        with _fake_serial() as fake_cls:
            try:
                # keep the webcam worker out of the test (no real camera)
                ctrl._live_webcam = lambda *a, **k: None  # type: ignore[assignment]
                ctrl._ensure_live("s", "device")
                _wait_for(lambda: fake_cls.instances and fake_cls.instances[-1].writes)
                fake = fake_cls.instances[-1]
                assert not fake.closed
                # switching the source stops the device worker (closes port)
                ctrl._ensure_live("s", "webcam")
                assert fake.closed is True
                writes = b"".join(fake.writes)
                assert writes.endswith(b"\nmode infer\n"), writes
            finally:
                try:
                    ctrl._stop_live("s", None, wait=True, timeout_s=1.0)
                except Exception:
                    pass
                ctrl.stop()


def test_serial_write_failure_never_blocks_or_raises():
    import serial as _serial_mod

    # a port whose write raises SerialTimeoutException
    with _fake_serial(fail_write=_serial_mod.SerialTimeoutException("timed out")):
        reader = sd.SerialFrameReader(port="/dev/fake-tty")
        reader.open()
        t0 = time.time()
        assert reader.write_line("\nmode gray\n") is False
        assert reader.send_mode("infer") is False
        reader.close()
        assert time.time() - t0 < 2.0
        assert _FakeSerial.instances[-1].closed is True

    # a port whose write raises a generic SerialException (unplugged board)
    with _fake_serial(fail_write=_serial_mod.SerialException("device not configured")):
        reader = sd.SerialFrameReader(port="/dev/fake-tty")
        reader.open()
        assert reader.write_line("\nmode infer\n") is False
        reader.close()

    # closed / never-opened readers are safe no-ops
    reader = sd.SerialFrameReader(port="/dev/fake-tty")
    assert reader.write_line("\nmode gray\n") is False
    reader.close()


# ── POST /preview/presets + .tmproj round-trip, dataset stays clean ────────
def test_preview_presets_round_trip_without_dirtying_dataset():
    presets = [{
        "id": "p1", "name": "Bright", "timestamp": 1700000000000,
        "dark": 12, "lum": 180, "maxProb": 0.55, "entropy": 0.7,
        "signMin": 1.5, "signMax": 60.0,
    }]
    with _isolated_app_data() as td:
        root = Path(td)
        ctrl = rc.RecordController()
        ws, dataset = _workspace(root / "src")
        _session(ctrl, dataset, project_type="image", channels=3, serial_port="")
        ctrl._classes_save(dataset, ["A", "1"])
        ctrl.start()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{ctrl.port}/preview/presets",
                data=json.dumps({"session": "s", "presets": presets}).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as res:
                body = json.loads(res.read().decode("utf-8"))
            assert body.get("ok") == "1", body
            assert body["filter_presets"] == presets
            assert not ctrl._dataset_dirty_since_train(dataset)
            archive = root / "saved.tmproj"
            ctrl._project_save("s", archive)
            with zipfile.ZipFile(archive) as zf:
                state_in = json.loads(zf.read("tm_project_state.json").decode("utf-8"))
            assert state_in.get("filter_presets") == presets
        finally:
            ctrl.stop()

        ctrl2 = rc.RecordController()
        ws2, dataset2 = _workspace(root / "dst")
        _session(ctrl2, dataset2, project_type="image", channels=3, serial_port="")
        try:
            state = ctrl2._project_open("s", archive)
            assert state.get("filter_presets") == presets
            assert ctrl2._runtime_state_payload("s").get("filter_presets") == presets
            assert not ctrl2._dataset_dirty_since_train(dataset2)
        finally:
            ctrl2.stop()


def main() -> int:
    tests = [(name, obj) for name, obj in sorted(globals().items())
             if name.startswith("test_") and callable(obj)]
    failures = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - a test runner reports everything
            failures += 1
            import traceback
            print(f"FAIL {name}: {exc}")
            traceback.print_exc()
        else:
            print(f"ok   {name}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
