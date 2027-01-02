"""Model health, the ESP32-P4 MCU Flash limit, and 04 PREVIEW model switching.

The target board has 8 MB Flash shared by firmware code and the int8 model
array (PSRAM only holds the tensor arena).  Reserving 1 MB for firmware code
leaves 7 MB (`MAX_MCU_MODEL_BYTES`) for the `.tflite`; anything larger cannot
be flashed into the MCU.

Checked here:
  constant   MAX_MCU_MODEL_BYTES == 7 * 1024 * 1024 (7,340,032)
  health     no model -> untrained; <= 7 MB clean -> green; dataset changed
             since train -> yellow; > 7 MB -> red with the size reason;
             training error -> red
  payloads   /train/status and /project/state expose max_model_bytes,
             tflite_size_bytes, model_too_large, model_health, health_reason
  export     /export/run refuses a > 7 MB .tflite with HTTP 400
             {code: MODEL_TOO_LARGE, error: "Model is too large for MCU Flash
             (8.00 MB > 7.00 MB limit). ..."} and writes no export files
  list       GET /models/list returns latest / deployed / archived runs with
             { id, label, tflite_size_bytes, max_model_bytes, model_too_large,
               val_accuracy, created_at, is_stale, health, active }
  select     POST /models/select switches the active model: preview loads
             the selected .tflite and /export/run exports its bytes

Run with:
    .venv/bin/python -m pytest tests/test_model_health_and_limit.py -q
or, with no test runner installed:
    .venv/bin/python tests/test_model_health_and_limit.py
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import record_controller as rc

MAX = 7 * 1024 * 1024
REAL_TFLITE = ROOT.parent / "TFLite_Sign" / "tm.tflite"
BIG_BYTES = 8 * 1024 * 1024
BIG_EXPORT_ERROR = (
    "Model is too large for MCU Flash (8.00 MB > 7.00 MB limit). "
    "Reduce model size or input resolution and retrain."
)
BIG_HEALTH_REASON = "Model size (8.00 MB) exceeds the 7.00 MB ESP32-P4 Flash limit."


@contextlib.contextmanager
def _isolated_app_data():
    """Point app_data_dir() at a throwaway dir (self-contained, no conftest)."""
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


def _set_session(ctrl: rc.RecordController, dataset: Path, project_type: str = "ocr",
                 img_size: int = 28, session_id: str = "s") -> str:
    ctrl.set_config(session_id, rc.SessionConfig(
        dataset_root=dataset,
        serial_port="",
        serial_baud=115200,
        serial_sync="AA 55 AA",
        serial_frame_side=96,
        serial_channels=1,
        webcam_index=0,
        fps=8.0,
        crop_box=None,
        img_size=img_size,
        project_type=project_type,
    ))
    return session_id


def _workspace(root: Path) -> Tuple[Path, Path]:
    """(workspace_root, dataset_root) — dataset/ inside a project folder."""
    ws = root / "proj"
    dataset = ws / "dataset"
    dataset.mkdir(parents=True, exist_ok=True)
    return ws, dataset


def _make_run(ws: Path, name: str, *, data: bytes = b"TFL3-dummy",
              labels=("A", "1"), project_type: str = "ocr") -> Path:
    run = ws / "runs" / name
    run.mkdir(parents=True, exist_ok=True)
    (run / "model.tflite").write_bytes(data)
    (run / "labels.json").write_text(json.dumps({"labels": list(labels)}), encoding="utf-8")
    (run / "train_config.json").write_text(json.dumps({
        "project_type": project_type,
        "img_size": 28,
        "color_mode": "grayscale",
        "preprocess_mode": "auto_by_label",
        "crop_mode": "auto_search",
    }), encoding="utf-8")
    return run


def _write_latest(ws: Path, run: Path, *, labels=("A", "1"), val_accuracy: float = 0.95,
                  created_at: int = 1767300000) -> Dict[str, Any]:
    tflite = run / "model.tflite"
    meta: Dict[str, Any] = {
        "run_dir": str(run),
        "tflite_path": str(tflite),
        "labels": list(labels),
        "img_size": 28,
        "color_mode": "grayscale",
        "project_type": "ocr",
        "metrics": {"val_accuracy": val_accuracy},
        "tflite_size_bytes": int(tflite.stat().st_size),
        "created_at": int(created_at),
    }
    (ws / "tm_train_latest.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def _write_deployed(ws: Path, meta: Dict[str, Any]) -> None:
    (ws / "deployed.json").write_text(json.dumps(meta), encoding="utf-8")


def _write_big_tflite(path: Path, size: int = BIG_BYTES) -> None:
    """A sparse file of exactly `size` bytes — stat().st_size is all we read."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.truncate(int(size))


def _post_json(port: int, path: str, payload: Dict[str, Any]) -> Tuple[int, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as res:
            return res.status, json.loads(res.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, raw


def _get_json(port: int, path: str) -> Tuple[int, Any]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=60) as res:
            return res.status, json.loads(res.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, raw


# ── the constant and the health rule ──────────────────────────────────────
def test_max_mcu_model_bytes_constant():
    assert rc.MAX_MCU_MODEL_BYTES == 7 * 1024 * 1024 == 7340032


def test_model_health_status_rule():
    status, _ = rc._model_health_status(
        trained=False, tflite_size_bytes=0, dataset_dirty=False)
    assert status == "untrained"

    status, reason = rc._model_health_status(
        trained=True, tflite_size_bytes=1024, dataset_dirty=False)
    assert (status, reason) == ("green", "")

    status, _ = rc._model_health_status(
        trained=True, tflite_size_bytes=1024, dataset_dirty=True)
    assert status == "yellow"

    # exactly 7 MB is still flashable; one byte over is not
    assert rc._model_health_status(
        trained=True, tflite_size_bytes=rc.MAX_MCU_MODEL_BYTES, dataset_dirty=False
    )[0] == "green"
    status, reason = rc._model_health_status(
        trained=True, tflite_size_bytes=BIG_BYTES, dataset_dirty=False)
    assert status == "red"
    assert reason == BIG_HEALTH_REASON

    status, reason = rc._model_health_status(
        trained=True, tflite_size_bytes=1024, dataset_dirty=False, error="boom")
    assert status == "red" and "boom" in reason


# ── /train/status + /project/state payloads ───────────────────────────────
def test_train_status_and_project_state_expose_health_fields():
    with _isolated_app_data() as td:
        ctrl = rc.RecordController()
        try:
            ws, dataset = _workspace(td)
            _set_session(ctrl, dataset)

            # untrained: no trained .tflite yet
            for payload in (ctrl._train_status_payload("s"), ctrl._runtime_state_payload("s")):
                assert payload["model_health"] == "untrained", payload.get("model_health")
                assert payload["max_model_bytes"] == MAX
                assert payload["model_too_large"] is False
                assert payload["tflite_size_bytes"] == 0

            # small trained model, dataset clean -> green
            run = _make_run(ws, "run_20260102_100000_aaaaaa", data=b"A" * 4000)
            _write_latest(ws, run)
            for payload in (ctrl._train_status_payload("s"), ctrl._runtime_state_payload("s")):
                assert payload["model_health"] == "green", payload.get("model_health")
                assert payload["max_model_bytes"] == MAX
                assert payload["model_too_large"] is False
                assert payload["tflite_size_bytes"] == 4000
                assert payload["health_reason"] == ""

            # dataset changed since the training -> yellow
            ctrl._mark_dataset_dirty(dataset)
            for payload in (ctrl._train_status_payload("s"), ctrl._runtime_state_payload("s")):
                assert payload["model_health"] == "yellow", payload.get("model_health")
                assert payload["health_reason"]
            ctrl._dataset_dirty_path(dataset).unlink(missing_ok=True)

            # > 7 MB trained model -> red with the size reason
            big = _make_run(ws, "run_20260103_100000_bbbbbb")
            _write_big_tflite(big / "model.tflite", BIG_BYTES)
            _write_latest(ws, big)
            for payload in (ctrl._train_status_payload("s"), ctrl._runtime_state_payload("s")):
                assert payload["model_health"] == "red", payload.get("model_health")
                assert payload["model_too_large"] is True
                assert payload["tflite_size_bytes"] == BIG_BYTES
                assert payload["health_reason"] == BIG_HEALTH_REASON
        finally:
            ctrl.stop()


def test_training_error_turns_model_health_red():
    with _isolated_app_data() as td:
        ctrl = rc.RecordController()
        try:
            ws, dataset = _workspace(td)
            _set_session(ctrl, dataset)
            run = _make_run(ws, "run_20260102_100000_aaaaaa")
            _write_latest(ws, run)
            assert ctrl._runtime_state_payload("s")["model_health"] == "green"

            ctrl._train["s"] = {
                "running": "0", "done": "1", "progress": 1.0, "message": "",
                "error": "CUDA out of memory", "result_path": "",
                "cancelling": "0", "cancelled": "0", "history": [],
            }
            for payload in (ctrl._train_status_payload("s"), ctrl._runtime_state_payload("s")):
                assert payload["model_health"] == "red", payload.get("model_health")
                assert "CUDA out of memory" in payload["health_reason"]
        finally:
            ctrl.stop()


# ── /export/run hard guard ────────────────────────────────────────────────
def test_export_run_rejects_oversized_model_and_writes_nothing():
    with _isolated_app_data() as td:
        ctrl = rc.RecordController()
        try:
            ws, dataset = _workspace(td)
            _set_session(ctrl, dataset)
            run = _make_run(ws, "run_20260102_100000_aaaaaa")
            _write_big_tflite(run / "model.tflite", BIG_BYTES)
            _write_latest(ws, run)

            out = td / "out"
            try:
                ctrl._export_run("s", out, "model", "g_model", overwrite=True)
            except rc.ModelTooLargeError as exc:
                assert str(exc) == BIG_EXPORT_ERROR, str(exc)
            else:
                raise AssertionError("oversized model export was not rejected")
            assert not out.exists(), "nothing must be written before the size check"
        finally:
            ctrl.stop()


def test_http_export_run_returns_model_too_large_json():
    with _isolated_app_data() as td:
        ctrl = rc.RecordController()
        ctrl.start()
        try:
            ws, dataset = _workspace(td)
            _set_session(ctrl, dataset)
            run = _make_run(ws, "run_20260102_100000_aaaaaa")
            _write_big_tflite(run / "model.tflite", BIG_BYTES)
            _write_latest(ws, run)

            out = td / "out"
            status, body = _post_json(ctrl.port, "/export/run", {
                "session": "s",
                "export_dir": str(out),
                "model_name": "model",
                "array_name": "g_model",
                "overwrite": True,
            })
            assert status == 400, (status, body)
            assert body == {
                "ok": "0",
                "code": "MODEL_TOO_LARGE",
                "error": BIG_EXPORT_ERROR,
            }, body
            assert not out.exists()
        finally:
            ctrl.stop()


# ── /models/list ──────────────────────────────────────────────────────────
def test_models_list_lists_latest_and_archived_runs_with_fields():
    with _isolated_app_data() as td:
        ctrl = rc.RecordController()
        try:
            ws, dataset = _workspace(td)
            _set_session(ctrl, dataset)
            run_latest = _make_run(ws, "run_20260102_100000_aaaaaa", data=b"L" * 4000)
            run_old = _make_run(ws, "run_20260101_090000_bbbbbb", data=b"O" * 2000)
            _write_latest(ws, run_latest, val_accuracy=0.97, created_at=1767300000)

            payload = ctrl._models_list_payload("s")
            models = payload["models"]
            ids = [m["id"] for m in models]
            # latest points at run_latest -> its folder is not listed twice
            assert ids == ["latest", run_old.name], ids
            assert payload["active_model_id"] == "latest"
            assert payload["max_model_bytes"] == MAX

            latest, old = models
            assert latest["active"] is True
            assert latest["label"] == "Latest"
            assert latest["tflite_size_bytes"] == 4000
            assert latest["max_model_bytes"] == MAX
            assert latest["model_too_large"] is False
            assert latest["val_accuracy"] == 0.97
            assert latest["created_at"] == 1767300000
            assert latest["is_stale"] is False
            assert latest["health"] == "green"

            assert old["active"] is False
            assert old["tflite_size_bytes"] == 2000
            assert old["val_accuracy"] is None  # older runs carry no metrics
            assert old["created_at"] > 0
            assert old["is_stale"] is True
            assert old["health"] == "yellow"

            # a dataset edit since the last training flips latest to yellow
            ctrl._mark_dataset_dirty(dataset)
            dirty = ctrl._models_list_payload("s")
            assert dirty["models"][0]["is_stale"] is True
            assert dirty["models"][0]["health"] == "yellow"
            assert dirty["model_health"] == "yellow"
        finally:
            ctrl.stop()


def test_models_list_deployed_entry_only_when_distinct_from_latest():
    with _isolated_app_data() as td:
        ctrl = rc.RecordController()
        try:
            ws, dataset = _workspace(td)
            _set_session(ctrl, dataset)
            run_latest = _make_run(ws, "run_20260102_100000_aaaaaa", data=b"L" * 100)
            run_old = _make_run(ws, "run_20260101_090000_bbbbbb", data=b"O" * 200)
            latest_meta = _write_latest(ws, run_latest)

            # deployed.json that is a copy of latest -> same model, not listed
            _write_deployed(ws, latest_meta)
            same = ctrl._models_list_payload("s")
            assert [m["id"] for m in same["models"]] == ["latest", run_old.name]
            assert same["active_model_id"] == "latest"
            assert same["models"][0]["active"] is True

            # deployed.json pointing at an older, distinct model -> its own
            # entry, active by default, and its run folder is deduped.
            _write_deployed(ws, {
                "tflite_path": str(run_old / "model.tflite"),
                "labels": ["A", "1"],
                "metrics": {"val_accuracy": 0.81},
                "created_at": 1767200000,
            })
            distinct = ctrl._models_list_payload("s")
            ids = [m["id"] for m in distinct["models"]]
            assert ids == ["latest", "deployed"], ids
            assert distinct["active_model_id"] == "deployed"
            deployed = distinct["models"][1]
            assert deployed["active"] is True
            assert deployed["tflite_size_bytes"] == 200
            assert deployed["val_accuracy"] == 0.81
            assert deployed["is_stale"] is True
            assert deployed["health"] == "yellow"
            assert distinct["models"][0]["active"] is False
        finally:
            ctrl.stop()


def test_models_list_marks_oversized_entries_red():
    with _isolated_app_data() as td:
        ctrl = rc.RecordController()
        try:
            ws, dataset = _workspace(td)
            _set_session(ctrl, dataset)
            run_latest = _make_run(ws, "run_20260102_100000_aaaaaa", data=b"L" * 1000)
            _write_latest(ws, run_latest)
            big = _make_run(ws, "run_20260103_100000_cccccc")
            _write_big_tflite(big / "model.tflite", BIG_BYTES)

            payload = ctrl._models_list_payload("s")
            by_id = {m["id"]: m for m in payload["models"]}
            assert by_id["latest"]["model_too_large"] is False
            assert by_id["latest"]["health"] == "green"
            big_entry = by_id[big.name]
            assert big_entry["model_too_large"] is True
            assert big_entry["tflite_size_bytes"] == BIG_BYTES
            assert big_entry["health"] == "red"
            assert big_entry["health_reason"] == BIG_HEALTH_REASON
        finally:
            ctrl.stop()


# ── /models/select switches preview + export ──────────────────────────────
def test_models_select_switches_preview_and_export():
    real = REAL_TFLITE.read_bytes()
    with _isolated_app_data() as td:
        ctrl = rc.RecordController()
        ctrl.start()
        try:
            ws, dataset = _workspace(td)
            _set_session(ctrl, dataset)
            run_latest = _make_run(ws, "run_20260102_100000_aaaaaa", data=b"LATEST-BYTES")
            run_alt = _make_run(ws, "run_20260101_090000_bbbbbb", data=real)
            _write_latest(ws, run_latest, labels=("_background", "A", "B", "1"))

            status, body = _get_json(ctrl.port, "/models/list?session=s")
            assert status == 200 and body.get("ok") == "1", (status, body)
            assert [m["id"] for m in body["models"]] == ["latest", run_alt.name]
            assert body["active_model_id"] == "latest"

            # switch to the archived run
            status, body = _post_json(ctrl.port, "/models/select", {
                "session": "s", "model_id": run_alt.name,
            })
            assert status == 200 and body.get("ok") == "1", (status, body)
            assert body["active_model_id"] == run_alt.name
            flags = {m["id"]: m["active"] for m in body["models"]}
            assert flags == {"latest": False, run_alt.name: True}, flags

            # preview now loads the selected .tflite
            model = ctrl._preview_load_model("s")
            assert model["model_source"] == run_alt.name
            assert Path(model["tflite_path"]).resolve() == (run_alt / "model.tflite").resolve()

            # ... and /export/run exports the selected model's bytes
            out = td / "out_selected"
            import trainer
            real_sources = trainer.export_tflite_c_sources
            real_resolver = rc._generate_model_resolver_h
            trainer.export_tflite_c_sources = lambda data, array_name=None: ("// src", "// hdr")
            rc._generate_model_resolver_h = lambda data: "// resolver"
            try:
                out_dir, _legacy = ctrl._export_run("s", out, "model", "g_model", overwrite=True)
                assert (out_dir / "model.tflite").read_bytes() == real
                deployed = json.loads((ws / "deployed.json").read_text(encoding="utf-8"))
                assert Path(deployed["tflite_path"]).resolve() == (run_alt / "model.tflite").resolve()

                # an explicit model_id override exports that model instead
                out2 = td / "out_override"
                out_dir2, _legacy2 = ctrl._export_run(
                    "s", out2, "model", "g_model", overwrite=True, model_id="latest")
                assert (out_dir2 / "model.tflite").read_bytes() == b"LATEST-BYTES"
            finally:
                trainer.export_tflite_c_sources = real_sources
                rc._generate_model_resolver_h = real_resolver

            # an unknown model id is rejected cleanly
            status, body = _post_json(ctrl.port, "/models/select", {
                "session": "s", "model_id": "run_does_not_exist",
            })
            assert status == 400 and body.get("code") == "MODEL_NOT_FOUND", (status, body)

            # selecting "latest" switches back
            status, body = _post_json(ctrl.port, "/models/select", {
                "session": "s", "model_id": "latest",
            })
            assert status == 200 and body.get("ok") == "1", (status, body)
            assert body["active_model_id"] == "latest"
        finally:
            ctrl.stop()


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
