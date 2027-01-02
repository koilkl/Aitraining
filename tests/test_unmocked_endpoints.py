"""Backend endpoints behind the remaining desktop-shell controls (no mocks).

Covers:
  image preview   /preprocess/preview + /preview/predict return the true
                  256-level model-input crop at default Dark/Lum (0/100)
                  and the binarized threshold mask only once the thresholds
                  are moved (bg_dark_thresh > 0 or bg_lum_thresh != 100)
  save as         POST /project/save_as copies dataset + runs + configs +
                  whitelist + filter_presets into <parent>/<name>/ and writes
                  <name>.tmproj (INVALID_NAME / ALREADY_EXISTS guards)
  reset           POST /project/reset clears samples/runs/deployed/presets
                  while keeping class names + plate whitelist
  open            POST /project/open {path} imports an external .tmproj into
                  a clean workspace session (returns session/project/state)
  flash           POST /export/flash stages the 7 export artifacts into
                  <project>/exports/<model_id>/ and returns FLASH_NOT_CONFIGURED
                  (>7 MB -> MODEL_TOO_LARGE)
  diagnostics     POST /system/diagnostics writes AIoScout_Diagnostics_*.zip
  recent clear    POST /projects/recent/clear empties /projects/recent until
                  a project is newly created/opened
  reveal          POST /system/reveal validates the denylist and opens the
                  path in the OS file manager (headless no-op in tests)

Run with:
    .venv/bin/python -m pytest tests/test_unmocked_endpoints.py -q
or, with no test runner installed:
    .venv/bin/python tests/test_unmocked_endpoints.py
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import record_controller as rc

REAL_TFLITE = ROOT.parent / "TFLite_Sign" / "tm.tflite"
BIG_BYTES = 8 * 1024 * 1024
PRESETS = [{
    "id": "p1", "name": "Bright", "timestamp": 1700000000000,
    "dark": 12, "lum": 180, "maxProb": 0.55, "entropy": 0.7,
    "signMin": 1.5, "signMax": 60.0,
}]


@contextlib.contextmanager
def _isolated_app_data():
    old_data = os.environ.get("TFLITE_TRAINING_DATA_DIR")
    old_temp = os.environ.get("TFLITE_ALLOW_TEMP_PROJECTS")
    old_headless = os.environ.get("AIOSCOUT_HEADLESS")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        os.environ["TFLITE_TRAINING_DATA_DIR"] = str(Path(td) / "appdata")
        os.environ["TFLITE_ALLOW_TEMP_PROJECTS"] = "1"
        os.environ["AIOSCOUT_HEADLESS"] = "1"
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
            if old_headless is None:
                os.environ.pop("AIOSCOUT_HEADLESS", None)
            else:
                os.environ["AIOSCOUT_HEADLESS"] = old_headless


def _photo_png(width: int = 96, height: int = 96) -> bytes:
    """A smooth 256-level gradient (photo-like, NOT binary)."""
    xs = np.linspace(20, 235, width, dtype=np.float32)
    ys = np.linspace(0, 60, height, dtype=np.float32)
    arr = np.clip(xs[None, :] + ys[:, None], 0, 255).astype(np.uint8)
    return rc._to_png_bytes(Image.fromarray(arr, mode="L"))


def _decode_levels(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64)
    return np.asarray(Image.open(io.BytesIO(raw)).convert("L"))


def _session(ctrl: rc.RecordController, dataset: Path, *, project_type: str = "image",
             img_size: int = 96, channels: int = 3, session_id: str = "s") -> str:
    ctrl.set_config(session_id, rc.SessionConfig(
        dataset_root=dataset,
        serial_port="",
        serial_baud=921600,
        serial_sync="AA 55 AA",
        serial_frame_side=96,
        serial_channels=channels,
        webcam_index=0,
        fps=8.0,
        crop_box=None,
        img_size=img_size,
        project_type=project_type,
    ))
    return session_id


def _workspace(root: Path, *, classes=("A", "1")) -> Tuple[Path, Path]:
    ws = root / "proj"
    dataset = ws / "dataset"
    dataset.mkdir(parents=True)
    for name in classes:
        (dataset / name).mkdir()
        (dataset / name / "s1.png").write_bytes(_photo_png())
    return ws, dataset


def _plant_trained(ws: Path, dataset: Path, *, labels=("A", "1"), project_type: str = "image",
                   tflite_bytes: bytes | None = None) -> Path:
    run = ws / "runs" / "run_20260102_100000_aaaaaa"
    run.mkdir(parents=True, exist_ok=True)
    data = REAL_TFLITE.read_bytes() if tflite_bytes is None else tflite_bytes
    (run / "model.tflite").write_bytes(data)
    (run / "labels.json").write_text(json.dumps({"labels": list(labels)}), encoding="utf-8")
    (run / "train_config.json").write_text(json.dumps({
        "project_type": project_type, "img_size": 28, "color_mode": "grayscale",
        "preprocess_mode": "auto_by_label", "crop_mode": "auto_search",
    }), encoding="utf-8")
    meta = {
        "run_dir": str(run),
        "tflite_path": str(run / "model.tflite"),
        "labels": list(labels),
        "img_size": 28,
        "color_mode": "grayscale",
        "project_type": project_type,
        "metrics": {"val_accuracy": 0.95},
        "tflite_size_bytes": len(data),
    }
    (ws / "tm_train_latest.json").write_text(json.dumps(meta), encoding="utf-8")
    return run


def _post_json(port: int, path: str, payload: Dict[str, Any]) -> Tuple[int, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as res:
            return res.status, json.loads(res.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, raw


@contextlib.contextmanager
def _stub_export_sources():
    """Stub the flatbuffer parsers so dummy .tflite bytes can be exported."""
    import trainer

    real_sources = trainer.export_tflite_c_sources
    real_resolver = rc._generate_model_resolver_h
    trainer.export_tflite_c_sources = lambda data, array_name=None: ("// src", "// hdr")
    rc._generate_model_resolver_h = lambda data: "// resolver"
    try:
        yield
    finally:
        trainer.export_tflite_c_sources = real_sources
        rc._generate_model_resolver_h = real_resolver


# ── 1. image preview: 256-level at default thresholds, mask only when tuned ──
def test_preprocess_preview_is_256_level_at_default_thresholds():
    with _isolated_app_data() as td:
        ctrl = rc.RecordController()
        try:
            ws, dataset = _workspace(td)
            _session(ctrl, dataset)

            default_cfg = {"mode": "auto_by_label", "bg_dark_thresh": 0, "bg_lum_thresh": 100}
            res = ctrl._preprocess_preview("s", "A", "s1.png", class_config=default_cfg)
            # default thresholds: processed == the real 256-level model input
            assert res["processed_image_b64"] == res["image_b64"]
            levels = np.unique(_decode_levels(res["processed_image_b64"]))
            assert levels.size > 32, levels.size
            assert res.get("crop_image_b64"), "natural crop preview must be exposed"

            # thresholds moved -> the binarized threshold mask appears
            tuned_cfg = {"mode": "auto_by_label", "bg_dark_thresh": 40, "bg_lum_thresh": 90}
            res2 = ctrl._preprocess_preview("s", "A", "s1.png", class_config=tuned_cfg)
            assert res2["processed_image_b64"] != res2["image_b64"]
            tuned = _decode_levels(res2["processed_image_b64"])
            # Most of the gradient sits outside 40..90 -> painted pure white
            assert float((tuned >= 250).mean()) > 0.5, float((tuned >= 250).mean())
        finally:
            ctrl.stop()


def test_preview_predict_uses_256_level_until_thresholds_move():
    with _isolated_app_data() as td:
        ctrl = rc.RecordController()
        try:
            ws, dataset = _workspace(td)
            _session(ctrl, dataset, img_size=28, channels=1)
            _plant_trained(ws, dataset)
            png = _photo_png()

            pred = ctrl._preview_predict("s", png, bg_dark_thresh=None, bg_lum_thresh=None)
            assert pred["processed_variant"] == "model_input", pred["processed_variant"]
            default_levels = np.unique(_decode_levels(pred["processed_image_b64"]))
            assert default_levels.size > 16, default_levels.size

            pred2 = ctrl._preview_predict("s", png, bg_dark_thresh=40, bg_lum_thresh=90)
            assert pred2["processed_variant"] == "masked", pred2["processed_variant"]
            assert pred2["processed_image_b64"] != pred["processed_image_b64"]
        finally:
            ctrl.stop()


# ── 2. /project/save_as ────────────────────────────────────────────────────
def test_project_save_as_copies_everything_and_guards_names():
    with _isolated_app_data() as td:
        root = Path(td)
        ctrl = rc.RecordController()
        ctrl.start()
        try:
            ws, dataset = _workspace(root / "src")
            _session(ctrl, dataset, img_size=28, channels=1)
            ctrl._classes_save(dataset, ["A", "1"])
            _plant_trained(ws, dataset)
            ctrl._filter_presets_store(dataset, PRESETS)

            out_parent = root / "out"
            out_parent.mkdir()
            status, body = _post_json(ctrl.port, "/project/save_as", {
                "session": "s", "folder_name": "copy_proj", "parent": str(out_parent),
            })
            assert status == 200 and body.get("ok") == "1", (status, body)
            new_session = body["session"]
            assert new_session and new_session != "s"
            folder = out_parent / "copy_proj"
            archive = folder / "copy_proj.tmproj"
            assert archive.is_file(), body
            assert Path(body["path"]).resolve() == archive.resolve()
            assert (body.get("project") or {}).get("name") == "copy_proj.tmproj"
            # self-contained copy: dataset + runs + configs + presets
            assert (folder / "dataset" / "A" / "s1.png").is_file()
            assert list((folder / "runs").glob("run_*/model.tflite"))
            assert (folder / "tm_classes.json").is_file()
            side = json.loads((folder / "tm_project_state.json").read_text(encoding="utf-8"))
            assert side.get("filter_presets") == PRESETS
            with zipfile.ZipFile(archive) as zf:
                state_in = json.loads(zf.read("tm_project_state.json").decode("utf-8"))
            assert state_in.get("filter_presets") == PRESETS
            assert body["state"].get("classes") == ["A", "1"]
            # the new session points at the copy, not the source
            cfg = ctrl.get_config(new_session)
            assert cfg is not None and Path(cfg.dataset_root).resolve() == (folder / "dataset").resolve()

            # same name again -> ALREADY_EXISTS
            status, body = _post_json(ctrl.port, "/project/save_as", {
                "session": "s", "folder_name": "copy_proj", "parent": str(out_parent),
            })
            assert status == 409 and body.get("code") == "ALREADY_EXISTS", (status, body)
            # C++-unsafe name -> INVALID_NAME
            status, body = _post_json(ctrl.port, "/project/save_as", {
                "session": "s", "folder_name": "bad-name", "parent": str(out_parent),
            })
            assert status == 400 and body.get("code") == "INVALID_NAME", (status, body)
            assert not (out_parent / "bad-name").exists()
        finally:
            ctrl.stop()


# ── 3. /project/reset ──────────────────────────────────────────────────────
def test_project_reset_keeps_classes_and_whitelist_clears_samples():
    with _isolated_app_data() as td:
        root = Path(td)
        ctrl = rc.RecordController()
        ctrl.start()
        try:
            ws, dataset = _workspace(root / "proj_sign", classes=("A", "1", "2"))
            _session(ctrl, dataset, project_type="sign_ocr", img_size=28, channels=1)
            ctrl._classes_save(dataset, ["A", "1", "2"])
            _plant_trained(ws, dataset, labels=("A", "1", "2"), project_type="sign_ocr")
            # plate whitelist (train_cfg) + deployed pin + filter presets
            ctrl._save_train_cfg("s", {"sign_sequences": ["A12"], "reading_order": "ltr"})
            (ws / "deployed.json").write_text(json.dumps({"tflite_path": "x"}), encoding="utf-8")
            ctrl._filter_presets_store(dataset, PRESETS)

            status, body = _post_json(ctrl.port, "/project/reset", {"session": "s", "confirm": "1"})
            assert status == 200 and body.get("ok") == "1", (status, body)
            state = body.get("state") or {}
            assert state.get("classes") == ["A", "1", "2"], state.get("classes")
            assert state.get("counts") == {"A": 0, "1": 0, "2": 0}, state.get("counts")
            # sample files are gone (class folders remain, empty)
            for name in ("A", "1", "2"):
                assert (dataset / name).is_dir()
                assert not list((dataset / name).glob("*.png")), name
            assert not (ws / "deployed.json").exists()
            assert not (ws / "tm_train_latest.json").exists()
            assert state.get("filter_presets") == []
            assert not ctrl._dataset_dirty_since_train(dataset)
            # plate whitelist survived the reset
            kept = ctrl._project_train_cfg(dataset)
            assert kept.get("sign_sequences") == ["A12"], kept
        finally:
            ctrl.stop()


# ── 4. /project/open {path} (external .tmproj import) ──────────────────────
def test_project_open_imports_external_archive_without_a_session():
    with _isolated_app_data() as td:
        root = Path(td)
        ctrl = rc.RecordController()
        ctrl.start()
        try:
            ws, dataset = _workspace(root / "src", classes=("A", "1"))
            _session(ctrl, dataset)
            ctrl._classes_save(dataset, ["A", "1"])
            archive = root / "external" / "exported.tmproj"
            archive.parent.mkdir()
            ctrl._project_save("s", archive)

            status, body = _post_json(ctrl.port, "/project/open", {"path": str(archive)})
            assert status == 200 and body.get("ok") == "1", (status, body)
            assert body.get("session"), body
            assert Path(str((body.get("project") or {}).get("path") or "")).resolve() == archive.resolve(), body.get("project")
            assert (body.get("state") or {}).get("classes") == ["A", "1"], body.get("state")
        finally:
            ctrl.stop()


# ── 5. /export/flash: subfolder staging + FLASH_NOT_CONFIGURED ─────────────
def test_export_flash_stages_subfolder_and_reports_not_configured():
    with _isolated_app_data() as td:
        root = Path(td)
        ctrl = rc.RecordController()
        ctrl.start()
        try:
            ws, dataset = _workspace(root / "proj")
            _session(ctrl, dataset, img_size=28, channels=1)
            _plant_trained(ws, dataset, tflite_bytes=b"TFL3-dummy" * 10)
            sub = ws / "exports" / "run_20260102_100000_aaaaaa"
            with _stub_export_sources():
                status, body = _post_json(ctrl.port, "/export/flash", {
                    "session": "s", "export_dir": str(sub),
                    "model_name": "model", "array_name": "g_model",
                    "serial_port": "/dev/cu.fake", "serial_baud": 921600,
                    "model_id": "latest",
                })
            assert status == 200, (status, body)
            assert body.get("ok") == "0" and body.get("code") == "FLASH_NOT_CONFIGURED", body
            assert body.get("export_dir") == str(sub.resolve()), body
            assert "Model staged in" in str(body.get("error")), body
            staged = sorted(p.name for p in sub.iterdir())
            assert staged == [
                "labels.txt", "model.tflite", "model_model_data.cpp",
                "model_model_data.h", "model_resolver.h",
                "model_settings.cpp", "model_settings.h",
            ], staged
            assert (ws / "deployed.json").is_file()

            # /export/run into a per-model exports/<model_id>/ folder too
            sub2 = ws / "exports" / "latest"
            with _stub_export_sources():
                status, body = _post_json(ctrl.port, "/export/run", {
                    "session": "s", "export_dir": str(sub2),
                    "model_name": "model", "array_name": "g_model", "overwrite": True,
                })
            assert status == 200 and body.get("ok") == "1", (status, body)
            assert (sub2 / "model.tflite").is_file()
        finally:
            ctrl.stop()


def test_export_flash_blocks_oversized_model():
    with _isolated_app_data() as td:
        root = Path(td)
        ctrl = rc.RecordController()
        ctrl.start()
        try:
            ws, dataset = _workspace(root / "proj")
            _session(ctrl, dataset, img_size=28, channels=1)
            run = _plant_trained(ws, dataset, tflite_bytes=b"x")
            with open(run / "model.tflite", "wb") as fh:
                fh.truncate(BIG_BYTES)
            sub = ws / "exports" / "latest"
            status, body = _post_json(ctrl.port, "/export/flash", {
                "session": "s", "export_dir": str(sub),
            })
            assert status == 400 and body.get("code") == "MODEL_TOO_LARGE", (status, body)
            assert not sub.exists()
        finally:
            ctrl.stop()


# ── 6. /system/diagnostics ─────────────────────────────────────────────────
def test_system_diagnostics_writes_a_zip_bundle():
    with _isolated_app_data() as td:
        root = Path(td)
        ctrl = rc.RecordController()
        ctrl.start()
        try:
            ws, dataset = _workspace(root / "proj")
            _session(ctrl, dataset)
            out_dir = root / "diag_out"
            status, body = _post_json(ctrl.port, "/system/diagnostics", {"output_dir": str(out_dir)})
            assert status == 200 and body.get("ok") == "1", (status, body)
            zip_path = Path(str(body.get("path") or ""))
            assert zip_path.is_file() and zip_path.name.startswith("AIoScout_Diagnostics_"), zip_path
            with zipfile.ZipFile(zip_path) as zf:
                names = set(zf.namelist())
                assert "meta.json" in names
                assert "global_settings.json" in names
                assert "projects/summary.json" in names
                assert "logs/tail.log" in names
                meta = json.loads(zf.read("meta.json").decode("utf-8"))
                assert meta.get("python") and meta.get("python_version") and meta.get("os")
                settings = json.loads(zf.read("global_settings.json").decode("utf-8"))
                # home directory collapsed to "~" (sanitized for sharing)
                assert str(Path.home()) not in json.dumps(settings)
                summary = json.loads(zf.read("projects/summary.json").decode("utf-8"))
                assert any(p.get("session") == "s" for p in summary.get("projects", []))
                # the summary must never carry raw photos
                assert not any(n.lower().endswith((".png", ".jpg")) for n in names)
        finally:
            ctrl.stop()


# ── 7. /projects/recent/clear ──────────────────────────────────────────────
def test_projects_recent_clear_empties_the_list_until_new_activity():
    with _isolated_app_data() as td:
        root = Path(td)
        ctrl = rc.RecordController()
        ctrl.start()
        try:
            parent = root / "projects"
            parent.mkdir()
            res = ctrl._create_project({
                "type": "image", "folderName": "first_proj",
                "parent": str(parent), "classes": [],
            })
            assert res.get("ok") == "1", res
            names = [p.get("name") for p in rc._recent_projects_payload()["projects"]]
            assert "first_proj.tmproj" in names, names

            status, body = _post_json(ctrl.port, "/projects/recent/clear", {})
            assert status == 200 and body.get("ok") == "1", (status, body)
            assert rc._recent_projects_payload()["projects"] == []

            # a newly created project shows up again
            time.sleep(0.02)
            res2 = ctrl._create_project({
                "type": "image", "folderName": "second_proj",
                "parent": str(parent), "classes": [],
            })
            assert res2.get("ok") == "1", res2
            names = [p.get("name") for p in rc._recent_projects_payload()["projects"]]
            assert "second_proj.tmproj" in names, names
            assert "first_proj.tmproj" not in names, names
        finally:
            ctrl.stop()


# ── 8. /system/reveal ──────────────────────────────────────────────────────
def test_system_reveal_validates_path_and_is_headless_safe():
    with _isolated_app_data() as td:
        root = Path(td)
        ctrl = rc.RecordController()
        ctrl.start()
        try:
            target = root / "some_folder"
            target.mkdir()
            status, body = _post_json(ctrl.port, "/system/reveal", {"path": str(target)})
            assert status == 200 and body.get("ok") == "1", (status, body)
            assert body.get("revealed") == str(target.resolve()), body
            # system denylist -> 403
            status, body = _post_json(ctrl.port, "/system/reveal", {"path": "/usr"})
            assert status == 403, (status, body)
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
