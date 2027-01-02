"""GET /sample_processed — the 02 EDIT 'Processed' gallery PNG route.

The route returns the processed image for ONE sample as image/png bytes,
produced by the SAME authoritative pipeline as POST /preprocess/preview
(persisted class_preprocess + sample_preprocess override + sign_sequences /
reading_order), so the gallery thumbnails are byte-identical to the Edit
worktable:
  image               true 256-level ROI crop at the default 0/100 thresholds,
                      the threshold mask only once Dark/Lum are moved
  ocr / sign_ocr      the canonical 28x28 black-ink-on-white glyph

Checked here:
  image      GET bytes == /preprocess/preview processed_image_b64; 256-level
  tuned      moved thresholds (persisted class cfg / sample override) match
             /preprocess/preview too and differ from the default view
  cache      a matching .tm_processed_cache entry is served without re-running
             the pipeline (fast_mode=False rebuild — the preview's mode)
  sign_ocr   GET bytes == preview, 28x28 black-ink-on-white glyph
  reveal     POST /system/reveal creates a missing <project>/exports/... dir
             before the OS call (and 404s on other missing paths)

Run:
    .venv/bin/python -m pytest tests/test_sample_processed.py -q
or, with no test runner installed:
    .venv/bin/python tests/test_sample_processed.py
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import record_controller as rc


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


def _glyph_png() -> bytes:
    """A dark 'L' on light paper (a glyph-like 96x96 sample)."""
    arr = np.full((96, 96), 230, dtype=np.uint8)
    arr[20:76, 30:40] = 20
    arr[66:76, 30:64] = 20
    return rc._to_png_bytes(Image.fromarray(arr, mode="L"))


def _session(ctrl: rc.RecordController, dataset: Path, *, project_type: str,
             img_size: int, session_id: str = "s") -> str:
    ctrl.set_config(session_id, rc.SessionConfig(
        dataset_root=dataset,
        serial_port="",
        serial_baud=921600,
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


def _get_png(port: int, path: str) -> Tuple[int, bytes, str]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=120) as res:
            return res.status, res.read(), str(res.headers.get("Content-Type") or "")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), str(exc.headers.get("Content-Type") or "")


DEFAULT_CFG = {"mode": "auto_by_label", "bg_dark_thresh": 0, "bg_lum_thresh": 100, "manual_roi": None}


# ── image project ──────────────────────────────────────────────────────────
def test_sample_processed_image_matches_preprocess_preview_and_is_256_level():
    with _isolated_app_data() as td:
        root = Path(td)
        ws = root / "proj"
        dataset = ws / "dataset"
        (dataset / "A").mkdir(parents=True)
        (dataset / "A" / "p1.png").write_bytes(_photo_png())
        ctrl = rc.RecordController()
        ctrl.start()
        try:
            _session(ctrl, dataset, project_type="image", img_size=96)
            ctrl._classes_save(dataset, ["A"])

            status, prev = _post_json(ctrl.port, "/preprocess/preview", {
                "session": "s", "class": "A", "filename": "p1.png",
                "class_config": DEFAULT_CFG, "sample_config": DEFAULT_CFG,
            })
            assert status == 200 and prev.get("ok") == "1", (status, prev)
            want = base64.b64decode(prev["processed_image_b64"])

            status, got, ctype = _get_png(
                ctrl.port, "/sample_processed?session=s&class=A&filename=p1.png&v=1"
            )
            assert status == 200, status
            assert ctype.startswith("image/png"), ctype
            assert got == want, "GET /sample_processed must equal /preprocess/preview"
            arr = np.asarray(Image.open(io.BytesIO(got)).convert("L"))
            assert arr.shape == (96, 96), arr.shape
            assert np.unique(arr).size > 32, "default thresholds show the 256-level crop"

            # 404 for an unknown sample
            status, _body, _ctype = _get_png(
                ctrl.port, "/sample_processed?session=s&class=A&filename=nope.png"
            )
            assert status == 404, status
        finally:
            ctrl.stop()


def test_sample_processed_image_tuned_thresholds_match_preview_and_differ():
    with _isolated_app_data() as td:
        root = Path(td)
        ws = root / "proj"
        dataset = ws / "dataset"
        (dataset / "A").mkdir(parents=True)
        (dataset / "A" / "p1.png").write_bytes(_photo_png())
        ctrl = rc.RecordController()
        ctrl.start()
        try:
            _session(ctrl, dataset, project_type="image", img_size=96)
            ctrl._classes_save(dataset, ["A"])

            status, prev_default = _post_json(ctrl.port, "/preprocess/preview", {
                "session": "s", "class": "A", "filename": "p1.png",
                "class_config": DEFAULT_CFG, "sample_config": DEFAULT_CFG,
            })
            assert status == 200 and prev_default.get("ok") == "1"
            default_bytes = base64.b64decode(prev_default["processed_image_b64"])

            # Persist a tuned CLASS config (thresholds moved off 0/100).
            tuned_cls = {"mode": "auto_by_label", "bg_dark_thresh": 40, "bg_lum_thresh": 90,
                         "manual_roi": None}
            ctrl._classes_save(dataset, ["A"], class_preprocess={"A": tuned_cls})
            status, prev_tuned = _post_json(ctrl.port, "/preprocess/preview", {
                "session": "s", "class": "A", "filename": "p1.png",
                "class_config": tuned_cls, "sample_config": tuned_cls,
            })
            assert status == 200 and prev_tuned.get("ok") == "1"
            tuned_bytes = base64.b64decode(prev_tuned["processed_image_b64"])
            assert tuned_bytes != default_bytes, "moved thresholds must change the processed view"

            status, got, _ctype = _get_png(
                ctrl.port, "/sample_processed?session=s&class=A&filename=p1.png"
            )
            assert status == 200
            assert got == tuned_bytes, "GET must honor the persisted class_preprocess"

            # A per-SAMPLE override wins over the class config.
            tuned_sample = {"mode": "auto_by_label", "bg_dark_thresh": 10, "bg_lum_thresh": 200,
                            "manual_roi": None}
            ctrl._classes_save(
                dataset, ["A"],
                class_preprocess={"A": tuned_cls},
                sample_preprocess={"A": {"p1.png": tuned_sample}},
            )
            status, prev_s = _post_json(ctrl.port, "/preprocess/preview", {
                "session": "s", "class": "A", "filename": "p1.png",
                "class_config": tuned_cls, "sample_config": tuned_sample,
            })
            assert status == 200 and prev_s.get("ok") == "1"
            sample_bytes = base64.b64decode(prev_s["processed_image_b64"])
            status, got2, _ctype = _get_png(
                ctrl.port, "/sample_processed?session=s&class=A&filename=p1.png"
            )
            assert status == 200
            assert got2 == sample_bytes, "GET must honor the sample_preprocess override"
        finally:
            ctrl.stop()


def test_sample_processed_reuses_processed_cache_when_it_matches():
    with _isolated_app_data() as td:
        root = Path(td)
        ws = root / "proj"
        dataset = ws / "dataset"
        (dataset / "A").mkdir(parents=True)
        (dataset / "A" / "p1.png").write_bytes(_photo_png())
        ctrl = rc.RecordController()
        try:
            _session(ctrl, dataset, project_type="image", img_size=96)
            ctrl._classes_save(dataset, ["A"])
            want = ctrl._sample_processed_png(
                dataset, "A", "p1.png", project_type="image", out_size=96
            )

            # A fast_mode=False rebuild is the mode /preprocess/preview runs.
            ctrl._rebuild_processed_cache(
                dataset, fast_mode=False, out_size=96, project_type="image"
            )
            manifest_path = dataset.parent / ".tm_processed_cache" / ".manifest.json"
            assert manifest_path.is_file()

            # With a matching manifest the pipeline must NOT run again.
            orig = ctrl._preprocess_image_png

            def _boom(*_a, **_k):
                raise AssertionError("pipeline re-ran despite a matching processed cache")

            ctrl._preprocess_image_png = _boom
            try:
                cached = ctrl._sample_processed_png(
                    dataset, "A", "p1.png", project_type="image", out_size=96
                )
            finally:
                ctrl._preprocess_image_png = orig
            assert cached == want

            # Changing the class config invalidates the cache -> recompute.
            tuned = {"mode": "auto_by_label", "bg_dark_thresh": 40, "bg_lum_thresh": 90,
                     "manual_roi": None}
            ctrl._classes_save(dataset, ["A"], class_preprocess={"A": tuned})
            fresh = ctrl._sample_processed_png(
                dataset, "A", "p1.png", project_type="image", out_size=96
            )
            assert fresh != want, "stale cache entry must not be served after a config change"
        finally:
            ctrl.stop()


# ── sign_ocr project: canonical 28x28 black-ink-on-white glyph ────────────
def test_sample_processed_sign_ocr_returns_canonical_glyph():
    with _isolated_app_data() as td:
        root = Path(td)
        ws = root / "proj"
        dataset = ws / "dataset"
        (dataset / "A").mkdir(parents=True)
        (dataset / "A" / "g1.png").write_bytes(_glyph_png())
        ctrl = rc.RecordController()
        ctrl.start()
        try:
            _session(ctrl, dataset, project_type="sign_ocr", img_size=28)
            ctrl._classes_save(dataset, ["A"])
            ctrl._save_train_cfg("s", {"sign_sequences": ["A12"], "reading_order": "ltr"})

            status, prev = _post_json(ctrl.port, "/preprocess/preview", {
                "session": "s", "class": "A", "filename": "g1.png",
                "class_config": DEFAULT_CFG, "sample_config": DEFAULT_CFG,
                "sign_sequences": ["A12"], "reading_order": "ltr",
            })
            assert status == 200 and prev.get("ok") == "1", (status, prev)
            want = base64.b64decode(prev["processed_image_b64"])

            status, got, ctype = _get_png(
                ctrl.port, "/sample_processed?session=s&class=A&filename=g1.png&v=7"
            )
            assert status == 200, status
            assert ctype.startswith("image/png"), ctype
            assert got == want, "GET /sample_processed must equal /preprocess/preview"
            arr = np.asarray(Image.open(io.BytesIO(got)).convert("L"))
            assert arr.shape == (28, 28), arr.shape
            # black ink on white: both extremes present, background white
            assert int(arr.max()) == 255 and int(arr.min()) == 0, (arr.min(), arr.max())
            assert int((arr >= 250).mean() * 100) > 30, "white paper background expected"
        finally:
            ctrl.stop()


# ── POST /system/reveal creates missing exports folders ────────────────────
def test_system_reveal_creates_missing_exports_folder():
    with _isolated_app_data() as td:
        root = Path(td)
        ws = root / "proj"
        (ws / "dataset").mkdir(parents=True)
        ctrl = rc.RecordController()
        ctrl.start()
        try:
            target = ws / "exports" / "run_20260102_100000_aaaaaa"
            assert not target.exists()
            status, body = _post_json(ctrl.port, "/system/reveal", {"path": str(target)})
            assert status == 200 and body.get("ok") == "1", (status, body)
            assert target.is_dir(), "reveal must mkdir a missing exports/ subfolder"
            assert Path(str(body.get("revealed") or "")).resolve() == target.resolve()

            # A missing path that is NOT inside an exports dir stays an error.
            missing = ws / "not_here"
            status, body = _post_json(ctrl.port, "/system/reveal", {"path": str(missing)})
            assert status == 404, (status, body)
            assert not missing.exists()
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
