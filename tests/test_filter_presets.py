"""04 PREVIEW filter presets: backend persistence + .tmproj round-trip.

A preset is a named Dark/Lum + OOD-gate combination the Preview page can
re-apply.  The backend keeps at most 5 (Slots #1–#5), sanitized, in the
project's Tier-1 sidecar (`<workspace>/tm_project_state.json`) — the same
file a `.tmproj` archive carries — and never marks the dataset dirty for them
(live preview thresholds are not training inputs).

Checked here:
  sanitize    clamps every field, swaps an inverted signMin/signMax range,
              drops junk, keeps the newest 5 by timestamp
  endpoint    POST /preview/presets saves up to 5 presets, persists them to
              tm_project_state.json and does NOT flip dataset_dirty_since_train
  state       GET /project/state returns the saved filter_presets ([] default)
  round-trip  /project/save packs filter_presets into the archive and a
              reopen restores them (workspace sidecar + open payload); a
              legacy archive without the field opens cleanly with []

Run with:
    .venv/bin/python -m pytest tests/test_filter_presets.py -q
or, with no test runner installed:
    .venv/bin/python tests/test_filter_presets.py
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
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

# Five filled slots (newest-first, the order the sanitizer stores them in) —
# Slot #4 and Slot #5 must survive .tmproj save/open without truncation.
SAVED_PRESETS = [
    {
        "id": "p5", "name": "Slot 5", "timestamp": 1700000005000,
        "dark": 5, "lum": 205, "maxProb": 0.5, "entropy": 0.8,
        "signMin": 1.0, "signMax": 50.0,
    },
    {
        "id": "p4", "name": "Slot 4", "timestamp": 1700000004000,
        "dark": 8, "lum": 190, "maxProb": 0.52, "entropy": 0.75,
        "signMin": 1.2, "signMax": 55.0,
    },
    {
        "id": "p3", "name": "Slot 3", "timestamp": 1700000003000,
        "dark": 10, "lum": 170, "maxProb": 0.45, "entropy": 0.82,
        "signMin": 0.8, "signMax": 65.0,
    },
    {
        "id": "p2", "name": "Slot 2", "timestamp": 1700000002000,
        "dark": 14, "lum": 160, "maxProb": 0.42, "entropy": 0.85,
        "signMin": 0.5, "signMax": 70.0,
    },
    {
        "id": "p1", "name": "Bright sign", "timestamp": 1700000000000,
        "dark": 12, "lum": 180, "maxProb": 0.55, "entropy": 0.7,
        "signMin": 1.5, "signMax": 60.0,
    },
]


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


def _png(value: int = 120) -> bytes:
    return rc._to_png_bytes(Image.fromarray(np.full((96, 96), value, np.uint8), mode="L"))


def _workspace(root: Path):
    """(controller, dataset_root) for a small trained-free image project."""
    ws = root / "proj"
    dataset = ws / "dataset"
    dataset.mkdir(parents=True)
    ctrl = rc.RecordController()
    ctrl.set_config("s", rc.SessionConfig(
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
        project_type=rc.PROJECT_TYPE_IMAGE,
    ))
    ctrl._classes_save(dataset, ["A", "1"])
    for name in ("A", "1"):
        (dataset / name).mkdir()
        (dataset / name / "capture_1.png").write_bytes(_png(120))
    return ctrl, dataset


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


def _get_json(port: int, path: str) -> Tuple[int, Any]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=120) as res:
            return res.status, json.loads(res.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, raw


# ── the sanitizer ─────────────────────────────────────────────────────────
def test_sanitize_filter_presets_clamps_defaults_and_caps():
    assert rc._sanitize_filter_presets(None) == []
    assert rc._sanitize_filter_presets("junk") == []
    assert rc._sanitize_filter_presets([1, "x", None]) == []

    out = rc._sanitize_filter_presets([{
        "id": "a", "name": "x", "timestamp": 1,
        "dark": 300, "lum": -3, "maxProb": 2, "entropy": -1,
        "signMin": 80, "signMax": 20,
    }])
    assert out == [{
        "id": "a", "name": "x", "timestamp": 1,
        "dark": 255, "lum": 0, "maxProb": 1.0, "entropy": 0.0,
        "signMin": 20.0, "signMax": 80.0,  # clamped then swapped
    }]

    # missing numeric fields take the /preview/ood defaults
    defaulted = rc._sanitize_filter_presets([{"id": "d", "name": "d", "timestamp": ""}])
    assert defaulted == [{
        "id": "d", "name": "d", "timestamp": "",
        "dark": 0, "lum": 100, "maxProb": 0.4, "entropy": 0.85,
        "signMin": 0.3, "signMax": 70.0,
    }]

    # more than 5 sent -> the newest 5 by timestamp are kept (Slots #1–#5)
    many = [{"id": str(i), "name": "n", "timestamp": 100 + i} for i in range(7)]
    kept = rc._sanitize_filter_presets(many)
    assert [p["id"] for p in kept] == ["6", "5", "4", "3", "2"], kept
    assert len(rc._sanitize_filter_presets(many * 2)) == 5
    assert rc.FILTER_PRESETS_MAX == 5


# ── POST /preview/presets + GET /project/state ────────────────────────────
def test_preview_presets_endpoint_saves_five_and_keeps_dataset_clean():
    with _isolated_app_data() as td:
        ctrl, dataset = _workspace(Path(td))
        ctrl.start()
        try:
            presets = [
                {
                    "id": f"p{i}", "name": f"Preset {i}", "timestamp": 1000 + i,
                    "dark": 10 + i, "lum": 100 + i, "maxProb": 0.4,
                    "entropy": 0.85, "signMin": 0.3, "signMax": 70.0,
                }
                for i in range(6)
            ]
            # the newest one also carries out-of-range values
            presets[5].update({
                "dark": 999, "lum": -5, "maxProb": 1.7, "entropy": -0.2,
                "signMin": 90.0, "signMax": 10.0,
            })
            status, body = _post_json(
                ctrl.port, "/preview/presets",
                {"session": "s", "presets": presets},
            )
            assert status == 200 and body.get("ok") == "1", (status, body)
            saved = body["filter_presets"]
            assert len(saved) == 5, saved
            assert [p["id"] for p in saved] == ["p5", "p4", "p3", "p2", "p1"], saved
            assert saved[0]["dark"] == 255 and saved[0]["lum"] == 0
            assert saved[0]["maxProb"] == 1.0 and saved[0]["entropy"] == 0.0
            assert saved[0]["signMin"] == 10.0 and saved[0]["signMax"] == 90.0

            # persisted to the workspace tm_project_state.json sidecar
            side = json.loads(
                (dataset.parent / "tm_project_state.json").read_text(encoding="utf-8")
            )
            assert side["filter_presets"] == saved

            # live preview thresholds are NOT training inputs: the dataset
            # must stay clean (dataset_dirty_since_train == False)
            assert not ctrl._dataset_dirty_since_train(dataset)
            status, state = _get_json(ctrl.port, "/project/state?session=s")
            assert status == 200 and state.get("ok") == "1", (status, state)
            assert state["filter_presets"] == saved, state.get("filter_presets")
            assert state["dataset_dirty_since_train"] is False

            # a meta commit (what /project/touch triggers) keeps the presets
            ctrl._project_meta_commit("s")
            assert ctrl._filter_presets_load(dataset) == saved
        finally:
            ctrl.stop()


def test_project_state_defaults_filter_presets_to_empty_list():
    with _isolated_app_data() as td:
        ctrl, dataset = _workspace(Path(td))
        try:
            state = ctrl._runtime_state_payload("s")
            assert state.get("filter_presets") == [], state.get("filter_presets")
            assert ctrl._project_state_payload(dataset).get("filter_presets") == []
        finally:
            ctrl.stop()


# ── .tmproj round-trip ────────────────────────────────────────────────────
def test_tmproj_save_and_open_preserve_filter_presets():
    with _isolated_app_data() as td:
        root = Path(td)
        ctrl, dataset = _workspace(root / "src")
        try:
            ctrl._filter_presets_store(dataset, SAVED_PRESETS)
            archive = root / "saved.tmproj"
            ctrl._project_save("s", archive)
            with zipfile.ZipFile(archive) as zf:
                state_in = json.loads(zf.read("tm_project_state.json").decode("utf-8"))
            assert state_in.get("filter_presets") == SAVED_PRESETS, state_in.get("filter_presets")

            # the bind payload (runtime state) carries them too
            bound = ctrl._bind_project(None, str(dataset.parent))
            assert bound.get("ok") == "1", bound
            assert (bound.get("state") or {}).get("filter_presets") == SAVED_PRESETS
        finally:
            ctrl.stop()

        # reopen into a fresh workspace/session
        ctrl2, dataset2 = _workspace(root / "dst")
        try:
            state = ctrl2._project_open("s", archive)
            assert state.get("filter_presets") == SAVED_PRESETS, state.get("filter_presets")
            # and the workspace sidecar the /project/state endpoint reads
            runtime = ctrl2._runtime_state_payload("s")
            assert runtime.get("filter_presets") == SAVED_PRESETS, runtime.get("filter_presets")
        finally:
            ctrl2.stop()


def test_legacy_tmproj_without_filter_presets_opens_with_empty_list():
    with _isolated_app_data() as td:
        root = Path(td)
        ctrl, dataset = _workspace(root / "src")
        try:
            ctrl._filter_presets_store(dataset, SAVED_PRESETS)
            archive = root / "saved.tmproj"
            ctrl._project_save("s", archive)
        finally:
            ctrl.stop()

        # Strip the field — an archive written before presets existed.
        legacy = root / "legacy.tmproj"
        with zipfile.ZipFile(archive) as zin, zipfile.ZipFile(
            legacy, "w", compression=zipfile.ZIP_DEFLATED
        ) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "tm_project_state.json":
                    state = json.loads(data.decode("utf-8"))
                    state.pop("filter_presets", None)
                    data = json.dumps(state).encode("utf-8")
                zout.writestr(item, data)

        ctrl2, dataset2 = _workspace(root / "dst")
        try:
            # the destination workspace still has stale presets on purpose:
            # opening the legacy archive must clear them, not inherit them
            ctrl2._filter_presets_store(dataset2, SAVED_PRESETS)
            state = ctrl2._project_open("s", legacy)
            assert state.get("filter_presets") == [], state.get("filter_presets")
            assert ctrl2._runtime_state_payload("s").get("filter_presets") == []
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
