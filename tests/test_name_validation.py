"""Backend name validation for /project/new and /export/run.

A project folder name is also the .tmproj base, and the export writes
`model_name` / `array_name` into the generated Arduino sources as a file
base, an include guard and a C array symbol.  `.`, `-`, spaces or a leading
digit break that sketch, so the backend enforces the strict C++ identifier
rule (^[A-Za-z_][A-Za-z0-9_]*$, max 64 characters) on both creation
endpoints — the SPA validates the same rule in real time for the user.

Checked here:
  /project/new  rejects `-`, `.`, spaces, a leading digit, > 64 chars and
                non-ASCII names with a 400 INVALID_NAME JSON (never silently
                sanitizes, never creates the folder)
  /project/new  rejects ANY existing <parent>/<folderName> entry — a project
                folder, an empty leftover folder or a stray file — with
                409 {code: ALREADY_EXISTS, error: "Project folder already
                exists. Please choose another name."} and leaves it untouched
  /export/run   rejects invalid model_name / array_name with 400 INVALID_NAME
                before touching the export directory
  legacy        /project/bind keeps opening old projects whose on-disk folder
                has hyphens/dots (opening never applies the strict rule)

Run with:
    .venv/bin/python -m pytest tests/test_name_validation.py -q
or, with no test runner installed:
    .venv/bin/python tests/test_name_validation.py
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


@contextlib.contextmanager
def _isolated_app_data():
    """Point app_data_dir() at a throwaway dir for the duration of a test.

    Self-contained (no conftest needed): without it RecordController writes
    its disk-backed Recent-Projects MRU into the real app-data profile.
    ``TFLITE_ALLOW_TEMP_PROJECTS`` keeps the deliberate temp project roots
    visible to the MRU while the test runs.
    """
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


def _new_payload(parent: Path, folder_name: str, *, key: str = "folderName") -> Dict[str, Any]:
    return {
        "type": "image",
        key: folder_name,
        "parent": str(parent),
        "classes": [],
    }


def _post_json(port: int, path: str, payload: Dict[str, Any]) -> Tuple[int, Any]:
    url = f"http://127.0.0.1:{port}{path}"
    req = urllib.request.Request(
        url,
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


# ── the rule itself ───────────────────────────────────────────────────────
def test_identifier_rule_matches_the_cpp_identifier_contract():
    good = ["model", "g_model", "_private", "A1_b", "a" * 64]
    bad = [
        "", "my-model", "my.model", "my model", "1model", "model!",
        "模型", "a/b", "a" * 65, "model\n",
    ]
    for value in good:
        assert rc._is_valid_cpp_identifier(value), value
    for value in bad:
        assert not rc._is_valid_cpp_identifier(value), value


# ── /project/new ──────────────────────────────────────────────────────────
def test_create_project_rejects_names_that_are_not_cpp_identifiers():
    with _isolated_app_data() as td:
        ctrl = rc.RecordController()
        try:
            parent = td / "projects"
            parent.mkdir()
            for bad in ("my-project", "my.project", "my project", "1sign", "x" * 65, "标志"):
                res = ctrl._create_project(_new_payload(parent, bad))
                assert res.get("ok") == "0", (bad, res)
                assert res.get("code") == "INVALID_NAME", (bad, res)
                assert res.get("status") == 400, (bad, res)
                assert "Project name" in str(res.get("error")), (bad, res)
                assert not (parent / bad).exists(), bad
            # the payload's fallback `name` key is held to the same rule
            res = ctrl._create_project(_new_payload(parent, "bad-name", key="name"))
            assert res.get("code") == "INVALID_NAME", res
            # nothing was staged or created for any rejected name
            assert list(parent.iterdir()) == []
        finally:
            ctrl.stop()


def test_create_project_accepts_a_valid_identifier_name():
    with _isolated_app_data() as td:
        ctrl = rc.RecordController()
        try:
            parent = td / "projects"
            parent.mkdir()
            res = ctrl._create_project(_new_payload(parent, "sign_v2"))
            assert res.get("ok") == "1", res
            folder = parent / "sign_v2"
            assert folder.is_dir()
            assert (folder / "sign_v2.tmproj").is_file()
            assert res.get("session")
        finally:
            ctrl.stop()


def test_create_project_rejects_existing_folder_unknown_to_the_registry():
    """The disk is the source of truth: an existing folder that is not in
    the SPA registry still blocks creation with the clean ALREADY_EXISTS
    JSON and is never touched."""
    with _isolated_app_data() as td:
        ctrl = rc.RecordController()
        try:
            parent = td / "projects"
            parent.mkdir()
            existing = parent / "taken_name"
            existing.mkdir()
            (existing / "keep.txt").write_text("user data", encoding="utf-8")

            res = ctrl._create_project(_new_payload(parent, "taken_name"))
            assert res == {
                "ok": "0",
                "code": "ALREADY_EXISTS",
                "error": "Project folder already exists. Please choose another name.",
                "status": 409,
            }, res
            assert (existing / "keep.txt").read_text(encoding="utf-8") == "user data"
            assert not (existing / "dataset").exists()
            assert not list(parent.glob("import.tmp-*"))
        finally:
            ctrl.stop()


def test_create_project_rejects_existing_empty_folder_without_overwriting():
    with _isolated_app_data() as td:
        ctrl = rc.RecordController()
        try:
            parent = td / "projects"
            parent.mkdir()
            existing = parent / "empty_but_here"
            existing.mkdir()

            res = ctrl._create_project(_new_payload(parent, "empty_but_here"))
            assert res.get("code") == "ALREADY_EXISTS", res
            assert res.get("error") == "Project folder already exists. Please choose another name."
            # the empty folder was left alone, not replaced by a new project
            assert existing.is_dir()
            assert list(existing.iterdir()) == []
        finally:
            ctrl.stop()


def test_create_project_rejects_a_file_at_the_target_path():
    """A stray file named like the project used to raise NotADirectoryError
    (a 500); it is now the same clean ALREADY_EXISTS error."""
    with _isolated_app_data() as td:
        ctrl = rc.RecordController()
        try:
            parent = td / "projects"
            parent.mkdir()
            (parent / "file_here").write_text("not a folder", encoding="utf-8")

            res = ctrl._create_project(_new_payload(parent, "file_here"))
            assert res.get("code") == "ALREADY_EXISTS", res
            assert (parent / "file_here").read_text(encoding="utf-8") == "not a folder"
        finally:
            ctrl.stop()


def test_creating_the_same_project_twice_is_refused():
    with _isolated_app_data() as td:
        ctrl = rc.RecordController()
        try:
            parent = td / "projects"
            parent.mkdir()
            first = ctrl._create_project(_new_payload(parent, "dup_proj"))
            assert first.get("ok") == "1", first
            second = ctrl._create_project(_new_payload(parent, "dup_proj"))
            assert second.get("code") == "ALREADY_EXISTS", second
        finally:
            ctrl.stop()


# ── /export/run ───────────────────────────────────────────────────────────
def test_export_run_rejects_names_that_are_not_cpp_identifiers():
    ctrl = rc.RecordController()
    try:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            cases = [
                ("my-model", "g_model"),
                ("my.model", "g_model"),
                ("1model", "g_model"),
                ("model", "1bad"),
                ("model", "g-model"),
                ("model", "g model"),
                ("model", ""),
                ("", "g_model"),
                ("a" * 65, "g_model"),
            ]
            for model_name, array_name in cases:
                try:
                    ctrl._export_run("s", out, model_name, array_name, overwrite=True)
                except rc.InvalidNameError as exc:
                    assert exc.code == "INVALID_NAME", exc.code
                else:
                    raise AssertionError(
                        f"accepted invalid names: {model_name!r} / {array_name!r}"
                    )
            # rejected before the export directory is touched or the session read
            assert not out.exists()
            # valid identifiers pass the name gate and fail later on the
            # missing session instead — the rule is strict, not over-eager.
            try:
                ctrl._export_run("s", out, "model", "g_model", overwrite=True)
            except rc.InvalidNameError:
                raise AssertionError("valid identifiers must pass the name gate")
            except RuntimeError as exc:
                assert "missing config" in str(exc)
    finally:
        ctrl.stop()


# ── HTTP surface: the exact JSON the SPA receives ─────────────────────────
def test_http_project_new_and_export_run_return_the_structured_errors():
    with _isolated_app_data() as td:
        ctrl = rc.RecordController()
        ctrl.start()
        try:
            port = ctrl.port
            parent = td / "projects"
            parent.mkdir()

            status, body = _post_json(port, "/project/new", _new_payload(parent, "bad-name"))
            assert status == 400, (status, body)
            assert body.get("ok") == "0" and body.get("code") == "INVALID_NAME", body

            status, body = _post_json(port, "/project/new", _new_payload(parent, "taken_name"))
            assert status == 200 and body.get("ok") == "1", (status, body)

            status, body = _post_json(port, "/project/new", _new_payload(parent, "taken_name"))
            assert status == 409, (status, body)
            assert body == {
                "ok": "0",
                "code": "ALREADY_EXISTS",
                "error": "Project folder already exists. Please choose another name.",
            }, body

            out = td / "out"
            status, body = _post_json(
                port, "/export/run",
                {"session": "s", "export_dir": str(out),
                 "model_name": "my-model", "array_name": "g_model"},
            )
            assert status == 400 and body.get("code") == "INVALID_NAME", (status, body)
            status, body = _post_json(
                port, "/export/run",
                {"session": "s", "export_dir": str(out),
                 "model_name": "model", "array_name": "g-model"},
            )
            assert status == 400 and body.get("code") == "INVALID_NAME", (status, body)
            assert not out.exists()
        finally:
            ctrl.stop()


# ── backward compatibility: opening never applies the strict rule ─────────
def test_legacy_hyphen_dot_projects_can_still_be_bound():
    with _isolated_app_data() as td:
        ctrl = rc.RecordController()
        try:
            parent = td / "projects"
            parent.mkdir()
            res = ctrl._create_project(_new_payload(parent, "legacy_src"))
            assert res.get("ok") == "1", res

            # An older project on disk: hyphen + dot in the folder and .tmproj
            legacy = parent / "old-plate.v1"
            (parent / "legacy_src").rename(legacy)
            (legacy / "legacy_src.tmproj").rename(legacy / "old-plate.v1.tmproj")

            bound = ctrl._bind_project(None, str(legacy))
            assert bound.get("ok") == "1", bound
            assert bound.get("session")
            assert (bound.get("project") or {}).get("name") == "old-plate.v1.tmproj"

            # and the archive path itself still opens
            bound2 = ctrl._bind_project(str(legacy / "old-plate.v1.tmproj"), None)
            assert bound2.get("ok") == "1", bound2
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
