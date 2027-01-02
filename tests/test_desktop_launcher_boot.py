"""Desktop launcher regression tests: frameless quit, clean cold start, fs browser.

Covers the three critical launch bugs:
  1. frameless window + a working custom × / Quit that releases workers;
  2. no prototype classes/samples/plates/recent rows on cold boot or NEW;
  3. #fsBrowserModal works before any project/session exists.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SHELL = REPO_ROOT / "AIoScout_UI_Shell.html"
LAUNCHER = REPO_ROOT / "AItraining" / "desktop_launcher.py"


def _suppress_startup_tour(page):
    """Pre-seed the tutorial's localStorage flags so the first-visit v3 tour
    does not auto-open over the workspace in headless tests (its 4-scrim
    spotlight intercepts clicks on #btnReturnHome etc.)."""
    try:
        page.add_init_script(
            "try {"
            " ['image', 'ocr', 'sign_ocr'].forEach(function (t) {"
            "  localStorage.setItem('tm_tour_seen_' + t + '_v3', '1');"
            "  localStorage.setItem('tm_tour_autoskip_' + t + '_v3', '1');"
            " });"
            "} catch (e) {}"
        )
    except Exception:
        pass


def _call(base: str, path: str, payload: dict | None = None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        base + path,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as res:
            return res.status, json.loads(res.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        try:
            body = json.loads(body)
        except Exception:
            pass
        return exc.code, body


@pytest.fixture(scope="module")
def controller():
    from record_controller import RecordController

    # Isolate global_settings.json so the hidden-files toggle test never
    # mutates the developer's real app preferences.
    data_dir = Path(tempfile.mkdtemp(prefix="aioscout_boot_data_"))
    old_env = os.environ.get("TFLITE_TRAINING_DATA_DIR")
    os.environ["TFLITE_TRAINING_DATA_DIR"] = str(data_dir)
    ctl = RecordController()
    ctl.start()
    try:
        yield ctl
    finally:
        ctl.stop()
        if old_env is None:
            os.environ.pop("TFLITE_TRAINING_DATA_DIR", None)
        else:
            os.environ["TFLITE_TRAINING_DATA_DIR"] = old_env
        shutil.rmtree(data_dir, ignore_errors=True)


@pytest.fixture()
def workdir():
    root = Path(tempfile.mkdtemp(prefix="aioscout_boot_"))
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 1) Frameless window + quit
# ---------------------------------------------------------------------------


def test_direct_window_is_frameless_with_drag_region_and_quit_bridge():
    launcher = LAUNCHER.read_text(encoding="utf-8")
    assert "frameless=True" in launcher
    assert "easy_drag=False" in launcher
    assert "js_api=shell_api" in launcher
    assert "def quit_app" in launcher
    assert "controller.set_quit_handler(shell_api.quit_app)" in launcher
    assert "def enter_workspace_window" in launcher
    assert "def enter_launcher_window" in launcher
    assert "def window_drag_to" in launcher
    assert "controller.set_window_mode_handler" in launcher
    shell = SHELL.read_text(encoding="utf-8")
    # Native drag regions are deliberately gone: a select popup can swallow
    # mouseup and glue a borderless NSWindow to the cursor.
    assert "pywebview-drag-region" not in shell
    assert "quitApplication" in shell
    assert "window.pywebview.api.quit_app" in shell
    assert "/app/quit" in shell
    # No quit control in the workspace toolbar; quitting is the Launcher ×
    # or File → Quit, so the project page stays a project UI.
    assert "hw-quit" not in shell and 'id="btnQuitWindow"' not in shell
    for marker in ("enterWorkspaceWindow", "enterLauncherWindow", "/window/mode",
                   "pywebviewready", "(event.buttons & 1) === 0",
                   "launcherDragStrip", "AIoScoutWindowDrag",
                   "begin_window_drag", "window_drag_to"):
        assert marker in shell, f"shell is missing drag/window marker: {marker}"
    # Finder-style explorer + hidden-file setting are wired.
    for marker in ("/fs/search", "/fs/thumb", "fs-view-toggle", "data-fs-edit-path",
                   "data-fs-subsearch", "projectSettingsSearch", "search Subfolders"):
        assert marker.lower() in shell.lower(), f"shell is missing explorer marker: {marker}"


def test_quit_app_destroys_window_and_releases_controller(monkeypatch):
    import desktop_launcher

    destroyed = threading.Event()
    released = threading.Event()
    exited = threading.Event()

    class FakeWindow:
        def destroy(self):
            destroyed.set()

    class FakeController:
        def release_all_resources(self):
            released.set()

    monkeypatch.setattr(desktop_launcher, "_force_exit", lambda code=0: exited.set())
    api = desktop_launcher._ShellApi(FakeController())
    api.bind(FakeWindow())
    assert api.quit_app() is True
    assert destroyed.is_set()
    assert released.is_set()
    assert exited.wait(2.0), "quit_app must terminate the process after closing"


def test_window_mode_http_route(controller):
    modes: list[str] = []
    controller.set_window_mode_handler(modes.append)
    try:
        base = f"http://127.0.0.1:{controller._port}"
        status, result = _call(base, "/window/mode", {"mode": "workspace"})
        assert status == 200 and result.get("ok") == "1", result
        status, result = _call(base, "/window/mode", {"mode": "launcher"})
        assert status == 200 and result.get("ok") == "1", result
        status, _bad = _call(base, "/window/mode", {"mode": "fullscreen"})
        assert status == 400
        assert modes == ["workspace", "launcher"]
    finally:
        controller.set_window_mode_handler(None)


def test_shell_api_fills_screen_and_restores_compact_launcher(monkeypatch):
    import desktop_launcher

    class FakeWindow:
        def __init__(self):
            self.native = None
            self.x = 120
            self.y = 80
            self.moves = []
            self.resizes = []

        def move(self, x, y):
            self.moves.append((int(x), int(y)))

        def resize(self, w, h):
            self.resizes.append((int(w), int(h)))

        def maximize(self):
            raise RuntimeError("maximize is a no-op on borderless NSWindow")

    window = FakeWindow()
    api = desktop_launcher._ShellApi(None)
    api.bind(window)
    # Exercise the cross-platform fallback deterministically.
    monkeypatch.setattr(desktop_launcher.sys, "platform", "linux", raising=False)
    monkeypatch.setattr(api, "_visible_screen_rect", lambda: (0, 0, 1440, 900))
    # Workspace now uses the FULL screen frame (menu bar/Dock included).
    monkeypatch.setattr(api, "_full_screen_rect", lambda: (0, 0, 1440, 900))

    assert api.enter_workspace_window() is True
    assert (1440, 900) in window.resizes
    # visibleFrame is bottom-left; pywebview's move() expects a top-origin y.
    assert (0, api._pywebview_top_y(0, 900)) in window.moves
    assert api._window_mode == "workspace"

    assert api.enter_launcher_window() is True
    assert (1040, 680) in window.resizes
    assert window.moves[-1] == (200, api._pywebview_top_y(110, 680))
    assert api._window_mode == "launcher"

    # Custom drag only in Launcher mode; the second point is the delta.
    assert api.begin_window_drag() is True
    assert api.window_drag_to(25, -15) is True
    assert window.moves[-1] == (145, 65)

    assert api.enter_workspace_window() is True
    assert api.begin_window_drag() is False
    assert api.window_drag_to(10, 10) is False


def test_webcam_switch_restarts_worker_and_bumps_stream_generation(controller, workdir):
    base = f"http://127.0.0.1:{controller._port}"
    status, project = _call(
        base, "/project/new",
        {"type": "image", "folderName": "cam_switch", "parent": str(workdir), "classes": ["A", "B"]},
    )
    assert status == 200 and project.get("ok") == "1", project
    session = project["session"]
    calls: list[tuple] = []

    def fake_stop(session_id, source=None, **kwargs):
        calls.append(("stop", session_id, source, bool(kwargs.get("wait"))))

    def fake_ensure(session_id, source, **kwargs):
        calls.append(("ensure", session_id, source))

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(controller, "_stop_live", fake_stop)
        monkeypatch.setattr(controller, "_ensure_live", fake_ensure)
        controller._active_source[session] = "webcam"
        gen_before = int(controller._stream_gen)

        status, cfg = _call(
            base, "/live/config",
            {"session": session, "webcam_index": 1, "webcam_id": "cam-uid-1"},
        )
        assert status == 200 and cfg.get("ok") == "1", cfg
        assert cfg["webcam_index"] == "1"
        assert controller._configs[session].webcam_index == 1
        assert int(controller._stream_gen) > gen_before
        assert ("stop", session, "webcam", True) in calls
        assert ("ensure", session, "webcam") in calls

        calls.clear()
        gen_before = int(controller._stream_gen)
        status, active = _call(
            base, "/live/activate",
            {"session": session, "source": "webcam", "webcam_index": 2, "webcam_id": "cam-uid-2"},
        )
        assert status == 200 and active.get("ok") == "1", active
        assert active["webcam_index"] == "2"
        assert controller._configs[session].webcam_index == 2
        assert int(controller._stream_gen) > gen_before
        assert ("stop", session, "webcam", True) in calls
        assert ("ensure", session, "webcam") in calls

        # Selecting the SAME camera must not force a needless reopen.
        calls.clear()
        status, again = _call(
            base, "/live/activate",
            {"session": session, "source": "webcam", "webcam_index": 2, "webcam_id": "cam-uid-2"},
        )
        assert status == 200 and again.get("ok") == "1"
        assert not any(call[0] == "stop" for call in calls)
    finally:
        controller._active_source.pop(session, None)
        controller._configs.pop(session, None)
        monkeypatch.undo()


# ---------------------------------------------------------------------------
# 2) Cold start is blank
# ---------------------------------------------------------------------------


def test_shell_has_no_prototype_state():
    shell = SHELL.read_text(encoding="utf-8")
    assert "mockProjects" not in shell
    assert "seedMockBackups" not in shell
    assert "DEFAULT_CLASSES" not in shell
    assert "unlistedPlateSequence" not in shell
    # The fake A12/B34 whitelist fallback and its classes are gone.
    assert "return plates.length ? plates :" not in shell
    assert "projects: mockProjects" not in shell


def test_blank_projects_start_with_zero_classes_and_no_plates(controller):
    base = f"http://127.0.0.1:{controller._port}"
    root = Path(tempfile.mkdtemp(prefix="aioscout_blank_"))
    try:
        status, new = _call(
            base,
            "/project/new",
            {"type": "image", "folderName": "blank_img", "parent": str(root), "classes": []},
        )
        assert status == 200 and new.get("ok") == "1", new
        assert new["project"]["classes"] == []
        status, state = _call(base, f"/project/state?session={new['session']}")
        assert status == 200 and state["classes"] == []
        assert state["counts"] == {}

        # Reopening the blank archive must stay blank (no template classes).
        controller._configs.pop(new["session"], None)
        status, bound = _call(base, "/project/bind", {"path": new["path"], "folder": new.get("folder") or ""})
        assert status == 200 and bound.get("ok") == "1", bound
        assert bound["state"]["classes"] == []
        assert bound["state"]["counts"] == {}

        status, sign = _call(
            base,
            "/project/new",
            {"type": "car", "folderName": "blank_sign", "parent": str(root), "classes": []},
        )
        assert status == 200 and sign.get("ok") == "1", sign
        status, sign_state = _call(base, f"/project/state?session={sign['session']}")
        assert status == 200
        assert sign_state["classes"] == []
        assert sign_state["counts"] == {}
        assert sign_state.get("sign_sequences") in (None, [])
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 3) File browser before any session
# ---------------------------------------------------------------------------


def test_fs_routes_work_without_a_project_session(controller, workdir):
    from record_controller import RecordController

    base = f"http://127.0.0.1:{controller._port}"
    assert RecordController()._configs == {}, "launch must not auto-mount a template workspace"

    status, roots = _call(base, "/fs/roots")
    assert status == 200 and roots.get("ok") == "1", roots
    assert roots.get("home")
    assert any(Path(root["path"]).exists() for root in roots.get("roots", []))
    names = {root["name"] for root in roots["roots"]}
    assert "Home" in names

    status, listing = _call(base, f"/fs/list?path={urllib.parse.quote(roots['home'])}")
    assert status == 200 and listing.get("ok") == "1", listing
    assert isinstance(listing.get("entries"), list)

    # Missing default folders (fresh install) answer 200 + empty, not 404.
    missing = workdir / "not_created_yet"
    status, missing_listing = _call(
        base, f"/fs/list?path={urllib.parse.quote(str(missing))}"
    )
    assert status == 200
    assert missing_listing.get("ok") == "1"
    assert missing_listing.get("missing") == "1"
    assert missing_listing.get("entries") == []

    target = workdir / "picked_folder"
    status, made = _call(base, "/fs/mkdir", {"path": str(target)})
    assert status == 200 and made.get("ok") == "1", made
    assert target.is_dir()
    status, listing = _call(base, f"/fs/list?path={urllib.parse.quote(str(workdir))}")
    assert any(entry["name"] == "picked_folder" for entry in listing["entries"])

    # OPEN can select a project FOLDER: the listing carries its tmproj manifest.
    status, project = _call(
        base, "/project/new",
        {"type": "image", "folderName": "open_by_folder", "parent": str(workdir), "classes": []},
    )
    assert status == 200 and project.get("ok") == "1"
    status, listing = _call(base, f"/fs/list?path={urllib.parse.quote(str(workdir))}")
    folder_entry = next(entry for entry in listing["entries"] if entry["name"] == "open_by_folder")
    assert folder_entry.get("project_type") == "image"
    assert folder_entry.get("manifest", {}).get("project_type") == "image"
    assert folder_entry.get("project_file", "").endswith(".tmproj")


def test_fs_hidden_filter_search_and_settings(controller, workdir):
    base = f"http://127.0.0.1:{controller._port}"
    (workdir / ".cache_dir").mkdir()
    (workdir / ".hidden.txt").write_text("secret", encoding="utf-8")
    (workdir / "visible_dir").mkdir()
    (workdir / "nested" / "deep").mkdir(parents=True)
    (workdir / "nested" / "deep" / "deep_target.txt").write_text("deep", encoding="utf-8")
    (workdir / "nested" / "deep" / ".hidden_target.txt").write_text("deep", encoding="utf-8")
    from PIL import Image

    Image.new("RGB", (48, 32), (10, 20, 30)).save(workdir / "photo.png")
    quoted = urllib.parse.quote(str(workdir))

    status, listing = _call(base, f"/fs/list?path={quoted}")
    names = {entry["name"] for entry in listing["entries"]}
    assert status == 200 and "visible_dir" in names and "nested" in names
    assert ".cache_dir" not in names and ".hidden.txt" not in names

    status, shown = _call(base, f"/fs/list?path={quoted}&show_hidden=1")
    shown_names = {entry["name"] for entry in shown["entries"]}
    assert ".cache_dir" in shown_names and ".hidden.txt" in shown_names

    status, search = _call(base, f"/fs/search?path={quoted}&q=deep_target")
    assert status == 200 and search.get("ok") == "1", search
    assert any(entry["name"] == "deep_target.txt" for entry in search["results"])
    status, hidden_search = _call(base, f"/fs/search?path={quoted}&q=hidden_target")
    assert hidden_search.get("ok") == "1"
    assert not hidden_search["results"]
    status, hidden_search_on = _call(
        base, f"/fs/search?path={quoted}&q=hidden_target&show_hidden=1"
    )
    assert any(entry["name"] == ".hidden_target.txt" for entry in hidden_search_on["results"])

    # Lightweight image preview for Grid tiles.
    thumb_url = base + "/fs/thumb?path=" + urllib.parse.quote(str(workdir / "photo.png"))
    with urllib.request.urlopen(thumb_url, timeout=20) as response:
        assert response.status == 200
        assert response.headers.get("Content-Type", "").startswith("image/")
        assert response.read(8) == b"\x89PNG\r\n\x1a\n"

    status, roots = _call(base, "/fs/roots")
    root_names = {root["name"] for root in roots["roots"]}
    assert {"Home", "Desktop", "Documents", "Downloads"}.issubset(root_names)

    status, settings = _call(base, "/settings/global")
    assert settings["settings"]["show_hidden_files"] is False
    status, saved = _call(base, "/settings/global", {"show_hidden_files": True})
    assert status == 200 and saved["settings"]["show_hidden_files"] is True
    status, settings = _call(base, "/settings/global")
    assert settings["settings"]["show_hidden_files"] is True
    _call(base, "/settings/global", {"show_hidden_files": False})


# ---------------------------------------------------------------------------
# Playwright: cold boot NEW / OPEN / Browse / mkdir / blank project
# ---------------------------------------------------------------------------


def test_explorer_hidden_files_views_search_and_keyboard(controller):
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    base = f"http://127.0.0.1:{controller._port}"
    tmp = Path(tempfile.mkdtemp(prefix="aioscout_explorer_"))
    try:
        (tmp / ".cache_dir").mkdir()
        (tmp / ".hidden.txt").write_text("secret", encoding="utf-8")
        (tmp / "alpha_dir").mkdir()
        (tmp / "nested" / "project_deep").mkdir(parents=True)
        (tmp / "visible.txt").write_text("visible", encoding="utf-8")
        status, project = _call(
            base, "/project/new",
            {"type": "image", "folderName": "project_alpha", "parent": str(tmp), "classes": []},
        )
        assert status == 200 and project.get("ok") == "1"
        shutil.copy2(project["path"], tmp / "standalone_project.tmproj")

        manager = sync_playwright().start()
        try:
            browser = manager.chromium.launch(headless=True)
        except PlaywrightError as exc:  # pragma: no cover - env dependent
            manager.stop()
            pytest.skip(f"Chromium unavailable: {exc}")
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        _suppress_startup_tour(page)
        errors: list[str] = []
        requests: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "console",
            lambda m: errors.append("C:" + m.text)
            if m.type == "error" and "Failed to load resource" not in m.text
            else None,
        )
        page.on("request", lambda r: requests.append(r.url) if "/fs/" in r.url else None)
        page.route(
            "**/projects/recent**",
            lambda route: route.fulfill(
                status=200, content_type="application/json",
                body=json.dumps({"ok": "1", "projects": []}),
            ),
        )
        page.goto(base, wait_until="load")
        page.wait_for_timeout(1200)

        # Flush edge-to-edge launcher + drag region.
        box = page.evaluate(
            """() => {
              const lv = document.querySelector('.launcher-view');
              const r = lv.getBoundingClientRect();
              const cs = getComputedStyle(lv);
              const body = getComputedStyle(document.body);
              return {w:r.width,h:r.height,iw:innerWidth,ih:innerHeight,
                      pad:cs.padding,margin:body.margin,
                      drag:!!document.getElementById('launcherDragStrip') && !!window.AIoScoutWindowDrag};
            }"""
        )
        assert abs(box["w"] - box["iw"]) <= 1 and abs(box["h"] - box["ih"]) <= 1
        assert box["pad"] == "0px" and box["margin"] == "0px"
        assert box["drag"] is True

        page.locator("#btnOpen").click()
        page.wait_for_timeout(1000)
        page.locator(".fs-crumb-edit").click()
        page.locator("#fsPathInput").fill(str(tmp))
        page.locator("#fsPathInput").press("Enter")
        page.wait_for_timeout(900)

        entry_names = page.locator("#fsRows [data-fs-path]").evaluate_all(
            "els => els.map(e => e.getAttribute('data-fs-path'))"
        )
        assert any(name.endswith("alpha_dir") for name in entry_names)
        assert not any(name.endswith(".cache_dir") for name in entry_names)

        # List: folders first, filled folder icon vs outlined file icon.
        assert page.locator("#fsRows .fs-row").count() >= 3
        first_row = page.locator("#fsRows .fs-row").first
        assert first_row.locator(".fs-icon.folder").count() == 1
        assert page.locator("#fsRows .fs-project-flag, #fsRows .fs-badge.project").count() >= 1
        file_row = page.locator("#fsRows .fs-row").filter(has_text="standalone_project.tmproj").first
        assert file_row.count() == 1
        assert file_row.locator(".fs-icon.folder").count() == 0

        # Grid + Compact render the same entries with unmistakable icons.
        page.locator('[data-fs-view="grid"]').click()
        page.wait_for_timeout(300)
        assert page.locator("#fsRows .fs-grid .fs-tile").count() >= 3
        assert page.locator("#fsRows .fs-tile .fs-icon.folder").count() >= 1
        assert page.locator("#fsRows .fs-tile .fs-project-flag").count() >= 1
        file_tile = page.locator("#fsRows .fs-tile").filter(has_text="standalone_project.tmproj").first
        assert file_tile.count() == 1 and file_tile.locator(".fs-icon.folder").count() == 0
        assert page.evaluate("() => localStorage.getItem('aioscout.fs.view')") == "grid"
        page.locator('[data-fs-view="compact"]').click()
        page.wait_for_timeout(300)
        assert page.locator("#fsRows .fs-compact-row").count() >= 3
        page.locator('[data-fs-view="list"]').click()
        page.wait_for_timeout(300)

        # Breadcrumb click navigates; empty crumb space opens the path editor.
        current = page.locator(".fs-crumb.is-current").inner_text()
        assert current == tmp.name
        crumbs = page.locator(".fs-crumb")
        crumbs.nth(crumbs.count() - 2).click()
        page.wait_for_timeout(600)
        assert page.locator(".fs-crumb.is-current").inner_text() != tmp.name
        page.locator(".fs-crumb-edit").click()
        page.locator("#fsPathInput").fill(str(tmp))
        page.locator("#fsPathInput").press("Enter")
        page.wait_for_timeout(700)

        # Instant fuzzy filter highlights matched characters.
        page.locator("#fsSearch").fill("alp")
        page.wait_for_timeout(300)
        assert page.locator("#fsRows .fs-hl").count() >= 1
        assert page.locator("#fsRows").inner_text().lower().find("alpha_dir") >= 0
        page.locator("#fsSearch").fill("")
        page.wait_for_timeout(250)

        # Recursive search reaches nested folders and reports timing.
        page.locator('[data-fs-subsearch="1"]').click()
        page.locator("#fsSearch").fill("project")
        page.wait_for_function(
            "() => /\\d+ ms/.test((document.getElementById('fsSearchStatus')||{}).textContent || '')",
            timeout=15000,
        )
        assert any("/fs/search" in url for url in requests)
        assert page.locator("#fsRows").inner_text().lower().find("project_deep") >= 0
        page.locator("#fsSearch").fill("")
        page.wait_for_timeout(300)
        page.locator('[data-fs-subsearch="1"]').click()
        page.wait_for_timeout(300)

        # Cmd/Ctrl+F, Arrow navigation, Enter to open, Backspace to go up.
        page.keyboard.press("Meta+f")
        page.wait_for_timeout(150)
        assert page.evaluate("() => document.activeElement && document.activeElement.id") == "fsSearch"
        page.keyboard.press("ArrowDown")
        page.wait_for_timeout(200)
        assert page.locator("#fsRows .is-selected").count() >= 1
        before_path = page.locator(".fs-crumb.is-current").inner_text()
        page.keyboard.press("Enter")
        page.wait_for_timeout(700)
        assert page.locator(".fs-crumb.is-current").inner_text() != before_path
        page.keyboard.press("Backspace")
        page.wait_for_timeout(700)
        assert page.locator(".fs-crumb.is-current").inner_text() == before_path

        # "Show Hidden Files & Folders" is a developer-only row and is no
        # longer rendered in Global Settings.  The preference it wrote is
        # still persisted through /settings/global, so the explorer contract
        # is verified through the backend and a reload.
        page.locator('[data-fs-cancel="1"]').click()
        page.wait_for_timeout(300)
        status, settings = _call(base, "/settings/global", {"show_hidden_files": True})
        assert status == 200 and settings["settings"]["show_hidden_files"] is True
        page.reload(wait_until="load")
        page.wait_for_timeout(800)

        page.locator("#btnOpen").click()
        page.wait_for_timeout(900)
        page.locator(".fs-crumb-edit").click()
        page.locator("#fsPathInput").fill(str(tmp))
        page.locator("#fsPathInput").press("Enter")
        page.wait_for_timeout(900)
        names_after = page.locator("#fsRows [data-fs-path]").evaluate_all(
            "els => els.map(e => e.getAttribute('data-fs-path'))"
        )
        assert any(name.endswith(".cache_dir") for name in names_after)
        # Restore the shared profile so later tests see the default.
        _call(base, "/settings/global", {"show_hidden_files": False})
        page.locator('[data-fs-cancel="1"]').click()
        assert errors[:3] == []
        browser.close()
    finally:
        try:
            manager.stop()
        except Exception:
            pass
        shutil.rmtree(tmp, ignore_errors=True)


def test_webcam_selector_reconnects_and_drag_guards(controller):
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    base = f"http://127.0.0.1:{controller._port}"
    tmp = Path(tempfile.mkdtemp(prefix="aioscout_cam_"))
    created = None
    try:
        status, new = _call(
            base, "/project/new",
            {"type": "image", "folderName": "cam_project", "parent": str(tmp), "classes": ["A", "B"]},
        )
        assert status == 200 and new.get("ok") == "1", new
        created = Path(new["path"]).parent
        entry = dict(new["project"])

        modes: list[str] = []
        controller.set_window_mode_handler(modes.append)
        manager = sync_playwright().start()
        try:
            browser = manager.chromium.launch(headless=True)
        except PlaywrightError as exc:  # pragma: no cover - env dependent
            manager.stop()
            pytest.skip(f"Chromium unavailable: {exc}")
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        _suppress_startup_tour(page)
        requests: list[tuple[str, str]] = []
        errors: list[str] = []
        page.on(
            "request",
            lambda r: requests.append((r.url, r.post_data or ""))
            if "/live/" in r.url
            else None,
        )
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "console",
            lambda m: errors.append("C:" + m.text)
            if m.type == "error" and "Failed to load resource" not in m.text
            else None,
        )
        tiny_png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        )
        page.route(
            "**/projects/recent**",
            lambda route: route.fulfill(
                status=200, content_type="application/json",
                body=json.dumps({"ok": "1", "projects": [entry]}),
            ),
        )
        page.route(
            "**/webcam/options",
            lambda route: route.fulfill(
                status=200, content_type="application/json",
                body=json.dumps({"ok": "1", "options": [
                    {"index": 0, "label": "Cam A", "unique_id": "uid-a"},
                    {"index": 1, "label": "Cam B", "unique_id": "uid-b"},
                ]}),
            ),
        )

        def _live_config(route):
            body = json.loads(route.request.post_data or "{}")
            idx = int(body.get("webcam_index") or 0)
            route.fulfill(
                status=200, content_type="application/json",
                body=json.dumps({
                    "ok": "1", "webcam_index": str(idx),
                    "webcam_id": str(body.get("webcam_id") or ""),
                    "img_size": "160", "project_type": "image",
                    "serial_port": "", "serial_baud": "115200",
                    "serial_sync": "AA 55 AA", "serial_frame_side": "96",
                    "serial_channels": "3", "fps": "8.0",
                }),
            )

        page.route("**/live/config", _live_config)
        page.route(
            "**/live/activate",
            lambda route: route.fulfill(status=200, content_type="application/json", body='{"ok":"1"}'),
        )
        page.route(
            "**/live/mjpeg*",
            lambda route: route.fulfill(status=200, content_type="image/png", body=tiny_png),
        )

        page.goto(base, wait_until="load")
        page.wait_for_timeout(1000)

        # Launcher-only custom drag; a swallowed mouseup/buttons=0 cancels.
        page.evaluate(
            """() => {
              window.pywebview = {api: {
                begin_window_drag: () => { window.__dragBegins = (window.__dragBegins || 0) + 1; return true; },
                window_drag_to: () => true
              }};
            }"""
        )
        page.locator("#launcherDragStrip").dispatch_event(
            "mousedown", {"button": 0, "buttons": 1}
        )
        assert page.evaluate("() => window.AIoScoutWindowDrag.active") is True
        page.evaluate(
            "() => document.dispatchEvent(new MouseEvent('mousemove', {bubbles:true, button:0, buttons:0}))"
        )
        assert page.evaluate("() => window.AIoScoutWindowDrag.active") is False
        page.locator("#launcherDragStrip").dispatch_event(
            "mousedown", {"button": 0, "buttons": 1}
        )
        assert page.evaluate("() => window.AIoScoutWindowDrag.active") is True
        page.evaluate("() => document.dispatchEvent(new Event('change', {bubbles:true}))")
        assert page.evaluate("() => window.AIoScoutWindowDrag.active") is False
        page.locator("#btnNew").dispatch_event("mousedown", {"button": 0, "buttons": 1})
        assert page.evaluate("() => window.AIoScoutWindowDrag.active") is False

        # Open via Recent -> workspace mode via the HTTP fallback.
        page.locator("#recentRows .recent-row").filter(has_text=entry["name"]).first.click()
        page.wait_for_function(
            "() => !document.getElementById('workspaceView').hidden",
            timeout=20000,
        )
        page.wait_for_timeout(500)
        assert "workspace" in modes

        # Workspace never drags - neither the strip nor the webcam select.
        page.locator("#launcherDragStrip").dispatch_event(
            "mousedown", {"button": 0, "buttons": 1}
        )
        assert page.evaluate("() => window.AIoScoutWindowDrag.active") is False
        page.locator("#toolbarWebcamSelect").dispatch_event(
            "mousedown", {"button": 0, "buttons": 1}
        )
        assert page.evaluate("() => window.AIoScoutWindowDrag.active") is False

        # Camera switch: abort old MJPEG, persist, activate, reconnect with
        # the new index and a cache-buster.
        page.wait_for_selector("#liveStageImg", timeout=15000)
        page.evaluate("() => { window.__oldLive = document.getElementById('liveStageImg'); }")
        page.select_option("#toolbarWebcamSelect", "1")
        page.wait_for_timeout(1200)
        config_bodies = [body for url, body in requests if "/live/config" in url]
        activate_bodies = [body for url, body in requests if "/live/activate" in url]
        assert any('"webcam_index":1' in body for body in config_bodies)
        assert any('"webcam_index":1' in body for body in activate_bodies)
        new_src = page.evaluate(
            "() => { const i = document.getElementById('liveStageImg'); return i ? i.getAttribute('src') : ''; }"
        )
        assert "cam=1" in new_src and "t=" in new_src
        # The reconnected socket actually delivers a frame to the new <img>.
        page.wait_for_function(
            "() => { const i = document.getElementById('liveStageImg'); return !!i && i.naturalWidth > 0; }",
            timeout=10000,
        )
        old_live = page.evaluate(
            """() => window.__oldLive ? {
              src: window.__oldLive.getAttribute('src') || '',
              connected: window.__oldLive.isConnected
            } : null"""
        )
        # abortLiveStage detaches the old <img> and swaps in a 1x1 GIF; it
        # must never keep an MJPEG URL alive.
        assert old_live is None or not old_live["connected"]
        assert not (old_live and "/live/mjpeg" in old_live["src"])

        # Back to Launcher restores the compact frame through the same route.
        page.locator("#btnReturnHome").click()
        page.wait_for_timeout(600)
        assert "launcher" in modes
        assert errors[:3] == []
        browser.close()
    finally:
        try:
            manager.stop()
        except Exception:
            pass
        controller.set_window_mode_handler(None)
        if created and created.exists():
            shutil.rmtree(created, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)


def test_cold_boot_new_open_and_file_browser(controller):
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    base = f"http://127.0.0.1:{controller._port}"
    tmp = Path(tempfile.mkdtemp(prefix="aioscout_boot_ui_"))
    modes: list[str] = []
    controller.set_window_mode_handler(modes.append)
    try:
        manager = sync_playwright().start()
        try:
            browser = manager.chromium.launch(headless=True)
        except PlaywrightError as exc:  # pragma: no cover - env dependent
            manager.stop()
            pytest.skip(f"Chromium unavailable: {exc}")
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        _suppress_startup_tour(page)
        errors: list[str] = []
        requests: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "console",
            lambda m: errors.append("C:" + m.text)
            if m.type == "error" and "Failed to load resource" not in m.text
            else None,
        )
        page.on("request", lambda r: requests.append(r.url) if "/fs/" in r.url else None)
        page.route(
            "**/projects/recent**",
            lambda route: route.fulfill(
                status=200, content_type="application/json",
                body=json.dumps({"ok": "1", "projects": []}),
            ),
        )
        page.goto(base, wait_until="load")
        page.wait_for_timeout(1200)

        # Cold launcher: no leftover template rows.
        assert page.locator("#recentRows .recent-row").count() == 0
        assert "NO .TMPROJ FILES YET" in page.locator("#recentRows").inner_text()
        assert "campus_gate" not in page.locator("#recentList").inner_text()

        # OPEN opens the IN-APP explorer (not a native dialog) and loads roots.
        page.locator("#btnOpen").click()
        page.wait_for_timeout(1200)
        assert not page.locator("#fsBrowserModal").is_hidden()
        crumb_path = page.locator(".fs-crumb.is-current").inner_text()
        assert not crumb_path.startswith("/Users/stem")
        assert page.locator(".fs-crumbs").count() == 1
        assert page.locator(".fs-side-item").count() >= 1
        assert any("/fs/roots" in url for url in requests)
        assert any("/fs/list" in url for url in requests)
        page.locator('[data-fs-cancel="1"]').click()
        page.wait_for_timeout(300)

        # NEW -> Image -> Browse… -> navigate, mkdir, select folder.
        page.locator("#btnNew").click()
        page.wait_for_timeout(400)
        page.locator('[data-type-action="start"][data-type="image"]').click()
        page.wait_for_timeout(500)
        page.locator("#btnBrowseProjectParent").click()
        page.wait_for_timeout(1200)
        assert not page.locator("#fsBrowserModal").is_hidden()
        page.locator(".fs-crumb-edit").click()
        page.locator("#fsPathInput").fill(str(tmp))
        page.locator("#fsPathInput").press("Enter")
        page.wait_for_timeout(900)
        page.locator('[data-fs-newfolder="1"]').click()
        page.wait_for_timeout(250)
        page.locator("#fsNewFolderName").fill("cold_parent")
        page.locator('[data-fs-create-folder="1"]').click()
        page.wait_for_timeout(1000)
        assert any("/fs/mkdir" in url for url in requests)
        row = page.locator("[data-fs-path]").filter(has_text="cold_parent").first
        row.wait_for(state="visible", timeout=10000)
        row.dblclick()
        page.wait_for_timeout(700)
        assert page.locator(".fs-crumb.is-current").inner_text() == "cold_parent"
        page.locator("#fsPrimary").click()
        page.wait_for_timeout(500)
        assert "cold_parent" in page.locator("#createProjectParent").input_value()

        page.locator("#createProjectName").fill("cold_blank")
        page.locator('[data-modal-action="1"]').click()
        page.wait_for_timeout(3500)
        assert not page.locator("#workspaceView").is_hidden()
        assert page.locator("#classBoard .class-card").count() == 0
        assert "0 Classes" in page.locator("#navCollectSub").inner_text()
        assert "Stop sign" not in page.locator("#classBoard").inner_text()
        assert "workspace" in modes

        folder = tmp / "cold_parent" / "cold_blank"
        dataset = folder / "dataset"
        assert folder.is_dir()
        class_dirs = [p for p in dataset.iterdir() if p.is_dir()] if dataset.exists() else []
        assert class_dirs == []
        page.locator("#btnReturnHome").click()
        page.wait_for_timeout(600)
        assert "launcher" in modes
        assert errors[:3] == []

        browser.close()
    finally:
        try:
            manager.stop()
        except Exception:
            pass
        controller.set_window_mode_handler(None)
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Cocoa window: fullscreen coverage, resize grips, square corners
# ---------------------------------------------------------------------------


@pytest.mark.skipif(__import__("sys").platform != "darwin", reason="Cocoa-only")
def test_launcher_borderless_and_workspace_native_fullscreen(monkeypatch):
    import desktop_launcher
    from AppKit import (
        NSWindowCollectionBehaviorFullScreenPrimary,
        NSWindowStyleMaskClosable,
        NSWindowStyleMaskFullScreen,
        NSWindowStyleMaskFullSizeContentView,
        NSWindowStyleMaskMiniaturizable,
        NSWindowStyleMaskResizable,
        NSWindowStyleMaskTitled,
    )

    logs: list[str] = []
    monkeypatch.setattr(desktop_launcher, "_dispatch_ui", lambda cb: (cb(), True)[1])
    monkeypatch.setattr(desktop_launcher.sys, "platform", "darwin", raising=False)
    monkeypatch.setattr(desktop_launcher, "_direct_log", lambda msg: logs.append(str(msg)))
    monkeypatch.setattr(
        desktop_launcher._ShellApi,
        "_visible_screen_rect",
        lambda self: (0, 0, 1440, 900),
    )
    # Hermetic: the Half-Screen Start Page regardless of the user's real
    # Global Settings startPage value.
    monkeypatch.setattr(desktop_launcher._ShellApi, "_start_page_fullscreen", lambda self: False)

    class Layer:
        def __init__(self):
            self.corner = None
            self.masks = None

        def setCornerRadius_(self, value):
            self.corner = value

        def setMasksToBounds_(self, value):
            self.masks = value

    layer = Layer()

    class View:
        def setWantsLayer_(self, value):
            pass

        def layer(self):
            return layer

    class Button:
        def __init__(self):
            self.hidden = True
            self.enabled = False

        def setHidden_(self, value):
            self.hidden = bool(value)

        def setEnabled_(self, value):
            self.enabled = bool(value)

        def isHidden(self):
            return self.hidden

        def isEnabled(self):
            return self.enabled

    class Native:
        def __init__(self):
            self.mask = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable
            self.buttons = [Button() for _ in range(3)]
            self.toggles = 0
            self.collection = None
            self.opaque = False
            self.frames = []

        def styleMask(self):
            return self.mask

        def setStyleMask_(self, mask):
            self.mask = int(mask)

        def setCollectionBehavior_(self, value):
            self.collection = value

        def setOpaque_(self, value):
            self.opaque = bool(value)

        def standardWindowButton_(self, index):
            return self.buttons[index]

        def contentView(self):
            return View()

        def layer(self):
            return layer

        def setTitleVisibility_(self, value):
            pass

        def setTitlebarAppearsTransparent_(self, value):
            pass

        def toggleFullScreen_(self, _):
            self.toggles += 1
            self.mask ^= NSWindowStyleMaskFullScreen

        def makeKeyAndOrderFront_(self, _):
            pass

        def frame(self):
            from AppKit import NSMakeRect

            return NSMakeRect(100, 100, 1040, 680)

        def setFrame_display_(self, rect, flag):
            self.frames.append(
                (int(rect.origin.x), int(rect.origin.y), int(rect.size.width), int(rect.size.height))
            )

    class FakeWindow:
        def __init__(self):
            self.native = Native()

        def restore(self):
            pass

        def resize(self, width, height):
            pass

        def move(self, x, y):
            pass

    window = FakeWindow()
    api = desktop_launcher._ShellApi(None)
    api.bind(window)

    # Startup/Launcher: PURE Borderless (0), opaque, zero-radius layer.
    assert api._configure_native_window(window) is True
    assert window.native.mask == 0
    assert window.native.opaque is True
    assert layer.corner == 0.0 and layer.masks is True
    assert any("styleMask=0, fullscreen=False" in m for m in logs)

    # Workspace: Titled|Closable|Miniaturizable|Resizable (FullSizeContentView
    # CLEARED so the content sits below the titlebar, never under the traffic
    # lights), traffic lights visible+enabled, native fullscreen toggle on the
    # same main-thread turn.
    assert api.enter_workspace_window() is True
    for bit in (
        NSWindowStyleMaskTitled,
        NSWindowStyleMaskClosable,
        NSWindowStyleMaskMiniaturizable,
        NSWindowStyleMaskResizable,
    ):
        assert window.native.mask & bit
    assert not (window.native.mask & NSWindowStyleMaskFullSizeContentView)
    assert window.native.collection == NSWindowCollectionBehaviorFullScreenPrimary
    assert window.native.toggles == 1
    assert all((not b.hidden and b.enabled) for b in window.native.buttons)

    # Async windowDidEnterFullScreen_ proof.
    api.on_window_entered_fullscreen()
    assert any(
        "NSWindowStyleMaskFullScreen=True" in m
        and "presentationOptions=" in m
        and "closeButtonEnabled=True" in m
        for m in logs
    )

    # Green-button exit INSIDE the workspace: keep the titled window and all
    # three traffic lights so the user can re-enter fullscreen.
    window.native.mask &= ~NSWindowStyleMaskFullScreen
    api.on_window_restored()
    assert api._window_mode == "workspace"
    for bit in (
        NSWindowStyleMaskTitled,
        NSWindowStyleMaskClosable,
        NSWindowStyleMaskMiniaturizable,
        NSWindowStyleMaskResizable,
    ):
        assert window.native.mask & bit
    assert window.native.collection == NSWindowCollectionBehaviorFullScreenPrimary
    assert all((not b.hidden and b.enabled) for b in window.native.buttons)

    # ONLY an explicit Launcher return strips to pure Borderless.
    assert api.enter_launcher_window() is True
    assert window.native.mask == 0
    assert window.native.opaque is True
    assert layer.corner == 0.0 and layer.masks is True


@pytest.mark.skipif(__import__("sys").platform != "darwin", reason="Cocoa-only")
def test_window_resize_grips_clamp_to_min_size(monkeypatch):
    import desktop_launcher
    from AppKit import NSMakeRect

    monkeypatch.setattr(desktop_launcher, "_dispatch_ui", lambda cb: (cb(), True)[1])
    monkeypatch.setattr(desktop_launcher.sys, "platform", "darwin", raising=False)

    class FakeNative:
        def __init__(self):
            self.rect = (100, 100, 1040, 680)
            self.frames = []

        def frame(self):
            return NSMakeRect(*self.rect)

        def setFrame_display_(self, rect, flag):
            self.frames.append(
                (int(rect.origin.x), int(rect.origin.y), int(rect.size.width), int(rect.size.height))
            )

    class FakeWindow:
        def __init__(self):
            self.native = FakeNative()

    window = FakeWindow()
    api = desktop_launcher._ShellApi(None)
    api.bind(window)

    assert api.begin_window_resize("se") is True
    assert api.window_resize_to(200, 100) is True
    assert window.native.frames[-1] == (100, 0, 1240, 780)

    assert api.begin_window_resize("se") is True
    assert api.window_resize_to(-500, -500) is True
    assert window.native.frames[-1] == (100, 140, 960, 640)


@pytest.mark.skipif(__import__("sys").platform != "darwin", reason="Cocoa-only")
def test_configure_native_window_forces_pure_borderless_square_corners(monkeypatch):
    import desktop_launcher
    from AppKit import NSWindowStyleMaskClosable, NSWindowStyleMaskTitled

    monkeypatch.setattr(desktop_launcher, "_dispatch_ui", lambda cb: (cb(), True)[1])
    monkeypatch.setattr(desktop_launcher.sys, "platform", "darwin", raising=False)
    monkeypatch.setattr(desktop_launcher._ShellApi, "_start_page_fullscreen", lambda self: False)

    class Layer:
        def __init__(self):
            self.corner = None
            self.masks = None

        def setCornerRadius_(self, value):
            self.corner = value

        def setMasksToBounds_(self, value):
            self.masks = value

    layer = Layer()

    class View:
        def setWantsLayer_(self, value):
            pass

        def setClipsToBounds_(self, value):
            pass

        def layer(self):
            return layer

    class Native:
        def __init__(self):
            self.mask = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable
            self.opaque = False
            self.shadow = False

        def styleMask(self):
            return self.mask

        def setStyleMask_(self, mask):
            self.mask = int(mask)

        def setOpaque_(self, value):
            self.opaque = bool(value)

        def setHasShadow_(self, value):
            self.shadow = bool(value)

        def standardWindowButton_(self, index):
            return None

        def contentView(self):
            return View()

        def layer(self):
            return layer

    class FakeWindow:
        def __init__(self):
            self.native = Native()

    window = FakeWindow()
    api = desktop_launcher._ShellApi(None)
    api.bind(window)

    assert api._configure_native_window(window) is True
    # macOS 11+ WindowServer rounds ANY titled non-fullscreen window; the
    # Launcher must be pure Borderless (0).
    assert window.native.mask == 0
    assert window.native.opaque is True
    assert window.native.shadow is True
    assert layer.corner == 0.0
    assert layer.masks is True
