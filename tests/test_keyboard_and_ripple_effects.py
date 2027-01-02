"""Keyboard workflows and cross-stage ripple effects for AIoScout_UI_Shell.

These are end-to-end browser tests, not synthetic DOM assertions.  They boot
the real shell, create a project, seed samples through the real Collect Space
hold, and then drive Edit with the keyboard exactly as a user would.

Covered:
  * 02 EDIT arrows move the selected SAMPLE (including 2-D row jumps), never
    the class; [ ] / Alt+Arrow / PageUp-Down own class navigation.
  * Delete / Backspace / K / D delete and auto-advance.
  * Space toggles multi-select; Cmd/Ctrl+A selects all; Escape clears.
  * Typing in an input, an open #fsBrowserModal, or another modal suppresses
    single-key shortcuts.
  * A focused range slider does not hijack the next arrow.
  * Saving in 02 EDIT leaves the immutable raw /sample_image URL untouched
    (only the processed preview changes).
  * Leaving 02 EDIT with unsaved preprocessing prompts before changing stages.
  * Collect Space hold captures; ArrowUp/Down switch the active class.
  * desktop_launcher's workspace window uses maximize/restore (not native
    fullscreen), and record_controller versions /sample_image URLs.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

SHELL = ROOT.parent / "AIoScout_UI_Shell.html"
IS_MAC = sys.platform == "darwin"
MOD = "Meta" if IS_MAC else "Control"

pytestmark = pytest.mark.skipif(
    not SHELL.exists(), reason="AIoScout_UI_Shell.html is not available"
)

playwright_api = pytest.importorskip("playwright.sync_api")
sync_playwright = playwright_api.sync_playwright


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            yield browser
        finally:
            browser.close()


@pytest.fixture()
def page(browser):
    page = browser.new_page(viewport={"width": 1100, "height": 850})
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(SHELL.resolve().as_uri() + "?test=1")
    page.wait_for_timeout(350)
    yield page
    assert not errors, errors
    page.close()


def _create_image_project(page, name: str) -> None:
    page.click("#btnNew")
    page.click('[data-type-action="start"][data-type="image"]')
    page.wait_for_selector(".modal")
    page.fill("#createProjectName", name)
    page.click(".modal-footer .btn-primary")
    page.wait_for_selector("#workspaceView:not([hidden])")
    page.wait_for_timeout(350)


def _seed_classes_and_samples(page, *, classes: int = 2, hold_ms: int = 6000) -> None:
    """Add classes and create samples using the real Collect Space hold."""
    for _ in range(classes):
        page.click("#btnAddClass")
        page.wait_for_timeout(220)
    page.locator("#classBoard .class-card").first.click()
    page.wait_for_timeout(200)
    page.keyboard.down("Space")
    page.wait_for_timeout(hold_ms)
    page.keyboard.up("Space")
    page.wait_for_timeout(500)


def _open_edit(page) -> None:
    page.evaluate('document.querySelector(\'.page-tab[data-page="edit"]\').click()')
    page.wait_for_selector("#editGallery .ed-gallery-item")
    page.wait_for_timeout(350)


def _edit_state(page) -> dict:
    return page.evaluate(
        """() => {
          const current = document.querySelector('#editGallery .ed-gallery-item.is-current');
          return {
            className: (document.querySelector('#edClassName') || {}).textContent || '',
            index: current ? Number(current.dataset.galleryItem) : -1,
            total: document.querySelectorAll('#editGallery .ed-gallery-item').length,
            selected: document.querySelectorAll('#editGallery .ed-gallery-item.is-selected').length,
            page: (document.querySelector('.page-tab[aria-selected="true"]') || {}).dataset?.page || '',
            modal: !!document.querySelector('#modalRoot > *'),
          };
        }"""
    )


def _columns(page) -> int:
    return int(
        page.evaluate(
            """() => {
              const gallery = document.querySelector('#editGallery');
              const items = [...gallery.querySelectorAll('.ed-gallery-item')];
              if (!items.length) return 1;
              const top = items[0].offsetTop;
              return items.filter((item) => item.offsetTop === top).length;
            }"""
        )
    )


def _boot_edit(page, name: str, hold_ms: int = 6000) -> None:
    _create_image_project(page, name)
    _seed_classes_and_samples(page, hold_ms=hold_ms)
    _open_edit(page)


def test_edit_arrows_move_samples_not_classes(page):
    _boot_edit(page, "kb_arrows")
    start = _edit_state(page)
    columns = _columns(page)
    assert start["total"] > columns, (start, columns)

    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(150)
    after_right = _edit_state(page)
    assert after_right["className"] == start["className"]
    assert after_right["index"] == min(start["index"] + 1, start["total"] - 1)

    page.keyboard.press("ArrowDown")
    page.wait_for_timeout(150)
    after_down = _edit_state(page)
    assert after_down["className"] == start["className"]
    assert after_down["index"] == min(after_right["index"] + columns, start["total"] - 1)

    page.keyboard.press("ArrowUp")
    page.wait_for_timeout(150)
    after_up = _edit_state(page)
    assert after_up["className"] == start["className"]
    assert after_up["index"] == after_right["index"]

    page.keyboard.press("]")
    page.wait_for_timeout(250)
    assert _edit_state(page)["className"] != start["className"]
    page.keyboard.press("[")
    page.wait_for_timeout(250)
    assert _edit_state(page)["className"] == start["className"]

    page.keyboard.press("Alt+ArrowDown")
    page.wait_for_timeout(250)
    assert _edit_state(page)["className"] != start["className"]
    page.keyboard.press("Alt+ArrowUp")
    page.wait_for_timeout(250)
    assert _edit_state(page)["className"] == start["className"]

    page.keyboard.press("PageDown")
    page.wait_for_timeout(250)
    assert _edit_state(page)["className"] != start["className"]
    page.keyboard.press("PageUp")
    page.wait_for_timeout(250)
    assert _edit_state(page)["className"] == start["className"]


def test_delete_auto_advances_and_multiselect(page):
    _boot_edit(page, "kb_delete")
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(200)
    before = _edit_state(page)

    page.keyboard.press("Delete")
    page.wait_for_timeout(350)
    after = _edit_state(page)
    assert after["total"] == before["total"] - 1
    assert after["index"] == min(before["index"], after["total"] - 1)

    for key in ("k", "d", "Backspace"):
        current = _edit_state(page)
        page.keyboard.press(key)
        page.wait_for_timeout(350)
        next_state = _edit_state(page)
        assert next_state["total"] == current["total"] - 1, key
        assert next_state["index"] == min(current["index"], next_state["total"] - 1), key

    page.keyboard.press("Escape")
    page.wait_for_timeout(120)
    page.keyboard.press("Space")
    page.wait_for_timeout(120)
    assert _edit_state(page)["selected"] == 1
    page.keyboard.press("ArrowRight")
    page.keyboard.press("Space")
    page.wait_for_timeout(180)
    assert _edit_state(page)["selected"] == 2

    page.keyboard.press(f"{MOD}+a")
    page.wait_for_timeout(200)
    all_state = _edit_state(page)
    assert all_state["selected"] == all_state["total"]

    page.keyboard.press("Escape")
    page.wait_for_timeout(150)
    assert _edit_state(page)["selected"] == 0


def test_focus_and_modal_guards(page):
    _boot_edit(page, "kb_guard")
    page.click("#editSearch")
    page.wait_for_timeout(100)
    before = _edit_state(page)
    page.keyboard.type("Class")
    for key in ("Delete", "Backspace", "k", "d", "ArrowRight", "Space"):
        page.keyboard.press(key)
    page.wait_for_timeout(250)
    after = _edit_state(page)
    assert after["total"] == before["total"]
    assert after["index"] == before["index"]
    assert after["className"] == before["className"]

    page.evaluate("document.activeElement && document.activeElement.blur()")
    page.wait_for_timeout(100)

    # A focused range slider must yield arrows to sample navigation.  Focus it
    # without clicking (a track click would change the value and legitimately
    # make the draft dirty, which now prompts on switch).
    page.eval_on_selector("#editLum", "el => el.focus()")
    page.wait_for_timeout(100)
    grid = _edit_state(page)
    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(200)
    assert _edit_state(page)["index"] != grid["index"]

    # Simulate the in-app file browser being open (the shell's own modal is
    # mounted lazily, so opening it through the DOM is the honest guard test).
    page.evaluate(
        """() => {
          const fs = document.querySelector('#fsBrowserModal');
          if (fs) { fs.hidden = false; fs.innerHTML = '<div class="fs-window"></div>'; }
        }"""
    )
    page.wait_for_timeout(100)
    before = _edit_state(page)
    for key in ("Delete", "Backspace", "ArrowRight", "Space"):
        page.keyboard.press(key)
    page.wait_for_timeout(200)
    after = _edit_state(page)
    assert after["total"] == before["total"]
    assert after["index"] == before["index"]
    page.evaluate(
        """() => {
          const fs = document.querySelector('#fsBrowserModal');
          if (fs) { fs.hidden = true; fs.innerHTML = ''; }
        }"""
    )

    page.keyboard.press(f"{MOD}+k")
    page.wait_for_timeout(250)
    assert _edit_state(page)["modal"]
    before = _edit_state(page)
    for key in ("Delete", "Backspace", "ArrowRight", "Space"):
        page.keyboard.press(key)
    page.wait_for_timeout(200)
    after = _edit_state(page)
    assert after["total"] == before["total"]
    assert after["index"] == before["index"]
    page.keyboard.press("Escape")
    page.wait_for_timeout(150)
    assert not _edit_state(page)["modal"]


def test_edit_save_does_not_bust_raw_collect_thumbnail(page):
    """Saving ROI/thresholds changes only the PROCESSED preview.

    The raw sample PNG is immutable, so the /sample_image URL must not be
    re-versioned across the whole project (that global bump rebuilt the
    board, the rail, the strip and the live stream on every save).
    """
    _boot_edit(page, "kb_cache", hold_ms=2500)
    page.evaluate('document.querySelector(\'.page-tab[data-page="collect"]\').click()')
    page.wait_for_timeout(300)
    page.evaluate(
        "() => window.AIoScoutTest.setFirstCollectSampleUrl("
        "'/sample_image?session=s&class=C&filename=f.png')"
    )
    page.wait_for_timeout(200)
    before_url = page.evaluate("() => window.AIoScoutTest.firstCollectSampleUrl()")
    before_version = page.evaluate("() => window.AIoScoutImageCache.version()")
    assert "/sample_image" in before_url and "v=" in before_url

    page.evaluate('document.querySelector(\'.page-tab[data-page="edit"]\').click()')
    page.wait_for_timeout(400)
    page.eval_on_selector(
        "#editLum",
        "el => { el.value = 170; el.dispatchEvent(new Event('input', { bubbles: true })); }",
    )
    page.wait_for_timeout(200)
    page.click("#edSaveSample")
    page.wait_for_timeout(600)
    after_version = page.evaluate("() => window.AIoScoutImageCache.version()")
    assert after_version == before_version

    page.evaluate('document.querySelector(\'.page-tab[data-page="collect"]\').click()')
    page.wait_for_timeout(400)
    after_url = page.evaluate("() => window.AIoScoutTest.firstCollectSampleUrl()")
    assert "/sample_image" in after_url
    assert "v=" in after_url
    assert after_url == before_url


def test_unsaved_edit_prompt_and_collect_space(page):
    _boot_edit(page, "kb_leave", hold_ms=2500)
    page.eval_on_selector(
        "#editLum",
        "el => { el.value = 200; el.dispatchEvent(new Event('input', { bubbles: true })); }",
    )
    page.wait_for_timeout(200)
    page.evaluate('document.querySelector(\'.page-tab[data-page="collect"]\').click()')
    page.wait_for_timeout(250)
    assert _edit_state(page)["page"] == "edit"
    assert _edit_state(page)["modal"]

    page.click(".modal-footer .btn-outline")
    page.wait_for_timeout(200)
    assert _edit_state(page)["page"] == "edit"

    page.evaluate('document.querySelector(\'.page-tab[data-page="collect"]\').click()')
    page.wait_for_timeout(200)
    page.click(".modal-footer .btn-danger")
    page.wait_for_timeout(500)
    assert _edit_state(page)["page"] == "collect"

    before = int(page.locator("#studioClassCount").inner_text().split()[0])
    page.keyboard.down("Space")
    page.wait_for_timeout(900)
    page.keyboard.up("Space")
    page.wait_for_timeout(400)
    after = int(page.locator("#studioClassCount").inner_text().split()[0])
    assert after > before

    class_before = page.locator("#studioClassBadge").inner_text()
    page.keyboard.press("ArrowDown")
    page.wait_for_timeout(250)
    assert page.locator("#studioClassBadge").inner_text() != class_before


def test_shell_api_enters_and_leaves_workspace_window(monkeypatch):
    import desktop_launcher

    # In the app the callback is queued on the Cocoa main loop; in pytest
    # there is no running AppHelper loop, so execute it synchronously.
    monkeypatch.setattr(
        desktop_launcher,
        "_dispatch_ui",
        lambda callback: (callback(), True)[1],
    )

    class FakeWindow:
        def __init__(self):
            self.calls = []

        def maximize(self):
            self.calls.append("maximize")

        def move(self, x, y):
            self.calls.append(("move", x, y))

        def resize(self, width, height):
            self.calls.append(("resize", width, height))

    window = FakeWindow()
    api = desktop_launcher._ShellApi(None)
    api.bind(window)
    monkeypatch.setattr(api, "_visible_screen_rect", lambda: (0, 0, 1440, 900))
    monkeypatch.setattr(api, "_full_screen_rect", lambda: (0, 0, 1440, 900))
    monkeypatch.setattr(api, "_set_presentation", staticmethod(lambda fullscreen: None))

    assert api.enter_workspace_window() is True
    assert ("resize", 1440, 900) in window.calls
    # visibleFrame is bottom-left; pywebview's move() expects a top-origin y.
    assert ("move", 0, api._pywebview_top_y(0, 900)) in window.calls

    assert api.enter_launcher_window() is True
    assert ("resize", 1040, 680) in window.calls
    assert ("move", 200, api._pywebview_top_y(110, 680)) in window.calls


def test_sample_url_versions_by_mtime(tmp_path):
    import record_controller

    sample = tmp_path / "sample.png"
    sample.write_bytes(b"png")
    first = record_controller._sample_src_url("session", "Class 1", sample)
    assert "/sample_image?" in first
    assert "v=" in first
    time.sleep(0.01)
    os.utime(sample, (time.time() + 5, time.time() + 5))
    second = record_controller._sample_src_url("session", "Class 1", sample)
    assert second != first

def test_native_menu_mount_keeps_in_app_toolbar(page):
    """A native macOS menu BAR must not disable the in-app workspace toolbar."""
    _create_image_project(page, "menu_mount")
    page.evaluate("() => window.AIoScoutNativeMenu.setNativeMenuMounted(true)")
    for selector in ('#btnReturnHome', '#btnStageBack', '#btnSystemMenu',
                     '#toolbarSourceSwitch', '#toolbarWebcamSelect',
                     '#wsProjectBadge', '#btnToolbarProjectSettings', '#btnTutorial'):
        assert page.locator(selector).is_visible(), selector
    # The serial port group is contextual: it appears only in Device mode.
    page.evaluate("() => document.querySelector('[data-toolbar-source=\"device\"]').click()")
    page.wait_for_timeout(200)
    for selector in ('#toolbarPortSelect', '#btnRescanPorts'):
        assert page.locator(selector).is_visible(), selector
    page.evaluate("() => document.querySelector('[data-toolbar-source=\"webcam\"]').click()")
    page.wait_for_timeout(200)
    page.click('#btnSystemMenu')
    page.wait_for_timeout(150)
    assert page.eval_on_selector('#systemMenu', 'el => !el.hidden')
    assert page.locator('#systemMenu [data-cmd="toggle-fullscreen"]').count() == 1
    theme_before = page.evaluate("() => document.documentElement.dataset.theme || ''")
    page.click('#systemMenu [data-cmd="toggle-theme"]')
    page.wait_for_timeout(200)
    theme_after = page.evaluate("() => document.documentElement.dataset.theme || ''")
    assert theme_after != theme_before
