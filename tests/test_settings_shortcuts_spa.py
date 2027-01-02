"""Headless-Chrome checks for the Settings modal keyboard shortcuts.

`#navSettings` opens `#globalSettingsModal`; while it is open:

  Escape  closes it through the same path as `#settingsCancel` and must not
          persist anything (no /live/config request, unsaved field values
          are gone when the modal is reopened)
  Enter   saves through the same path as `#settingsSave` (one /live/config
          request, modal closed, state updated) — except in a textarea, during
          IME composition, with a modifier held, or on a focused
          Cancel/Close/Reset button

The listener is installed on `window` with a singleton guard, so a render()
that rebuilds the modal's contents must neither drop nor duplicate it.

Requires Playwright with a system Chrome:

    .venv/bin/python tests/test_settings_shortcuts_spa.py
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from spa_harness import STUB_FETCH, boot_payload, build_spa_html, serve

from playwright.sync_api import sync_playwright

MODAL_OPEN = "document.getElementById('globalSettingsModal').classList.contains('open')"
MODAL_CLOSED = "!document.getElementById('globalSettingsModal').classList.contains('open')"


def _open_via_toolbar(page):
    """Open Settings the way a user does: click the toolbar button.

    The modal can already be up (render() leaves it standing); clicking the
    toolbar button then is a no-op the backdrop would intercept, so skip it.
    """
    if page.evaluate(MODAL_OPEN):
        return
    page.click("#navSettings")
    page.wait_for_function(MODAL_OPEN, timeout=5000)


def _close_if_open(page):
    page.evaluate(
        """() => {
          if (document.getElementById('globalSettingsModal').classList.contains('open')) {
            closeGlobalSettings();
          }
        }"""
    )


def _set_fps_and_focus(page, value):
    page.evaluate(
        """(v) => {
          const el = document.getElementById('settingsFps');
          el.value = v;
          el.focus();
        }""",
        str(value),
    )


def _fps_saves(page, fps):
    """The /live/config requests that actually carried this fps."""
    return page.evaluate(
        """(fps) => (window.__fetches || []).filter(
          (u) => String(u).includes('/live/config') && String(u).includes('fps=' + fps)
        ).length""",
        str(fps),
    )


def _assert_no_page_errors(errors):
    # The SPA swallows its own UI failures, so an uncaught exception here is
    # a real regression rather than noise from the stubbed backend.
    assert not errors, "page errors: " + "; ".join(errors[:5])


def check_escape_cancels_without_saving(page, errors):
    _open_via_toolbar(page)
    persisted_fps = page.evaluate("Number(STATE.fps ?? 8.0)")
    _set_fps_and_focus(page, 17)

    page.keyboard.press("Escape")
    page.wait_for_function(MODAL_CLOSED, timeout=3000)

    assert _fps_saves(page, 17) == 0, "Escape must not save"
    # The unsaved edit is not carried into the reopened modal: openGlobalSettings
    # repopulates from STATE, exactly like pressing Cancel.
    page.wait_for_timeout(80)
    _open_via_toolbar(page)
    page.wait_for_timeout(80)
    value = page.evaluate("Number(document.getElementById('settingsFps').value)")
    assert value == persisted_fps, (value, persisted_fps)
    _close_if_open(page)
    _assert_no_page_errors(errors)


def check_enter_saves_from_a_focused_input(page, errors):
    _open_via_toolbar(page)
    _set_fps_and_focus(page, 17)

    page.keyboard.press("Enter")
    page.wait_for_function(MODAL_CLOSED, timeout=5000)
    page.wait_for_timeout(100)

    assert _fps_saves(page, 17) == 1, "Enter must save exactly once"
    assert page.evaluate("Number(STATE.fps)") == 17, "saved fps must reach STATE"
    _open_via_toolbar(page)
    page.wait_for_timeout(80)
    assert page.evaluate("Number(document.getElementById('settingsFps').value)") == 17
    _close_if_open(page)
    _assert_no_page_errors(errors)


def check_render_does_not_duplicate_the_listener(page, errors):
    # A rebuild replaces the modal's inner DOM; the window listener must stay
    # armed, and re-running the installer must not stack a second one.
    _open_via_toolbar(page)
    page.evaluate("render()")
    page.wait_for_timeout(300)
    _open_via_toolbar(page)
    page.evaluate("installSettingsKeyboardShortcuts(); installSettingsKeyboardShortcuts();")
    assert page.evaluate("window.__tmSettingsShortcutBound === true")
    _set_fps_and_focus(page, 27)

    page.keyboard.press("Enter")
    page.wait_for_function(MODAL_CLOSED, timeout=5000)
    page.wait_for_timeout(100)

    assert _fps_saves(page, 27) == 1, "one keypress must issue one save"
    _assert_no_page_errors(errors)


def check_enter_on_cancel_does_not_save(page, errors):
    _open_via_toolbar(page)
    page.evaluate("document.getElementById('settingsFps').value = '19'")
    page.focus("#settingsCancel")

    page.keyboard.press("Enter")
    page.wait_for_timeout(250)

    assert _fps_saves(page, 19) == 0, "Enter on Cancel must not save"
    _close_if_open(page)
    _assert_no_page_errors(errors)


def check_enter_in_textarea_is_a_newline(page, errors):
    _open_via_toolbar(page)
    page.evaluate(
        """() => {
          const ta = document.createElement('textarea');
          ta.id = 'tmSettingsShortcutTestTa';
          document.querySelector('#globalSettingsModal .tm-settings-card').appendChild(ta);
          ta.focus();
          document.getElementById('settingsFps').value = '23';
        }"""
    )

    page.keyboard.press("Enter")
    page.wait_for_timeout(150)

    assert page.evaluate(MODAL_OPEN), "Enter in a textarea must not save/close"
    assert _fps_saves(page, 23) == 0, "Enter in a textarea must not save"
    page.evaluate("document.getElementById('tmSettingsShortcutTestTa').remove()")
    _close_if_open(page)
    _assert_no_page_errors(errors)


def check_enter_is_ignored_while_composing_or_modified(page, errors):
    _open_via_toolbar(page)
    _set_fps_and_focus(page, 21)

    # IME composition: the Enter belongs to the candidate window.
    composing = page.evaluate(
        """() => {
          const el = document.getElementById('settingsFps');
          const ev = new KeyboardEvent('keydown', {
            key: 'Enter', code: 'Enter', bubbles: true, cancelable: true,
            isComposing: true
          });
          el.dispatchEvent(ev);
          return ev.isComposing;
        }"""
    )
    assert composing is True, "test cannot model IME without KeyboardEvent.isComposing"
    page.wait_for_timeout(120)
    assert page.evaluate(MODAL_OPEN), "composing Enter must not save/close"
    assert _fps_saves(page, 21) == 0, "composing Enter must not save"

    # A modifier makes it a different shortcut entirely.
    page.evaluate(
        """() => {
          const el = document.getElementById('settingsFps');
          el.dispatchEvent(new KeyboardEvent('keydown', {
            key: 'Enter', code: 'Enter', bubbles: true, cancelable: true,
            ctrlKey: true
          }));
        }"""
    )
    page.wait_for_timeout(120)
    assert page.evaluate(MODAL_OPEN), "modified Enter must not save/close"
    assert _fps_saves(page, 21) == 0, "modified Enter must not save"

    _close_if_open(page)
    _assert_no_page_errors(errors)


def check_enter_outside_settings_does_not_save(page, errors):
    _close_if_open(page)
    page.evaluate("document.body.focus()")
    page.keyboard.press("Enter")
    page.wait_for_timeout(120)
    assert _fps_saves(page, 29) == 0
    assert page.evaluate(MODAL_CLOSED)
    _assert_no_page_errors(errors)


def main() -> int:
    html = build_spa_html(boot_payload())
    results = []

    def run(name, fn, page):
        try:
            fn(page, errors)
        except Exception as exc:  # noqa: BLE001 - a test runner reports everything
            results.append((name, False))
            print(f"FAIL {name}: {exc}")
            traceback.print_exc()
        else:
            results.append((name, True))
            print(f"ok   {name}")

    with serve(html) as url:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.add_init_script(STUB_FETCH)
            page.goto(url)
            page.wait_for_function(
                "typeof openGlobalSettings === 'function' && "
                "typeof closeGlobalSettings === 'function' && "
                "typeof saveGlobalSettings === 'function' && "
                "window.__tmSettingsShortcutBound === true",
                timeout=15000,
            )
            page.wait_for_timeout(400)

            run("Escape cancels without saving", check_escape_cancels_without_saving, page)
            run("Enter saves from a focused input", check_enter_saves_from_a_focused_input, page)
            run("render/re-install keeps exactly one listener",
                check_render_does_not_duplicate_the_listener, page)
            run("Enter on Cancel does not save", check_enter_on_cancel_does_not_save, page)
            run("Enter in a textarea stays a newline", check_enter_in_textarea_is_a_newline, page)
            run("Enter ignored while composing or modified",
                check_enter_is_ignored_while_composing_or_modified, page)
            run("Enter outside Settings is a no-op", check_enter_outside_settings_does_not_save, page)

            browser.close()

    failed = [name for name, ok in results if not ok]
    print()
    print(f"{len(results) - len(failed)}/{len(results)} passed")
    if failed:
        print("failed: " + ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
