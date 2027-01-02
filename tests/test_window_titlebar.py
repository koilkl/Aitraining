"""Native OS titlebar contract for the pywebview window (desktop_launcher.py).

Earlier bugs drove this contract:

  1. the workspace NSWindow used NSWindowStyleMaskFullSizeContentView (1 << 15)
     + a transparent titlebar, so when the window was un-maximized / resized on
     macOS the red/yellow/green traffic lights floated on top of the HTML's
     top-left #btnReturnHome / #btnSystemMenu buttons inside the 56px
     .hw-toolbar;
  2. the Half-Screen Start Page showed a native titlebar + traffic lights even
     though its card is a self-contained 1px-bordered, 0px-radius panel with
     its OWN [x] / [fullscreen] controls and a custom drag strip;
  3. entering Fullscreen Workspace produced a chromeless Fullscreen Space — the
     3-dot titlebar did NOT slide down on top-edge hover until Esc +
     re-entering fullscreen.  Root cause: the window was created frameless
     (pywebview's BrowserView.frameless sticks) and flipped
     Borderless <-> Titled, which breaks macOS WindowServer's
     NSToolbarFullScreenWindow registration on the first fullscreen jump.

The contract now (macOS NEVER uses NSWindowStyleMaskBorderless / frameless):
  create_window   frameless=False ALWAYS on macOS (a real Titled NSWindow from
                  birth — pywebview's frameless flag never set); Windows/Linux
                  keep frameless=True only for the Half-Screen Start Page
  launcher        HALF-SCREEN -> chromeless LOOK while Titled stays ON:
                  Titled|Closable|Miniaturizable|FullSizeContentView (no
                  Resizable), transparent titlebar, NSWindowTitleHidden, not
                  movable by window background, all 3 traffic lights hidden
  full page       Full-Screen Start Page -> real native titled window
  workspace       Titled|Closable|Miniaturizable|Resizable, FullSizeContentView
                  CLEARED, opaque titlebar, NSWindowTitleVisible; content view
                  re-laid out BELOW the titlebar
  fullscreen      Step A (synchronous main-thread pre-flight BEFORE
                  toggleFullScreen_: NSApplicationPresentationDefault (0),
                  titled mask with FullSizeContentView cleared, titlebar
                  opaque, title visible, FullScreenPrimary collection
                  behavior, re-query standardWindowButton_(0..2) AFTER
                  setStyleMask_ and unhide + enable each, displayIfNeeded)
                  then Step B (deferred ~50 ms native toggleFullScreen_).
                  An already-FullScreen chrome-less window has its mask
                  repaired in place (Titled|...|Resizable|FullScreen,
                  FullSizeContentView cleared).
  home            returning to the Half-Screen Start Page while in native
                  fullscreen exits fullscreen FIRST; the chromeless launcher
                  chrome (FullSizeContentView + transparent titlebar + hidden
                  traffic lights) is applied only once the FullScreen bit
                  clears, then the frame is recentered 1040x680
  appearance      light Aqua (NSAppearanceNameAqua) + white background
  windows         WinForms FormBorderStyle Sizable (workspace) / None
                  (frameless launcher) via the UI thread, plus GWL_STYLE +
                  SetWindowPos(SWP_FRAMECHANGED) chrome strip/restore

Run:
    .venv/bin/python -m pytest tests/test_window_titlebar.py -q
or, with no test runner installed:
    .venv/bin/python tests/test_window_titlebar.py
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import desktop_launcher


# ── source-level contract ─────────────────────────────────────────────────
def test_source_window_chrome_contract():
    src = (ROOT / "desktop_launcher.py").read_text(encoding="utf-8")
    # macOS ALWAYS creates the NSWindow Titled (frameless=False); only
    # Windows/Linux keep the frameless Half-Screen card.
    assert "launch_fullscreen = shell_api._start_page_fullscreen()" in src
    assert 'create_frameless = False if sys.platform == "darwin" else (not launch_fullscreen)' in src
    assert "frameless=create_frameless" in src
    # NEVER borderless on macOS: the launcher keeps Titled + FullSizeContentView
    # and hides the titlebar visually.
    assert "NSWindowStyleMaskBorderless as" not in src
    assert "NSBorderlessWindowMask" not in src
    assert "NSWindowStyleMaskFullSizeContentView" in src
    assert "setTitlebarAppearsTransparent_(True)" in src
    assert "setTitlebarAppearsTransparent_(False)" in src
    assert "setTitleVisibility_(int(NSWindowTitleHidden))" in src
    assert "setMovableByWindowBackground_(False)" in src
    # Step A/B fullscreen pre-flight: synchronous visible titled chrome + title
    # visible + traffic lights + display pass BEFORE a deferred native toggle.
    assert "NSWindowTitleVisible" in src
    assert "setTitleVisibility_(int(NSWindowTitleVisible))" in src
    assert "displayIfNeeded" in src
    assert "_FULLSCREEN_PREFLIGHT_DELAY_S" in src
    assert "_dispatch_ui_after" in src
    assert "_prepare_fullscreen_chrome" in src
    assert "_ensure_fullscreen_primary_behavior" in src
    assert "native.toggleFullScreen_(None)" in src
    # clean window title
    assert '"AIoScout"' in src
    assert "AIoScout — TFLite Training" not in src
    # light appearance styling is applied
    assert "NSAppearanceNameAqua" in src
    assert "whiteColor" in src
    # Windows chrome strip/restore goes through Win32 GWL_STYLE
    assert "SetWindowPos" in src
    assert "GWL_STYLE" in src


# ── Cocoa (macOS) window-mode transitions ─────────────────────────────────
@contextlib.contextmanager
def _cocoa_env(start_page_full: bool = False):
    """Fake NSWindow + patched UI dispatch for the Cocoa window-mode tests.

    Yields ``(api, window, pending, drain, logs)`` where ``pending`` holds the
    ``_dispatch_ui_after(delay, callback)`` work (Step B / exit polls) and
    ``drain()`` runs every callback queued at call time (callbacks scheduled
    during the drain stay queued for the next call).  ``window.presentation_calls``
    records every ``_set_presentation(...)`` argument.
    """
    import AppKit

    TITLED = AppKit.NSWindowStyleMaskTitled
    CLOSABLE = AppKit.NSWindowStyleMaskClosable
    MINI = AppKit.NSWindowStyleMaskMiniaturizable
    RESIZABLE = AppKit.NSWindowStyleMaskResizable
    FULLSCREEN = AppKit.NSWindowStyleMaskFullScreen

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

    class ContentView:
        def __init__(self):
            self.needs_layout = 0
            self.layout_passes = 0

        def setNeedsLayout_(self, value):
            self.needs_layout = int(bool(value))

        def layoutSubtreeIfNeeded(self):
            self.layout_passes += 1

    class Native:
        def __init__(self):
            # A freshly created frameless=False NSWindow is Titled + resizable.
            self.mask = TITLED | CLOSABLE | MINI | RESIZABLE
            self.masks = [self.mask]
            self.buttons = [Button() for _ in range(3)]
            self.button_queries = []     # (styleMask, index) at query time
            self.toggles = 0
            self.toggle_masks = []       # styleMask AT toggleFullScreen_ time
            self.toggle_buttons = []     # traffic-light state AT toggle time
            self.toggle_displays = []    # displayIfNeeded count AT toggle time
            self.auto_toggle_fullscreen = True
            self.collection = 0
            self.opaque = False
            self.title = None
            self.title_visibility = None
            self.titlebar_transparent = None
            self.tb_history = []
            self.movable_by_background = None
            self.appearance = None
            self.background = None
            self.frames = []
            self.display_calls = 0
            self.content_view = ContentView()

        def styleMask(self):
            return self.mask

        def setStyleMask_(self, mask):
            self.mask = int(mask)
            self.masks.append(self.mask)

        def collectionBehavior(self):
            return int(self.collection or 0)

        def setCollectionBehavior_(self, value):
            self.collection = int(value)

        def setOpaque_(self, value):
            self.opaque = bool(value)

        def setHasShadow_(self, value):
            pass

        def displayIfNeeded(self):
            self.display_calls += 1

        def standardWindowButton_(self, index):
            self.button_queries.append((self.mask, index))
            return self.buttons[index]

        def setTitle_(self, title):
            self.title = str(title)

        def setTitleVisibility_(self, value):
            self.title_visibility = value

        def setTitlebarAppearsTransparent_(self, value):
            self.tb_history.append(bool(value))
            self.titlebar_transparent = bool(value)

        def setMovableByWindowBackground_(self, value):
            self.movable_by_background = bool(value)

        def setAppearance_(self, value):
            self.appearance = value

        def setBackgroundColor_(self, value):
            self.background = value

        def toggleFullScreen_(self, _):
            self.toggles += 1
            self.toggle_masks.append(self.mask)
            self.toggle_buttons.append([(b.hidden, b.enabled) for b in self.buttons])
            self.toggle_displays.append(self.display_calls)
            if self.auto_toggle_fullscreen:
                self.mask ^= FULLSCREEN
                self.masks.append(self.mask)

        def makeKeyAndOrderFront_(self, _):
            pass

        def frame(self):
            return AppKit.NSMakeRect(0, 0, 1040, 680)

        def setFrame_display_(self, rect, flag):
            self.frames.append(
                (int(rect.origin.x), int(rect.origin.y),
                 int(rect.size.width), int(rect.size.height))
            )

        def contentView(self):
            return self.content_view

    class FakeWindow:
        def __init__(self):
            self.native = Native()
            self.restores = 0
            self.presentation_calls = []

        def restore(self):
            self.restores += 1

        def resize(self, width, height):
            pass

        def move(self, x, y):
            pass

    window = FakeWindow()
    api = desktop_launcher._ShellApi(None)
    api.bind(window)

    pending = []
    logs = []

    def fake_after(delay, callback):
        pending.append((float(delay), callback))
        return True

    def drain():
        count = len(pending)
        for _ in range(count):
            _delay, callback = pending.pop(0)
            callback()

    orig_dispatch = desktop_launcher._dispatch_ui
    orig_after = desktop_launcher._dispatch_ui_after
    orig_log = desktop_launcher._direct_log
    orig_present = desktop_launcher._ShellApi._set_presentation
    orig_menu = desktop_launcher._ShellApi._show_system_menu_bar
    orig_visible = desktop_launcher._ShellApi._visible_screen_rect
    orig_start_full = desktop_launcher._ShellApi._start_page_fullscreen
    try:
        desktop_launcher._dispatch_ui = lambda cb: (cb(), True)[1]
        desktop_launcher._dispatch_ui_after = fake_after
        desktop_launcher._direct_log = lambda msg: logs.append(str(msg))
        desktop_launcher._ShellApi._set_presentation = staticmethod(
            lambda fullscreen=False: window.presentation_calls.append(bool(fullscreen))
        )
        desktop_launcher._ShellApi._show_system_menu_bar = staticmethod(
            lambda label="": None
        )
        desktop_launcher._ShellApi._visible_screen_rect = lambda self: (0, 0, 1440, 900)
        desktop_launcher._ShellApi._start_page_fullscreen = (
            lambda self: bool(start_page_full)
        )
        yield api, window, pending, drain, logs
    finally:
        desktop_launcher._dispatch_ui = orig_dispatch
        desktop_launcher._dispatch_ui_after = orig_after
        desktop_launcher._direct_log = orig_log
        desktop_launcher._ShellApi._set_presentation = orig_present
        desktop_launcher._ShellApi._show_system_menu_bar = orig_menu
        desktop_launcher._ShellApi._visible_screen_rect = orig_visible
        desktop_launcher._ShellApi._start_page_fullscreen = orig_start_full


def _run_cocoa_flow():
    assert sys.platform == "darwin", "Cocoa flow only runs on macOS"
    import AppKit

    TITLED = AppKit.NSWindowStyleMaskTitled
    CLOSABLE = AppKit.NSWindowStyleMaskClosable
    MINI = AppKit.NSWindowStyleMaskMiniaturizable
    RESIZABLE = AppKit.NSWindowStyleMaskResizable
    FULLSCREEN = AppKit.NSWindowStyleMaskFullScreen
    FULLSIZE = AppKit.NSWindowStyleMaskFullSizeContentView
    FS_PRIMARY = AppKit.NSWindowCollectionBehaviorFullScreenPrimary

    LAUNCHER_MASK = TITLED | CLOSABLE | MINI | FULLSIZE
    WORKSPACE_MASK = TITLED | CLOSABLE | MINI | RESIZABLE

    with _cocoa_env() as (api, window, pending, drain, logs):
        n = window.native

        # 1) Startup / Launcher (Half-Screen Start Page): chromeless LOOK while
        #    Titled stays ON — FullSizeContentView + transparent titlebar +
        #    hidden title + hidden traffic lights.  NEVER borderless.
        assert api._configure_native_window(window) is True
        launcher_mask = n.mask
        assert launcher_mask == LAUNCHER_MASK, launcher_mask
        assert launcher_mask & TITLED, "Titled must stay ON (never borderless)"
        assert launcher_mask & CLOSABLE
        assert launcher_mask & MINI
        assert launcher_mask & FULLSIZE, "webview fills the whole 1040x680 frame"
        assert not (launcher_mask & RESIZABLE), "fixed-size card"
        assert not (launcher_mask & FULLSCREEN)
        assert n.title == "AIoScout"
        assert n.titlebar_transparent is True, "titlebar strip is invisible"
        assert n.title_visibility == 1, "NSWindowTitleHidden"
        assert n.movable_by_background is False, "HTML drag strip owns drag"
        assert n.appearance is not None, "light Aqua appearance applied"
        assert n.background is not None, "white background applied"
        # all three traffic lights are hidden on the chromeless launcher card
        assert all(b.hidden for b in n.buttons), [b.hidden for b in n.buttons]
        assert n.display_calls >= 1

        # 2) Half-Screen Launcher -> Open Project (Fullscreen Workspace).
        #    Step A restores the VISIBLE native titled chrome synchronously on
        #    the Cocoa main thread BEFORE Step B (deferred toggleFullScreen_).
        display_before = n.display_calls
        assert api.enter_workspace_window() is True
        assert n.toggles == 0, "Step B toggleFullScreen_ must be deferred"
        assert pending, "Step B toggleFullScreen_ was not scheduled"
        step_a_mask = n.mask
        assert step_a_mask == WORKSPACE_MASK, step_a_mask
        assert step_a_mask & TITLED
        assert step_a_mask & CLOSABLE
        assert step_a_mask & MINI
        assert step_a_mask & RESIZABLE
        assert not (step_a_mask & FULLSIZE), "FullSizeContentView CLEARED"
        assert not (step_a_mask & FULLSCREEN), "Step A must not toggle yet"
        assert n.titlebar_transparent is False, "titlebar opaque again"
        assert n.title_visibility == 0, "NSWindowTitleVisible before toggle"
        assert n.movable_by_background is False
        assert n.collection & FS_PRIMARY, n.collection
        assert all((not b.hidden and b.enabled) for b in n.buttons)
        assert n.display_calls > display_before, "displayIfNeeded committed the mask"
        assert n.content_view.layout_passes >= 1, (
            "content view re-laid out so the webview sits below the titlebar"
        )
        assert window.presentation_calls, "presentation options reset"
        assert all(v is False for v in window.presentation_calls), window.presentation_calls
        # traffic lights re-queried AFTER setStyleMask_ (the launcher style
        # queried them under the FullSizeContentView mask; Step A queries them
        # again under the newly applied visible titled mask)
        step_a_queries = [idx for m, idx in n.button_queries if m == step_a_mask]
        assert step_a_queries[:3] == [0, 1, 2], n.button_queries
        assert n.masks[-1] == step_a_mask, n.masks

        # Step B: on the next main-runloop beat toggleFullScreen_ runs, and at
        # that exact instant the window HAS the visible titled chrome.
        assert pending[0][0] > 0, "Step B must wait a main-runloop beat"
        drain()
        assert n.toggles == 1
        assert n.toggle_masks[-1] == WORKSPACE_MASK, n.toggle_masks[-1]
        assert n.toggle_masks[-1] & TITLED
        assert not (n.toggle_masks[-1] & FULLSIZE)
        assert n.toggle_buttons[-1] == [(False, True)] * 3, n.toggle_buttons[-1]
        assert n.toggle_displays[-1] > display_before
        assert n.mask & FULLSCREEN, "toggle entered native fullscreen"
        assert not (n.mask & FULLSIZE)

        # 3) Green-button exit inside the workspace (un-maximized): STILL no
        #    full-size content view — the native titlebar holds the lights.
        n.mask &= ~FULLSCREEN
        n.masks.append(n.mask)
        api.on_window_restored()
        assert api._window_mode == "workspace"
        restored_mask = n.mask
        assert restored_mask == WORKSPACE_MASK, restored_mask
        assert restored_mask & RESIZABLE
        assert restored_mask & TITLED
        assert not (restored_mask & FULLSIZE)
        assert n.titlebar_transparent is False
        assert n.title_visibility == 0

        # 4) Explicit Launcher return: chromeless card again (Titled KEPT),
        #    recentered on the visible screen (200, 110, 1040, 680).
        assert api.enter_launcher_window() is True
        back_mask = n.mask
        assert back_mask == LAUNCHER_MASK, back_mask
        assert back_mask & TITLED, "Titled must never be stripped"
        assert not (back_mask & RESIZABLE)
        assert back_mask & FULLSIZE
        assert n.titlebar_transparent is True
        assert n.title_visibility == 1
        assert all(b.hidden for b in n.buttons)
        assert n.frames, "launcher frame centered via setFrame_display_"
        assert n.frames[-1] == (200, 110, 1040, 680), n.frames[-1]

        # Invariants across every mask transition:
        #  * Titled is ALWAYS on (the window is never borderless),
        #  * FullSizeContentView is NEVER combined with FullScreen,
        #  * the titlebar is transparent ONLY while the launcher chrome is on.
        assert all((m & TITLED) != 0 for m in n.masks), n.masks
        assert all((m & (FULLSIZE | FULLSCREEN)) != (FULLSIZE | FULLSCREEN) for m in n.masks), n.masks
        assert n.tb_history and n.tb_history[0] is True
        assert n.title == "AIoScout"


def test_cocoa_window_modes_keep_native_titlebar():
    if sys.platform != "darwin":
        return
    _run_cocoa_flow()


def test_cocoa_fullscreen_with_chromeless_mask_is_repaired_in_place():
    """Edge case: the window already sits in NSWindowStyleMaskFullScreen while
    wearing the chromeless (FullSizeContentView / no-Titled) mask ->
    Titled|Closable|Miniaturizable|Resizable|FullScreen with FullSizeContentView
    cleared, NO toggle (already fullscreen), lights + display pass applied."""
    if sys.platform != "darwin":
        return
    import AppKit

    TITLED = AppKit.NSWindowStyleMaskTitled
    CLOSABLE = AppKit.NSWindowStyleMaskClosable
    MINI = AppKit.NSWindowStyleMaskMiniaturizable
    RESIZABLE = AppKit.NSWindowStyleMaskResizable
    FULLSCREEN = AppKit.NSWindowStyleMaskFullScreen
    FULLSIZE = AppKit.NSWindowStyleMaskFullSizeContentView

    with _cocoa_env() as (api, window, pending, drain, logs):
        n = window.native
        assert api._configure_native_window(window) is True
        # Worst case: entered the Fullscreen Space wearing the launcher mask
        # AND without the Titled bit, traffic lights hidden.
        n.mask = FULLSIZE | FULLSCREEN
        n.masks.append(n.mask)
        for b in n.buttons:
            b.hidden = True
            b.enabled = False

        assert api.enter_workspace_window() is True
        assert n.toggles == 0, "already in FullScreen -> no toggleFullScreen_"
        assert not pending, "no deferred toggle when already fullscreen"
        repaired = n.mask
        for bit in (TITLED, CLOSABLE, MINI, RESIZABLE, FULLSCREEN):
            assert repaired & bit, (repaired, bit)
        assert not (repaired & FULLSIZE), "FullSizeContentView cleared in place"
        assert n.titlebar_transparent is False
        assert n.title_visibility == 0
        assert all((not b.hidden and b.enabled) for b in n.buttons)
        assert n.display_calls >= 1


def test_cocoa_full_start_page_enters_fullscreen_with_titlebar():
    """Full-Screen Start Page: built with the visible native Titled chrome,
    and its native fullscreen entry runs Step A before the deferred Step B
    toggle."""
    if sys.platform != "darwin":
        return
    import AppKit

    TITLED = AppKit.NSWindowStyleMaskTitled
    CLOSABLE = AppKit.NSWindowStyleMaskClosable
    MINI = AppKit.NSWindowStyleMaskMiniaturizable
    RESIZABLE = AppKit.NSWindowStyleMaskResizable
    FULLSCREEN = AppKit.NSWindowStyleMaskFullScreen
    FULLSIZE = AppKit.NSWindowStyleMaskFullSizeContentView

    with _cocoa_env(start_page_full=True) as (api, window, pending, drain, logs):
        n = window.native
        # _on_loaded -> _configure_native_window: visible titled frame
        assert api._configure_native_window(window) is True
        assert n.mask == (TITLED | CLOSABLE | MINI | RESIZABLE), n.mask
        assert not (n.mask & FULLSIZE)
        assert n.title_visibility == 0
        assert n.titlebar_transparent is False
        # _on_loaded -> enter_launcher_window (full Start Page -> native FS)
        assert api.enter_launcher_window() is True
        assert n.toggles == 0, "Step B must be deferred"
        assert pending, "Step B toggleFullScreen_ was not scheduled"
        assert n.mask & TITLED
        assert not (n.mask & FULLSIZE)
        assert all((not b.hidden and b.enabled) for b in n.buttons)
        assert n.title_visibility == 0, "NSWindowTitleVisible before toggle"
        drain()
        assert n.toggles == 1
        assert n.toggle_masks[-1] & TITLED
        assert n.toggle_buttons[-1] == [(False, True)] * 3
        assert n.mask & FULLSCREEN


def test_cocoa_workspace_to_home_exits_fullscreen_before_chromeless_chrome():
    """Workspace (Fullscreen) -> Home: exit fullscreen FIRST; the chromeless
    1040x680 launcher chrome (FullSizeContentView + transparent titlebar +
    hidden traffic lights) is applied only after the exit animation finishes
    (FullScreen bit clears)."""
    if sys.platform != "darwin":
        return
    import AppKit

    TITLED = AppKit.NSWindowStyleMaskTitled
    CLOSABLE = AppKit.NSWindowStyleMaskClosable
    MINI = AppKit.NSWindowStyleMaskMiniaturizable
    FULLSCREEN = AppKit.NSWindowStyleMaskFullScreen
    FULLSIZE = AppKit.NSWindowStyleMaskFullSizeContentView

    LAUNCHER_MASK = TITLED | CLOSABLE | MINI | FULLSIZE

    with _cocoa_env() as (api, window, pending, drain, logs):
        n = window.native
        assert api._configure_native_window(window) is True
        assert api.enter_workspace_window() is True
        drain()  # Step B toggleFullScreen_
        assert n.toggles == 1
        assert n.mask & FULLSCREEN

        # The real exit is async: toggleFullScreen_ starts the animation and
        # the FullScreen bit stays set until it finishes.
        n.auto_toggle_fullscreen = False
        assert api.enter_launcher_window() is True
        assert api._window_mode == "launcher"
        assert n.toggles == 2, "exit fullscreen FIRST"
        # Never apply the chromeless launcher chrome while the FullScreen bit
        # is still set (changing the mask inside the Space breaks macOS Spaces).
        assert n.mask & FULLSCREEN
        assert n.mask & TITLED
        assert not (n.mask & FULLSIZE)
        assert n.mask != LAUNCHER_MASK

        # The exit poll keeps waiting while the animation is still running.
        for _ in range(3):
            drain()
            assert n.mask & FULLSCREEN
            assert n.mask & TITLED
            assert not (n.mask & FULLSIZE)
            assert pending, "poll must keep waiting for the exit to finish"

        # A duplicate Home click while the exit is in flight must NOT issue a
        # second toggleFullScreen_ (that would cancel the exit).
        assert api.enter_launcher_window() is True
        assert n.toggles == 2

        # Exit animation finishes -> FullScreen bit clears, notification fires.
        n.mask &= ~FULLSCREEN
        n.masks.append(n.mask)
        api.on_window_restored()
        drain()  # stale poll converges on the same restore
        assert n.mask == LAUNCHER_MASK, n.mask
        assert n.mask & TITLED
        assert n.titlebar_transparent is True
        assert n.title_visibility == 1
        assert all(b.hidden for b in n.buttons)
        assert n.frames and n.frames[-1] == (200, 110, 1040, 680), n.frames[-1]


def test_cocoa_duplicate_enter_request_does_not_double_toggle_or_remask():
    """A second Open Project (before Step B or while AppKit is still animating
    the enter) must not re-apply the mask or issue a second toggleFullScreen_
    — either would cancel the Fullscreen Space."""
    if sys.platform != "darwin":
        return
    import AppKit

    TITLED = AppKit.NSWindowStyleMaskTitled
    CLOSABLE = AppKit.NSWindowStyleMaskClosable
    MINI = AppKit.NSWindowStyleMaskMiniaturizable
    RESIZABLE = AppKit.NSWindowStyleMaskResizable
    FULLSCREEN = AppKit.NSWindowStyleMaskFullScreen
    FULLSIZE = AppKit.NSWindowStyleMaskFullSizeContentView

    WORKSPACE_MASK = TITLED | CLOSABLE | MINI | RESIZABLE

    with _cocoa_env() as (api, window, pending, drain, logs):
        n = window.native
        assert api._configure_native_window(window) is True
        assert api.enter_workspace_window() is True
        assert api.enter_workspace_window() is True  # double click pre-Step-B
        assert n.toggles == 0
        assert len(pending) == 1, "only one Step B toggle may be scheduled"
        assert n.mask == WORKSPACE_MASK
        assert not (n.mask & FULLSIZE)
        drain()
        assert n.toggles == 1
        assert n.mask & FULLSCREEN

        # Enter animation still running: AppKit has not yet reported the
        # FullScreen bit (the notification arrives later).
        n.auto_toggle_fullscreen = False
        n.mask &= ~FULLSCREEN
        n.masks.append(n.mask)
        api.enter_workspace_window()
        assert n.toggles == 1, "must not re-toggle while entering"
        assert not pending, "must not schedule a second Step B"
        assert n.mask == WORKSPACE_MASK

        # Enter notification settles the transition.
        n.mask |= FULLSCREEN
        n.masks.append(n.mask)
        api.on_window_entered_fullscreen()
        assert api._fullscreen_enter_mode is None


def test_cocoa_toggle_fullscreen_on_uses_step_a_b_and_off_exits():
    """Ctrl+Cmd+F (View > Toggle Full Screen) in a windowed workspace:
    turning ON runs Step A + deferred Step B; turning OFF exits the Space
    without re-toggling and without stripping Titled."""
    if sys.platform != "darwin":
        return
    import AppKit

    TITLED = AppKit.NSWindowStyleMaskTitled
    CLOSABLE = AppKit.NSWindowStyleMaskClosable
    MINI = AppKit.NSWindowStyleMaskMiniaturizable
    RESIZABLE = AppKit.NSWindowStyleMaskResizable
    FULLSCREEN = AppKit.NSWindowStyleMaskFullScreen
    FULLSIZE = AppKit.NSWindowStyleMaskFullSizeContentView

    WORKSPACE_MASK = TITLED | CLOSABLE | MINI | RESIZABLE

    with _cocoa_env() as (api, window, pending, drain, logs):
        n = window.native
        assert api._configure_native_window(window) is True
        assert api.enter_workspace_window() is True
        drain()
        # Green-button exit into a windowed workspace.
        n.mask &= ~FULLSCREEN
        n.masks.append(n.mask)
        api.on_window_restored()
        assert n.mask == WORKSPACE_MASK
        toggles_before = n.toggles

        # Toggle ON: Step A sync, Step B deferred.
        assert api.toggle_fullscreen() is True
        assert n.toggles == toggles_before, "Step B must be deferred"
        assert pending
        assert n.mask == WORKSPACE_MASK
        assert not (n.mask & FULLSIZE)
        assert all((not b.hidden and b.enabled) for b in n.buttons)
        drain()
        assert n.toggles == toggles_before + 1
        assert n.toggle_masks[-1] == WORKSPACE_MASK
        assert n.toggle_buttons[-1] == [(False, True)] * 3
        assert n.mask & FULLSCREEN

        # Toggle OFF: exits via toggleFullScreen_, keeps the visible Titled
        # chrome (no FullSizeContentView) while exiting.
        n.auto_toggle_fullscreen = False
        assert api.toggle_fullscreen() is True
        assert n.toggles == toggles_before + 2
        assert n.mask & TITLED
        assert n.mask & FULLSCREEN
        assert not (n.mask & FULLSIZE)


# ── Windows (WinForms) mode switch via a fake pythonnet bridge ────────────
def test_winforms_mode_switch_uses_sizable_workspace_and_frameless_launcher():
    class FakeNative:
        def __init__(self, invoke_required: bool = False):
            self.FormBorderStyle = "initial"
            self.MaximizeBox = True
            self.InvokeRequired = invoke_required
            self.invoked = 0

        def Invoke(self, fn):
            self.invoked += 1
            return fn()

    class FakeWindow:
        def __init__(self, invoke_required: bool = False):
            self.native = FakeNative(invoke_required)

    # Fake pythonnet modules used by the helper.
    clr_mod = types.ModuleType("clr")
    clr_mod.AddReference = lambda name: None
    system_mod = types.ModuleType("System")
    system_mod.Action = lambda fn: fn
    win_mod = types.ModuleType("System.Windows")
    forms_mod = types.ModuleType("System.Windows.Forms")

    # "None" cannot be written as a class-statement attribute, so build the
    # enum-like object reflectively (matches FormBorderStyle.None).
    FormBorderStyle = type(
        "FormBorderStyle",
        (),
        {"Sizable": "Sizable", "FixedSingle": "FixedSingle", "None": "None"},
    )

    forms_mod.FormBorderStyle = FormBorderStyle
    win_mod.Forms = forms_mod
    system_mod.Windows = win_mod

    saved_modules = {k: sys.modules.get(k) for k in ("clr", "System", "System.Windows", "System.Windows.Forms")}
    saved_os_name = os.name
    try:
        sys.modules["clr"] = clr_mod
        sys.modules["System"] = system_mod
        sys.modules["System.Windows"] = win_mod
        sys.modules["System.Windows.Forms"] = forms_mod
        os.name = "nt"

        win = FakeWindow()
        desktop_launcher._ShellApi._winforms_apply_mode(win, "workspace")
        assert win.native.FormBorderStyle == "Sizable"
        assert win.native.MaximizeBox is True

        desktop_launcher._ShellApi._winforms_apply_mode(win, "launcher")
        assert win.native.FormBorderStyle == "None", "frameless Launcher card"
        assert win.native.MaximizeBox is False

        # Cross-thread safety: InvokeRequired marshals through Invoke.
        win2 = FakeWindow(invoke_required=True)
        desktop_launcher._ShellApi._winforms_apply_mode(win2, "workspace")
        assert win2.native.invoked == 1
        assert win2.native.FormBorderStyle == "Sizable"

        # Non-Windows is a silent no-op.
        os.name = saved_os_name
        win3 = FakeWindow()
        desktop_launcher._ShellApi._winforms_apply_mode(win3, "workspace")
        assert win3.native.FormBorderStyle == "initial"
    finally:
        os.name = saved_os_name
        for k, v in saved_modules.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


# ── _run_direct_ui startup frame (startPage -> frameless) ────────────────
def _run_direct_ui_captured(start_page: str) -> dict:
    """Run _run_direct_ui with webview mocked and a throwaway app-data dir
    carrying the given startPage setting; returns the create_window capture."""
    import webview
    import record_controller

    captured = {}

    class FakeEvents:
        def __init__(self):
            self.loaded = []
            self.closing = []
            self.closed = []
            self.maximized = []
            self.restored = []

    class _EvAttr:
        def __init__(self, store, key):
            self._store = store
            self._key = key

        def __iadd__(self, fn):
            getattr(self._store, self._key).append(fn)
            return self

    class FakeEventsProxy:
        def __init__(self):
            self._ev = FakeEvents()

        def __getattr__(self, name):
            return _EvAttr(self._ev, name)

    class FakeWindow:
        def __init__(self):
            self.events = FakeEventsProxy()
            self.menu = None

        def evaluate_js(self, script):
            return None

    class FakeController:
        port = 12345
        _shell_path = ROOT.parent / "AIoScout_UI_Shell.html"

        def start(self):
            pass

        def set_quit_handler(self, handler):
            self._quit = handler

        def set_window_mode_handler(self, handler):
            self._mode = handler

        def release_all_resources(self):
            pass

    def fake_create_window(title, url, **kwargs):
        captured["title"] = title
        captured["url"] = url
        captured["kwargs"] = dict(kwargs)
        return FakeWindow()

    orig_create = webview.create_window
    orig_start = webview.start
    orig_settings = dict(getattr(webview, "settings", {}) or {})
    orig_menu = desktop_launcher._build_macos_menu
    orig_ctrl = record_controller.RecordController
    orig_data_dir = os.environ.get("TFLITE_TRAINING_DATA_DIR")
    with tempfile.TemporaryDirectory() as td:
        # keep _direct_log's append + global_settings inside a throwaway dir
        os.environ["TFLITE_TRAINING_DATA_DIR"] = td
        try:
            (Path(td) / "global_settings.json").write_text(
                json.dumps({"startPage": start_page}), encoding="utf-8"
            )
            webview.create_window = fake_create_window
            webview.start = lambda *a, **k: None
            desktop_launcher._build_macos_menu = lambda window: []
            record_controller.RecordController = FakeController
            desktop_launcher._run_direct_ui()
        finally:
            webview.create_window = orig_create
            webview.start = orig_start
            try:
                webview.settings.update(orig_settings)
            except Exception:
                pass
            desktop_launcher._build_macos_menu = orig_menu
            record_controller.RecordController = orig_ctrl
            if orig_data_dir is None:
                os.environ.pop("TFLITE_TRAINING_DATA_DIR", None)
            else:
                os.environ["TFLITE_TRAINING_DATA_DIR"] = orig_data_dir
    return captured


def test_run_direct_ui_startpage_controls_startup_frame():
    """macOS ALWAYS creates a real Titled NSWindow (frameless=False) — the
    launcher is made chromeless with FullSizeContentView instead, and a
    frameless/borderless window is what broke the first fullscreen entry.
    Windows/Linux keep frameless=True only for the Half-Screen Start Page."""
    half = _run_direct_ui_captured("half")
    assert half.get("title") == "AIoScout", half.get("title")
    kw = half.get("kwargs") or {}
    if sys.platform == "darwin":
        assert kw.get("frameless") is False, (
            "macOS must create the native Titled frame from birth", kw
        )
    else:
        assert kw.get("frameless") is True, (
            "Half-Screen Start Page -> frameless card at startup", kw
        )
    assert kw.get("resizable") is True, kw
    assert tuple(kw.get("min_size") or ()) == (960, 640), kw.get("min_size")
    assert (kw.get("width"), kw.get("height")) == (1040, 680)

    full = _run_direct_ui_captured("full")
    kw = full.get("kwargs") or {}
    assert kw.get("frameless") is False, (
        "Full-Screen Start Page must create the native Titled frame up front", kw
    )
    assert kw.get("resizable") is True, kw
    assert (kw.get("width"), kw.get("height")) == (1040, 680)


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
