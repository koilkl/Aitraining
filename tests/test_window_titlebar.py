"""Native OS titlebar contract for the pywebview window (desktop_launcher.py).

Earlier bugs drove this contract:

  1. the workspace NSWindow used NSWindowStyleMaskFullSizeContentView (1 << 15)
     + a transparent titlebar, so when the window was un-maximized / resized on
     macOS the red/yellow/green traffic lights floated on top of the HTML's
     top-left #btnReturnHome / #btnSystemMenu buttons inside the 56px
     .hw-toolbar;
  2. the Half-Screen Start Page must be a PURE rectangular 1040x680 card:
     ZERO top white strip, ZERO rounded titlebar, ZERO traffic lights.  A
     Titled window leaves a 32pt contentLayoutRect inset (the WKWebView sits
     below the titlebar) + macOS's rounded top corners, so the launcher MUST
     be NSWindowStyleMaskBorderless (0);
  3. entering Fullscreen Workspace from that borderless card missed the
     slide-down 3-dot titlebar on the FIRST entry.  macOS only builds the
     fullscreen titlebar when toggleFullScreen: is invoked on a window whose
     real NSTitlebarContainerView is already committed in WINDOWED space.
     The fix: Step A flips pywebview's frameless flag + the NSWindow to the
     real Titled mask (15) while still windowed (opaque titlebar, traffic
     lights, frame, WKWebView re-framed, makeKeyAndOrderFront, displayIfNeeded)
     and Step B calls toggleFullScreen: only ~150 ms later.

The contract now (macOS):
  create_window   frameless=True ONLY for the Half-Screen Start Page (so
                  pywebview's WindowHost stays key-capable and the WKWebView
                  fills the borderless window); a Full-Screen Start Page is
                  created frameless=False (Titled at birth)
  launcher        HALF-SCREEN -> NSWindowStyleMaskBorderless (0), hidden
                  traffic lights, WKWebView fills (0, 0, width, height) from
                  y=0 (0 top inset); pywebview frameless=True
  workspace       Titled|Closable|Miniaturizable|Resizable (15),
                  FullSizeContentView CLEARED, opaque titlebar,
                  NSWindowTitleVisible, hasShadow, FullScreenPrimary,
                  traffic lights unhidden + enabled, windowed frame
                  re-applied (setFrame_display_), WKWebView re-framed to
                  contentView.bounds(), makeKeyAndOrderFront + displayIfNeeded
  fullscreen      Step A (all of the above, synchronous main thread) then
                  Step B: deferred ~150 ms (2-3 compositor frames)
                  toggleFullScreen_ — never toggled while the mask still lacks
                  Titled (borderless launcher chrome re-applied in between
                  re-runs Step A).  An already-FullScreen borderless window
                  has its mask repaired in place (15 | FullScreen).
  home            returning to the Half-Screen Start Page while in native
                  fullscreen exits fullscreen FIRST; only once the FullScreen
                  bit clears does it switch back to Borderless (0), refill the
                  WKWebView edge-to-edge, restore pywebview frameless=True
                  and recenter 1040x680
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
    # Startup frame: frameless=True ONLY for the Half-Screen Start Page
    # (true borderless card); the Full-Screen Start Page is Titled at birth.
    assert "launch_fullscreen = shell_api._start_page_fullscreen()" in src
    assert "frameless=not launch_fullscreen" in src
    # Half-Screen Launcher is TRUE borderless (0); the full-size content-view
    # bit is only ever CLEARED, never OR-ed in.
    assert "NSWindowStyleMaskBorderless" in src
    assert "| NSWindowStyleMaskFullSizeContentView" not in src
    assert "setTitlebarAppearsTransparent_(True)" not in src
    assert "setTitlebarAppearsTransparent_(False)" in src
    # Step A/B fullscreen pre-flight: Titled chrome + title visible + shadow
    # + traffic lights + key/display pass, then toggleFullScreen_ on the SAME
    # main-thread turn (delay 0.0 — no 150 ms titled box paused on desktop,
    # no setFrame_display_ jump-resize).
    assert "NSWindowTitleVisible" in src
    assert "setTitleVisibility_(int(NSWindowTitleVisible))" in src
    assert "setHasShadow_(True)" in src
    assert "setFrame_display_(native.frame(), True)" not in src
    assert "makeKeyAndOrderFront_(None)" in src
    assert "displayIfNeeded" in src
    assert "_FULLSCREEN_PREFLIGHT_DELAY_S = 0.0" in src
    assert "_dispatch_ui_after" in src
    assert "_prepare_fullscreen_chrome" in src
    assert "_ensure_fullscreen_primary_behavior" in src
    assert "native.toggleFullScreen_(None)" in src
    # presentationOptions / NSMenu.setMenuBarVisible_ are NEVER touched while
    # any window is in native fullscreen (that kills the top-edge 3-dot bar).
    assert "def _any_window_fullscreen" in src
    assert "_any_window_fullscreen()" in src
    # toggle_fullscreen never rewrites _window_mode.
    assert 'self._window_mode = "workspace"' in src
    # macOS relies on NSNotificationCenter observers only (no duplicate
    # window.events.maximized/.restored wiring).
    assert 'if sys.platform != "darwin":' in src
    # pywebview's own frameless flag is flipped alongside the NSWindow chrome.
    assert "_sync_pywebview_frameless" in src
    assert "BrowserView" in src
    assert "instances" in src
    # borderless WKWebView fills the whole window (0 top inset).
    assert "_fill_content_view" in src
    # HTML5 Element Fullscreen is disabled on the WKWebView preferences so
    # WebKit never spawns a competing WKFullScreenWindowController ghost window.
    assert "_disable_webview_element_fullscreen" in src
    assert 'setValue_forKey_(False, "fullScreenEnabled")' in src
    # pywebview's NSWindow subclass is key/main-capable even at styleMask 0.
    assert "_patch_pywebview_window_host" in src
    assert "canBecomeKeyWindow" in src
    assert "canBecomeMainWindow" in src
    assert "classAddMethod" in src
    # Exit-fullscreen poll: every 40 ms up to ~1.5 s until bit 1<<14 clears.
    assert "_LAUNCHER_EXIT_POLL_INTERVAL_S = 0.04" in src
    assert "_LAUNCHER_EXIT_POLL_MAX = 38" in src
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
    records every ``_set_presentation(...)`` argument and ``window.browser_instance``
    is the fake pywebview ``BrowserView`` instance registered in
    ``BrowserView.instances`` (when the import succeeds).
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

    class WebView:
        """Fake WKWebView subview."""

        def __init__(self):
            self.frame = AppKit.NSMakeRect(0, 0, 1, 1)
            self.autoresize_mask = None

        def setFrame_(self, rect):
            self.frame = rect

        def setAutoresizingMask_(self, mask):
            self.autoresize_mask = int(mask)

    class ContentView:
        def __init__(self):
            self.needs_layout = 0
            self.layout_passes = 0
            self.frame = AppKit.NSMakeRect(0, 0, 1040, 680)
            self.autoresize_mask = None
            self.subviews_list = [WebView()]

        def bounds(self):
            f = self.frame
            return AppKit.NSMakeRect(0, 0, f.size.width, f.size.height)

        def setFrame_(self, rect):
            self.frame = rect

        def setAutoresizingMask_(self, mask):
            self.autoresize_mask = int(mask)

        def subviews(self):
            return list(self.subviews_list)

        def setNeedsLayout_(self, value):
            self.needs_layout = int(bool(value))

        def layoutSubtreeIfNeeded(self):
            self.layout_passes += 1

    class Native:
        def __init__(self):
            self.mask = 0  # borderless: created with frameless=True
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
            self.has_shadow = None
            self.title = None
            self.title_visibility = None
            self.titlebar_transparent = None
            self.tb_history = []
            self.movable_by_background = None
            self.appearance = None
            self.background = None
            self.frames = []
            self._frame = AppKit.NSMakeRect(0, 0, 1040, 680)
            self.display_calls = 0
            self.key_fronts = 0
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
            self.has_shadow = bool(value)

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
            self.key_fronts += 1

        def frame(self):
            return self._frame

        def setFrame_display_(self, rect, flag):
            self.frames.append(
                (int(rect.origin.x), int(rect.origin.y),
                 int(rect.size.width), int(rect.size.height))
            )
            self._frame = AppKit.NSMakeRect(
                rect.origin.x, rect.origin.y, rect.size.width, rect.size.height
            )

        def contentView(self):
            return self.content_view

    class FakePrefs:
        """Fake WKPreferences (records fullScreenEnabled toggles)."""

        def __init__(self):
            self.values = {}
            self.element_fullscreen_calls = []

        def setValue_forKey_(self, value, key):
            self.values[str(key)] = value

        def respondsToSelector_(self, selector):
            return selector == "setElementFullscreenEnabled:"

        def setElementFullscreenEnabled_(self, value):
            self.element_fullscreen_calls.append(bool(value))

    class FakeConfig:
        def __init__(self, prefs):
            self._prefs = prefs

        def preferences(self):
            return self._prefs

    class FakeWebView:
        """Fake WKWebView exposed on the fake pywebview BrowserView."""

        def __init__(self, prefs):
            self._config = FakeConfig(prefs)

        def configuration(self):
            return self._config

    class FakeWindow:
        def __init__(self):
            self.native = Native()
            self.restores = 0
            self.presentation_calls = []
            self.uid = "tm-test-window"
            self.frameless = True  # created with frameless=True (Half-Screen)
            self.fake_prefs = FakePrefs()
            self.browser_instance = types.SimpleNamespace(
                frameless=True, webview=FakeWebView(self.fake_prefs)
            )

    window = FakeWindow()
    api = desktop_launcher._ShellApi(None)
    api.bind(window)

    pending = []
    logs = []

    def fake_after(delay, callback):
        # Mirrors _dispatch_ui_after: a non-positive delay runs on the SAME
        # main-thread turn (no desktop pause), a positive delay is queued.
        if float(delay) <= 0.0:
            callback()
            return True
        pending.append((float(delay), callback))
        return True

    def drain():
        count = len(pending)
        for _ in range(count):
            _delay, callback = pending.pop(0)
            callback()

    browser_view_cls = None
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
        try:
            from webview.platforms.cocoa import BrowserView

            browser_view_cls = BrowserView
            BrowserView.instances[window.uid] = window.browser_instance
        except Exception:
            browser_view_cls = None
        yield api, window, pending, drain, logs
    finally:
        if browser_view_cls is not None:
            browser_view_cls.instances.pop(window.uid, None)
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

    BORDERLESS = AppKit.NSWindowStyleMaskBorderless
    TITLED = AppKit.NSWindowStyleMaskTitled
    CLOSABLE = AppKit.NSWindowStyleMaskClosable
    MINI = AppKit.NSWindowStyleMaskMiniaturizable
    RESIZABLE = AppKit.NSWindowStyleMaskResizable
    FULLSCREEN = AppKit.NSWindowStyleMaskFullScreen
    FULLSIZE = AppKit.NSWindowStyleMaskFullSizeContentView
    FS_PRIMARY = AppKit.NSWindowCollectionBehaviorFullScreenPrimary

    WORKSPACE_MASK = TITLED | CLOSABLE | MINI | RESIZABLE

    with _cocoa_env() as (api, window, pending, drain, logs):
        n = window.native

        # 1) Startup / Launcher (Half-Screen Start Page): TRUE borderless
        #    (mask 0) — zero titlebar strip, zero rounded corners, zero traffic
        #    lights; the WKWebView fills (0, 0, width, height) from y=0.
        assert api._configure_native_window(window) is True
        assert n.mask == BORDERLESS, n.mask
        assert not (n.mask & TITLED)
        assert not (n.mask & FULLSCREEN)
        assert n.title == "AIoScout"
        assert n.titlebar_transparent is False
        assert n.appearance is not None, "light Aqua appearance applied"
        assert n.background is not None, "white background applied"
        assert all(b.hidden for b in n.buttons), [b.hidden for b in n.buttons]
        assert n.display_calls >= 1
        # WKWebView (and any wrapper content view) fills the full window.
        cv = n.content_view
        assert (cv.frame.size.width, cv.frame.size.height) == (1040, 680), cv.frame
        sub = cv.subviews_list[0]
        assert (sub.frame.size.width, sub.frame.size.height) == (1040, 680), sub.frame
        # pywebview's own frameless flag is True for the borderless card.
        assert window.frameless is True
        assert window.browser_instance.frameless is True
        # WKWebView HTML5 Element Fullscreen is OFF (no WKFullScreenWindowController
        # ghost window can spawn and fight the native NSWindow fullscreen).
        assert window.fake_prefs.values.get("fullScreenEnabled") is False
        assert window.fake_prefs.values.get("elementFullscreenEnabled") is False
        assert window.fake_prefs.element_fullscreen_calls == [False]

        # 2) Half-Screen Launcher -> Open Project (Fullscreen Workspace).
        #    Step A turns the window into a real Titled window; Step B calls
        #    toggleFullScreen_ immediately on the SAME main-thread turn
        #    (delay 0.0 — no 150 ms titled box paused on the desktop, no
        #    setFrame_display_ jump-resize).
        frames_before = len(n.frames)
        display_before = n.display_calls
        key_before = n.key_fronts
        sub.frame = AppKit.NSMakeRect(0, 0, 1, 1)  # stale WKWebView frame
        assert api.enter_workspace_window() is True
        # pywebview side synced first.
        assert window.frameless is False
        assert window.browser_instance.frameless is False
        assert n.toggles == 1, "toggleFullScreen_ runs on the same main-thread turn"
        assert not pending, "no deferred desktop pause"
        step_a_mask = n.toggle_masks[-1]
        assert step_a_mask == WORKSPACE_MASK, step_a_mask
        assert step_a_mask & TITLED
        assert step_a_mask & CLOSABLE
        assert step_a_mask & MINI
        assert step_a_mask & RESIZABLE
        assert not (step_a_mask & FULLSIZE), "FullSizeContentView CLEARED"
        assert n.toggle_buttons[-1] == [(False, True)] * 3, n.toggle_buttons[-1]
        assert n.titlebar_transparent is False, "titlebar opaque"
        assert n.title_visibility == 0, "NSWindowTitleVisible"
        assert n.has_shadow is True
        assert n.collection & FS_PRIMARY, n.collection
        assert all((not b.hidden and b.enabled) for b in n.buttons)
        assert all(v is False for v in window.presentation_calls), window.presentation_calls
        # No jump-resize: the window stays at its centered 1040×680 frame.
        assert len(n.frames) == frames_before, n.frames
        # WKWebView re-framed to contentView.bounds() (below the titlebar).
        assert (sub.frame.size.width, sub.frame.size.height) == (1040, 680), sub.frame
        # makeKeyAndOrderFront + displayIfNeeded committed the titlebar.
        assert n.key_fronts > key_before, "makeKeyAndOrderFront_ missing"
        assert n.display_calls > display_before, "displayIfNeeded missing"
        assert n.content_view.layout_passes >= 1
        assert n.toggle_displays[-1] > display_before
        # traffic lights re-queried AFTER setStyleMask_ (the borderless card
        # queried them under mask 0; Step A queries them under mask 15)
        step_a_queries = [idx for m, idx in n.button_queries if m == step_a_mask]
        assert step_a_queries[:3] == [0, 1, 2], n.button_queries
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

        # 4) Explicit Launcher return: TRUE borderless card again, recentered
        #    on the visible screen (200, 110, 1040, 680) with the WKWebView
        #    filling the window edge-to-edge.
        assert api.enter_launcher_window() is True
        assert n.mask == BORDERLESS, n.mask
        assert not (n.mask & TITLED)
        assert not (n.mask & FULLSIZE)
        assert all(b.hidden for b in n.buttons)
        assert window.frameless is True
        assert window.browser_instance.frameless is True
        assert n.frames and n.frames[-1] == (200, 110, 1040, 680), n.frames[-1]
        assert (n.content_view.frame.size.width, n.content_view.frame.size.height) == (1040, 680)
        assert (sub.frame.size.width, sub.frame.size.height) == (1040, 680), sub.frame

        # Invariants across every mask transition:
        #  * FullSizeContentView is NEVER used,
        #  * a toggleFullScreen_ never happened on the borderless mask.
        assert all((m & FULLSIZE) == 0 for m in n.masks), n.masks
        assert all((m & TITLED) != 0 for m in n.toggle_masks), n.toggle_masks
        assert n.title == "AIoScout"


def test_cocoa_window_modes_keep_native_titlebar():
    if sys.platform != "darwin":
        return
    _run_cocoa_flow()


def test_cocoa_fullscreen_with_borderless_mask_is_repaired_in_place():
    """Edge case: the window already sits in NSWindowStyleMaskFullScreen while
    wearing the borderless mask -> Titled|Closable|Miniaturizable|Resizable|
    FullScreen is repaired IN PLACE, no toggle (already fullscreen), traffic
    lights + display pass applied."""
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
        # Worst case: entered the Fullscreen Space on the borderless mask with
        # the traffic lights hidden.
        n.mask = FULLSCREEN  # borderless (0) + FullScreen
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
        assert not (repaired & FULLSIZE)
        assert n.titlebar_transparent is False
        assert n.title_visibility == 0
        assert all((not b.hidden and b.enabled) for b in n.buttons)
        assert n.display_calls >= 1
        assert window.frameless is False


def test_cocoa_full_start_page_enters_fullscreen_with_titlebar():
    """Full-Screen Start Page: created frameless=False (Titled at birth),
    and its native fullscreen entry runs Step A then toggleFullScreen_ on the
    same main-thread turn."""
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
        window.frameless = False  # created frameless=False for the full page
        window.browser_instance.frameless = False
        # _on_loaded -> _configure_native_window: visible titled frame
        assert api._configure_native_window(window) is True
        assert n.mask == (TITLED | CLOSABLE | MINI | RESIZABLE), n.mask
        assert not (n.mask & FULLSIZE)
        assert n.title_visibility == 0
        assert n.titlebar_transparent is False
        # _on_loaded -> enter_launcher_window (full Start Page -> native FS)
        assert api.enter_launcher_window() is True
        assert n.toggles == 1, "toggleFullScreen_ runs on the same turn"
        assert not pending, "no deferred desktop pause"
        assert n.toggle_masks[-1] & TITLED
        assert not (n.toggle_masks[-1] & FULLSIZE)
        assert n.toggle_buttons[-1] == [(False, True)] * 3
        assert n.title_visibility == 0, "NSWindowTitleVisible before toggle"
        assert n.mask & FULLSCREEN


def test_cocoa_workspace_to_home_exits_fullscreen_before_borderless_chrome():
    """Workspace (Fullscreen) -> Home: exit fullscreen FIRST; the borderless
    1040x680 launcher card (mask 0, hidden traffic lights, WKWebView filling
    the window) is applied only after the exit animation finishes (FullScreen
    bit clears)."""
    if sys.platform != "darwin":
        return
    import AppKit

    TITLED = AppKit.NSWindowStyleMaskTitled
    CLOSABLE = AppKit.NSWindowStyleMaskClosable
    MINI = AppKit.NSWindowStyleMaskMiniaturizable
    RESIZABLE = AppKit.NSWindowStyleMaskResizable
    FULLSCREEN = AppKit.NSWindowStyleMaskFullScreen

    WORKSPACE_MASK = TITLED | CLOSABLE | MINI | RESIZABLE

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
        assert pending and abs(pending[0][0] - 0.04) < 1e-6, pending
        # Never switch to borderless while the FullScreen bit is still set
        # (changing the mask inside the Space breaks macOS Spaces).
        assert n.mask & FULLSCREEN
        assert n.mask & TITLED
        assert n.mask != 0

        # The exit poll keeps waiting while the animation is still running.
        for _ in range(3):
            drain()
            assert n.mask & FULLSCREEN
            assert n.mask & TITLED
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
        assert n.mask == 0, n.mask
        assert window.frameless is True
        assert window.browser_instance.frameless is True
        assert all(b.hidden for b in n.buttons)
        assert n.frames and n.frames[-1] == (200, 110, 1040, 680), n.frames[-1]
        cv = n.content_view
        assert (cv.frame.size.width, cv.frame.size.height) == (1040, 680)
        assert (cv.subviews_list[0].frame.size.width, cv.subviews_list[0].frame.size.height) == (1040, 680)


def test_cocoa_duplicate_enter_request_does_not_double_toggle_or_remask():
    """A second Open Project while AppKit is still animating the enter must
    not re-apply the mask or issue a second toggleFullScreen_ — either would
    cancel the Fullscreen Space."""
    if sys.platform != "darwin":
        return
    import AppKit

    TITLED = AppKit.NSWindowStyleMaskTitled
    CLOSABLE = AppKit.NSWindowStyleMaskClosable
    MINI = AppKit.NSWindowStyleMaskMiniaturizable
    RESIZABLE = AppKit.NSWindowStyleMaskResizable
    FULLSCREEN = AppKit.NSWindowStyleMaskFullScreen

    WORKSPACE_MASK = TITLED | CLOSABLE | MINI | RESIZABLE

    with _cocoa_env() as (api, window, pending, drain, logs):
        n = window.native
        assert api._configure_native_window(window) is True
        # AppKit fullscreen entry is async: toggleFullScreen_ starts the
        # animation and the FullScreen bit is not set until it finishes.
        n.auto_toggle_fullscreen = False
        assert api.enter_workspace_window() is True
        assert n.toggles == 1, "Step B toggleFullScreen_ runs on the same turn"
        assert n.mask == WORKSPACE_MASK
        assert not pending
        # Duplicate request while the enter animation is in flight -> neither
        # re-masks nor toggles again.
        assert api.enter_workspace_window() is True
        assert n.toggles == 1, "must not re-toggle while entering"
        assert n.mask == WORKSPACE_MASK
        assert not pending

        # Enter notification settles the transition.
        n.mask |= FULLSCREEN
        n.masks.append(n.mask)
        api.on_window_entered_fullscreen()
        assert api._fullscreen_enter_mode is None
        # Once settled, another enter request sees the FullScreen bit -> no
        # toggle either.
        assert api.enter_workspace_window() is True
        assert n.toggles == 1
        assert n.mask & FULLSCREEN


def test_cocoa_toggle_fullscreen_on_uses_step_a_b_and_off_exits():
    """Ctrl+Cmd+F (View > Toggle Full Screen) in a windowed workspace:
    turning ON runs Step A + Step B on the same turn; turning OFF exits the
    Space without re-toggling and without going borderless.  The window mode
    stays "workspace" throughout."""
    if sys.platform != "darwin":
        return
    import AppKit

    TITLED = AppKit.NSWindowStyleMaskTitled
    CLOSABLE = AppKit.NSWindowStyleMaskClosable
    MINI = AppKit.NSWindowStyleMaskMiniaturizable
    RESIZABLE = AppKit.NSWindowStyleMaskResizable
    FULLSCREEN = AppKit.NSWindowStyleMaskFullScreen

    WORKSPACE_MASK = TITLED | CLOSABLE | MINI | RESIZABLE

    with _cocoa_env() as (api, window, pending, drain, logs):
        n = window.native
        assert api._configure_native_window(window) is True
        assert api.enter_workspace_window() is True
        # Green-button exit into a windowed workspace.
        n.mask &= ~FULLSCREEN
        n.masks.append(n.mask)
        api.on_window_restored()
        assert n.mask == WORKSPACE_MASK
        toggles_before = n.toggles

        # Toggle ON: Step A + toggleFullScreen_ on the same turn.
        assert api.toggle_fullscreen() is True
        assert api._window_mode == "workspace"
        assert n.toggles == toggles_before + 1
        assert not pending
        assert n.toggle_masks[-1] == WORKSPACE_MASK
        assert n.toggle_buttons[-1] == [(False, True)] * 3
        assert n.mask & FULLSCREEN

        # Toggle OFF: exits via toggleFullScreen_, keeps the visible Titled
        # chrome while exiting; mode stays "workspace".
        n.auto_toggle_fullscreen = False
        assert api.toggle_fullscreen() is True
        assert api._window_mode == "workspace"
        assert n.toggles == toggles_before + 2
        assert n.mask & TITLED
        assert n.mask & FULLSCREEN


def test_cocoa_toggle_fullscreen_on_launcher_keeps_launcher_mode():
    """[⛶] on the Start Page must NEVER set _window_mode='workspace':
    toggling back to Half Screen returns to the Borderless 1040x680 card,
    not the titled Workspace style (which left 🔴🟡🟢 AIoScout on the card)."""
    if sys.platform != "darwin":
        return
    import AppKit

    TITLED = AppKit.NSWindowStyleMaskTitled
    CLOSABLE = AppKit.NSWindowStyleMaskClosable
    MINI = AppKit.NSWindowStyleMaskMiniaturizable
    RESIZABLE = AppKit.NSWindowStyleMaskResizable
    FULLSCREEN = AppKit.NSWindowStyleMaskFullScreen

    WORKSPACE_MASK = TITLED | CLOSABLE | MINI | RESIZABLE

    with _cocoa_env() as (api, window, pending, drain, logs):
        n = window.native
        assert api._configure_native_window(window) is True
        assert api._window_mode == "launcher"
        # Toggle ON from the Half-Screen Start Page -> fullscreen, mode kept.
        assert api.toggle_fullscreen() is True
        assert api._window_mode == "launcher", "toggle must not change mode"
        assert n.toggles == 1
        assert n.toggle_masks[-1] == WORKSPACE_MASK
        assert n.mask & FULLSCREEN
        # Toggle OFF: exit fullscreen (async), then Borderless 1040x680 card.
        n.auto_toggle_fullscreen = False
        assert api.toggle_fullscreen() is True
        assert api._window_mode == "launcher"
        assert n.toggles == 2
        assert pending and abs(pending[0][0] - 0.04) < 1e-6, pending
        for _ in range(3):
            drain()
            assert n.mask & FULLSCREEN and (n.mask & TITLED)
        n.mask &= ~FULLSCREEN
        n.masks.append(n.mask)
        api.on_window_restored()
        drain()
        assert n.mask == 0, "Half-Screen Start Page must be Borderless (0)"
        assert api._window_mode == "launcher"
        assert all(b.hidden for b in n.buttons)
        assert window.frameless is True


def test_cocoa_html5_element_fullscreen_disabled_on_webview():
    """WKWebView HTML5 Element Fullscreen (fullScreenEnabled) is switched off
    so WebKit never spawns a competing WKFullScreenWindowController window
    (the ghost box + missing 3-dot titlebar until Esc)."""
    if sys.platform != "darwin":
        return
    with _cocoa_env() as (api, window, pending, drain, logs):
        assert api._disable_webview_element_fullscreen(window) is True
        prefs = window.fake_prefs
        assert prefs.values.get("fullScreenEnabled") is False
        assert prefs.values.get("elementFullscreenEnabled") is False
        assert prefs.element_fullscreen_calls == [False], prefs.element_fullscreen_calls
        assert getattr(window, "_aioscout_fs_disabled", False) is True
        # idempotent — a second call is a no-op
        assert api._disable_webview_element_fullscreen(window) is True
        assert prefs.element_fullscreen_calls == [False]


def test_cocoa_borderless_window_is_key_and_main_capable():
    """pywebview's NSWindow subclass returns True for both canBecomeKeyWindow
    and canBecomeMainWindow even with NSWindowStyleMaskBorderless (0), so
    <input> typing and focus work on the Half-Screen Start Page."""
    if sys.platform != "darwin":
        return
    import AppKit
    from webview.platforms.cocoa import BrowserView

    assert desktop_launcher._patch_pywebview_window_host() is True
    w = BrowserView.WindowHost.alloc().initWithContentRect_styleMask_backing_defer_(
        AppKit.NSMakeRect(0, 0, 1040, 680), 0, AppKit.NSBackingStoreBuffered, False
    )
    w.setReleasedWhenClosed_(False)
    assert int(w.styleMask()) == 0, "borderless"
    assert w.canBecomeKeyWindow() is True
    assert w.canBecomeMainWindow() is True


def test_cocoa_launcher_exit_poll_interval_and_budget():
    """While the macOS exit-fullscreen animation runs (~0.5-0.7 s) the mask
    stays Titled; the main-thread poll ticks every 40 ms for at most ~1.5 s
    and never strips to borderless inside the Fullscreen Space."""
    if sys.platform != "darwin":
        return
    import AppKit

    TITLED = AppKit.NSWindowStyleMaskTitled
    FULLSCREEN = AppKit.NSWindowStyleMaskFullScreen

    with _cocoa_env() as (api, window, pending, drain, logs):
        n = window.native
        assert api._configure_native_window(window) is True
        assert api.enter_workspace_window() is True
        drain()  # Step B toggleFullScreen_
        assert n.mask & FULLSCREEN

        n.auto_toggle_fullscreen = False
        assert api.enter_launcher_window() is True
        assert pending and abs(pending[0][0] - 0.04) < 1e-6, pending
        polls = 0
        while pending and polls < 200:
            drain()
            polls += 1
            assert n.mask & FULLSCREEN
            assert n.mask & TITLED, "never stripped while still fullscreen"
        assert polls <= desktop_launcher._ShellApi._LAUNCHER_EXIT_POLL_MAX + 2, polls
        assert polls >= 30, polls
        assert not pending, "poll stops after the ~1.5 s budget"
        assert any("timed out" in str(m) for m in logs), logs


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
    """Half-Screen Start Page -> frameless=True (true borderless card, so the
    WKWebView fills the window from y=0 and pywebview keeps keyboard input);
    Full-Screen Start Page -> frameless=False (Titled at birth)."""
    half = _run_direct_ui_captured("half")
    assert half.get("title") == "AIoScout", half.get("title")
    kw = half.get("kwargs") or {}
    assert kw.get("frameless") is True, (
        "Half-Screen Start Page -> false borderless card at startup", kw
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
