from __future__ import annotations

import argparse
import contextlib
import json
import multiprocessing
import os
import socket
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path


def _resource_path(rel_path: str) -> Path:
    if hasattr(sys, "_MEIPASS"):
        return (Path(getattr(sys, "_MEIPASS")) / rel_path).resolve()
    return (Path(__file__).resolve().parent / rel_path).resolve()


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_http_ready(url: str, timeout_s: float = 25.0) -> None:
    deadline = time.time() + timeout_s
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if 200 <= resp.status < 500:
                    return
        except Exception as e:
            last_err = e
        time.sleep(0.25)
    raise RuntimeError(f"Streamlit not ready: {url} ({last_err})")


def _app_data_dir() -> Path:
    env_override = os.getenv("TFLITE_TRAINING_DATA_DIR")
    if env_override:
        return Path(env_override).expanduser().resolve()
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif os.name == "nt":
        base = Path(os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming")))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share")))
    return (base / "TFLiteTraining").resolve()


def _prepare_log_file() -> str:
    """Return a writable log path; fall back to /tmp if the app-data dir fails."""
    candidates = []
    try:
        candidates.append(str((_app_data_dir() / "logs" / "streamlit.log").resolve()))
    except Exception:
        pass
    candidates.append(str((Path(tempfile.gettempdir()) / "TFLiteTraining" / "logs" / "streamlit.log").resolve()))
    for log_path in candidates:
        try:
            p = Path(log_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch(exist_ok=True)
            return str(p)
        except Exception:
            continue
    # Absolute last resort — stderr
    return ""


def _configure_multiprocessing_executable() -> None:
    if sys.platform != "darwin":
        return
    if not getattr(sys, "frozen", False):
        return
    helper = Path(sys.executable).with_name("TFLiteTrainingConsole")
    if helper.exists():
        multiprocessing.set_executable(str(helper))


def _raise_fd_limit() -> None:
    target = 4096
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        desired_soft = max(soft, target)
        desired_hard = max(hard, desired_soft)
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (desired_soft, desired_hard))
        except Exception:
            new_soft = min(desired_soft, hard)
            if new_soft != soft:
                resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft, hard))
        return
    except Exception:
        pass

    try:
        import ctypes
        import ctypes.util

        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
        RLIMIT_NOFILE = 8

        class Rlimit(ctypes.Structure):
            _fields_ = [("rlim_cur", ctypes.c_uint64), ("rlim_max", ctypes.c_uint64)]

        rlim = Rlimit(0, 0)
        if libc.getrlimit(RLIMIT_NOFILE, ctypes.byref(rlim)) != 0:
            return
        rlim.rlim_cur = min(max(int(rlim.rlim_cur), target), int(rlim.rlim_max))
        libc.setrlimit(RLIMIT_NOFILE, ctypes.byref(rlim))
    except Exception:
        return


def _run_streamlit_server(port: int, log_path: str) -> None:
    import traceback

    _raise_fd_limit()

    from streamlit.web import bootstrap

    try:
        base_dir = _app_data_dir()
        base_dir.mkdir(parents=True, exist_ok=True)
        os.chdir(str(base_dir))
    except Exception:
        pass

    app_py = _resource_path("app.py")
    os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    os.environ.setdefault("STREAMLIT_GLOBAL_DEVELOPMENT_MODE", "false")
    os.environ["STREAMLIT_SERVER_FILE_WATCHER_TYPE"] = "poll"

    flag_options = {
        "global_developmentMode": False,
        "server_headless": True,
        "server_fileWatcherType": "poll",
        "server_runOnSave": False,
        "server_port": port,
        "server_address": "127.0.0.1",
        "browser_gatherUsageStats": False,
        "browser_serverPort": port,
        "browser_serverAddress": "127.0.0.1",
    }

    if not log_path:
        log_path = _prepare_log_file()
    if log_path:
        log_file = Path(log_path)
    else:
        log_file = (Path(tempfile.gettempdir()) / "TFLiteTraining" / "logs" / "streamlit.log").resolve()
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.touch(exist_ok=True)
    import signal as _signal

    def _on_terminate_signal(signum, frame):
        # Window closed → the launcher calls proc.terminate() → SIGTERM.
        # The default handler would kill this process WITHOUT running
        # atexit, so the camera bridge would never release its
        # AVCaptureSessions (camera stays claimed, pthread trap on
        # finalization).  Release them here while the interpreter is fully
        # alive, then exit normally so every other atexit handler
        # (controller / server / serial cleanup) runs too.
        try:
            import mac_camera

            mac_camera.shutdown_all_caps(wait_s=0.2)
        except Exception:
            pass
        sys.exit(0)

    _signal.signal(_signal.SIGTERM, _on_terminate_signal)
    _signal.signal(_signal.SIGINT, _on_terminate_signal)

    with log_file.open("a", encoding="utf-8") as f:
        try:
            import resource

            f.write(f"[TFLiteTraining] RLIMIT_NOFILE={resource.getrlimit(resource.RLIMIT_NOFILE)}\n")
            f.flush()
        except Exception:
            pass
        with contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
            try:
                bootstrap.load_config_options(flag_options=flag_options)
                try:
                    from streamlit import config as st_config

                    f.write(f"[TFLiteTraining] server.fileWatcherType={st_config.get_option('server.fileWatcherType')}\n")
                    f.flush()
                except Exception:
                    pass
                bootstrap.run(str(app_py), False, [], flag_options)
            except Exception:
                f.write(traceback.format_exc())
                f.write("\n")
                f.flush()
                raise


_LAYOUT_REFRESH_JS = r"""
(() => {
  const refreshTarget = (win) => {
    if (!win) return;
    try { win.dispatchEvent(new Event('resize')); } catch (e) {}
    try { win.dispatchEvent(new Event('orientationchange')); } catch (e) {}
    try { if (typeof win.scheduleLayoutResync === 'function') win.scheduleLayoutResync(); } catch (e) {}
    try { if (typeof win.queueFrameHeightSync === 'function') win.queueFrameHeightSync(); } catch (e) {}
    try { if (typeof win.syncFrameHeight === 'function') win.syncFrameHeight(); } catch (e) {}
  };
  refreshTarget(window);
  try {
    document.querySelectorAll('iframe').forEach((frame) => {
      try { refreshTarget(frame.contentWindow); } catch (e) {}
    });
  } catch (e) {}
  return true;
})();
"""


def _schedule_window_layout_refresh(window: "webview.Window", reason: str = "") -> None:
    def _run_once(delay_s: float) -> None:
        def _inner() -> None:
            try:
                _dispatch_ui(lambda: window.evaluate_js(_LAYOUT_REFRESH_JS))
            except Exception:
                pass

        timer = threading.Timer(delay_s, _inner)
        timer.daemon = True
        timer.start()

    for delay_s in (0.0, 0.12, 0.35, 0.8):
        _run_once(delay_s)


_LAST_NATIVE_NUDGE_AT = 0.0


def _maybe_native_resize_nudge(window: "webview.Window", reason: str = "") -> bool:
    global _LAST_NATIVE_NUDGE_AT
    reason_s = str(reason or "")
    if reason_s.startswith("resized:"):
        return False
    if not (reason_s.startswith("image-project-mount") or reason_s in {"shown", "loaded", "startup", "open-project"}):
        return False
    now = time.time()
    if (now - float(_LAST_NATIVE_NUDGE_AT or 0.0)) < 1.2:
        return False
    resize_fn = getattr(window, "resize", None)
    width = int(getattr(window, "width", 0) or 0)
    height = int(getattr(window, "height", 0) or 0)
    if not callable(resize_fn) or width < 300 or height < 300:
        return False
    def _nudge() -> None:
        try:
            resize_fn(width + 1, height + 1)
            time.sleep(0.03)
            resize_fn(width, height)
        except Exception:
            pass

    _LAST_NATIVE_NUDGE_AT = now
    return _dispatch_ui(_nudge)


def _force_exit(code: int = 0) -> None:
    """Terminate the app without Python shutdown hooks hanging on webview."""
    os._exit(int(code))


def _dispatch_ui(callback) -> bool:
    """Run a window mutation on the Cocoa main thread, never synchronously.

    A pywebview.api method runs on the JS-bridge thread.  Calling AppKit /
    NSWindow directly from there while WebKit waits for the bridge can
    deadlock the UI (beachball).  PyObjCTools.AppHelper.callAfter is the
    non-blocking main-queue hop; dispatch_sync is deliberately never used.
    """
    if sys.platform == "darwin":
        # Already on the Cocoa main thread (e.g. a window event or a test)?
        # Call directly; AppHelper.callAfter would queue a callback that only
        # runs when the main loop is idle.
        try:
            import threading

            if threading.current_thread() is threading.main_thread():
                callback()
                return True
        except Exception:
            pass
        try:
            from PyObjCTools import AppHelper

            AppHelper.callAfter(callback)
            return True
        except Exception:
            pass
    try:
        callback()
        return True
    except Exception:
        return False


_WINDOW_HOST_KEY_PATCHED = False


def _patch_pywebview_window_host() -> bool:
    """Make pywebview's NSWindow subclass key/main-capable when borderless.

    The Half-Screen Start Page is a true ``NSWindowStyleMaskBorderless`` (0)
    NSWindow.  A plain borderless NSWindow reports ``canBecomeMainWindow ==
    NO`` and pywebview's ``BrowserView.WindowHost`` only overrides
    ``canBecomeKeyWindow`` (``self.focus``).  Patch the ObjC class so BOTH
    ``canBecomeKeyWindow`` and ``canBecomeMainWindow`` return True even when
    ``styleMask == 0`` — keyboard typing in ``<input>`` fields (e.g. the
    "New Project" name) and key/main-window focus stay fully functional on
    the borderless card.

    Idempotent: runs once per process.  Silent no-op off macOS / when the
    pywebview Cocoa backend is not importable.
    """
    global _WINDOW_HOST_KEY_PATCHED
    if _WINDOW_HOST_KEY_PATCHED:
        return True
    if sys.platform != "darwin":
        return False
    try:
        import objc
        from webview.platforms.cocoa import BrowserView

        def _can_become_key(self):
            return True

        def _can_become_main(self):
            return True

        cls = BrowserView.WindowHost
        sig = objc.typedSelector(b"B@:")  # ObjC method signature: BOOL (self, _cmd)
        for selector, fn in (
            (b"canBecomeKeyWindow", _can_become_key),
            (b"canBecomeMainWindow", _can_become_main),
        ):
            try:
                objc.classAddMethod(cls, selector, sig(fn))
            except Exception:
                pass
        _WINDOW_HOST_KEY_PATCHED = True
        return True
    except Exception:
        return False


def _dispatch_ui_after(delay_s: float, callback) -> bool:
    """Run ``callback`` on the Cocoa main thread after ``delay_s`` seconds.

    ``AppHelper.callLater`` posts a delayed selector onto the main run loop
    (thread-safe).  A non-positive delay runs the callback immediately on the
    main thread (``_dispatch_ui`` — the same main-thread turn) so fullscreen
    entry can commit the Titled style mask + display and call
    ``toggleFullScreen:`` with NO visible intermediate titled window sitting
    on the desktop.
    """
    delay_s = max(0.0, float(delay_s))
    if delay_s <= 0.0:
        return _dispatch_ui(callback)
    if sys.platform == "darwin":
        try:
            from PyObjCTools import AppHelper

            AppHelper.callLater(delay_s, callback)
            return True
        except Exception:
            pass
    timer = threading.Timer(delay_s, lambda: _dispatch_ui(callback))
    timer.daemon = True
    timer.start()
    return True


class _ShellApi:
    # Step A (turn the borderless launcher card into a real Titled window —
    # mask, titlebar, traffic lights, makeKeyAndOrderFront, displayIfNeeded)
    # commits synchronously on the main thread and Step B invokes
    # toggleFullScreen_ immediately on the SAME main-thread turn (0.0 s — no
    # visible intermediate titled window paused on the desktop, which showed
    # as a ghost rectangle behind the fullscreen animation).  The 3-dot
    # slide-down bar now depends on NOT clobbering AppKit's fullscreen
    # presentationOptions / menu-bar state (see _set_presentation).
    _FULLSCREEN_PREFLIGHT_DELAY_S = 0.0
    # Poll interval while waiting for a native Fullscreen Space exit
    # animation to finish before applying the borderless launcher chrome:
    # the macOS exit animation takes ~0.5–0.7 s, so poll every 40 ms for up
    # to ~1.5 s until the NSWindowStyleMaskFullScreen bit (1 << 14) clears.
    _LAUNCHER_EXIT_POLL_INTERVAL_S = 0.04
    _LAUNCHER_EXIT_POLL_MAX = 38  # ~1.5 s

    # NOTE: the window/controller references MUST stay private (leading
    # underscore).  pywebview's inject_pywebview() walks every public
    # attribute of the js_api object to expose nested methods; a public
    # `window` attribute makes it recurse through Window -> native WinForms
    # form -> the whole .NET/WebView2 object graph from a non-UI thread at
    # every launch.  On Windows that froze the app for many seconds
    # (occasionally deadlocking it — "not responding") and filled stderr
    # with "Error while processing window.native..." lines.
    def __init__(self, controller=None) -> None:
        self._window = None
        self._controller = controller
        self._compact_size = (1040, 680)
        self._window_mode = "launcher"
        self._drag_origin = None
        self._menu_target = None
        self._resize_edge = None
        self._resize_frame = None
        # Native fullscreen transitions are async in AppKit: remember an
        # in-flight enter (per window mode) / exit so a duplicate request
        # cannot issue a second toggleFullScreen_ and cancel the first.
        self._fullscreen_enter_mode = None
        self._fullscreen_exit_mode = None

    def bind(self, window: "webview.Window") -> None:
        self._window = window

    def quit_app(self) -> bool:
        """Expose `window.pywebview.api.quit_app()` to the custom × button.

        Destroys the window, releases camera/serial/server threads, and
        hard-exits the process so no background controller survives.
        """
        window = self._window
        if window is not None:
            # destroy() is an NSWindow operation; run it on the Cocoa main
            # thread, never on the JS-bridge thread that called this method.
            _dispatch_ui(lambda: window.destroy())

        if self._controller is not None:
            try:
                self._controller.release_all_resources()
            except Exception:
                pass
        # The window event may already exit; this is the guaranteed path for
        # a WKWebView callback thread that never returns to the main loop.
        threading.Timer(0.1, _force_exit).start()
        return True

    def _win_dpi_scale(self) -> float:
        """Logical-to-physical factor pywebview's WinForms backend uses.

        pywebview's winforms ``move`` / ``resize`` multiply their arguments
        by ``GetDpiForWindow(hwnd) / 96`` (and ``get_position`` / ``get_size``
        divide by it), so every coordinate handed to ``window.move`` /
        ``window.resize`` is a logical (96-DPI) pixel.  ``webview.screens``
        reports the display rectangles in *physical* pixels in a DPI-aware
        process, so they must be divided by this factor first — passing them
        through unscaled put the window at ``scale × centre`` (bottom-right,
        cut off at 150 % scaling).
        """
        try:
            import ctypes

            window = self._window
            native = getattr(window, "native", None) if window is not None else None
            hwnd = int(native.Handle.ToInt32()) if native is not None else 0
            if hwnd:
                dpi = int(ctypes.windll.user32.GetDpiForWindow(hwnd))
                if dpi > 0:
                    return dpi / 96.0
        except Exception:
            pass
        return 1.0

    def _win_screen_rects(self):
        """(full, work) display rectangles in logical px: (x, y, width, height).

        ``webview.screens[0]`` reports the display bounds in physical pixels
        on Windows (the process is DPI-aware) and ``Screen.frame`` is the
        WinForms WorkingArea (taskbar excluded) in the same physical pixels.
        Both are divided by the window's DPI scale so they can be passed
        straight to ``window.move`` / ``window.resize``.
        """
        import webview as _webview

        screen = _webview.screens[0]
        scale = self._win_dpi_scale() or 1.0
        full = (
            float(getattr(screen, "x", 0) or 0),
            float(getattr(screen, "y", 0) or 0),
            float(getattr(screen, "width", 1440) or 1440),
            float(getattr(screen, "height", 900) or 900),
        )
        work = full
        frame = getattr(screen, "frame", None)
        if frame is not None:
            try:
                candidate = (
                    float(frame.X),
                    float(frame.Y),
                    float(frame.Width),
                    float(frame.Height),
                )
                if candidate[2] > 0 and candidate[3] > 0:
                    work = candidate
            except Exception:
                pass
        return tuple(v / scale for v in full), tuple(v / scale for v in work)

    def _visible_screen_rect(self):
        """(x, y, width, height) of the active display's usable area.

        macOS: Cocoa bottom-left points (bottom-origin y, like AppKit).
        Windows: top-origin logical pixels — exactly what ``window.move`` /
        ``window.resize`` expect (see ``_win_dpi_scale``).
        """
        if sys.platform == "darwin":
            try:
                from AppKit import NSScreen

                frame = NSScreen.mainScreen().visibleFrame()
                return (
                    int(frame.origin.x),
                    int(frame.origin.y),
                    int(frame.size.width),
                    int(frame.size.height),
                )
            except Exception:
                pass
        if os.name == "nt":
            try:
                _full, work = self._win_screen_rects()
                return tuple(int(round(v)) for v in work)
            except Exception:
                pass
        try:
            import webview as _webview

            screen = _webview.screens[0]
            return (
                int(getattr(screen, "x", 0) or 0),
                int(getattr(screen, "y", 0) or 0),
                int(getattr(screen, "width", 1440) or 1440),
                int(getattr(screen, "height", 900) or 900),
            )
        except Exception:
            return None

    def _full_screen_rect(self):
        """(x, y, width, height) of the whole display, menu bar/Dock included.

        Same coordinate spaces as ``_visible_screen_rect``.
        """
        if sys.platform == "darwin":
            try:
                from AppKit import NSScreen

                frame = NSScreen.mainScreen().frame()
                return (
                    int(frame.origin.x),
                    int(frame.origin.y),
                    int(frame.size.width),
                    int(frame.size.height),
                )
            except Exception:
                pass
        if os.name == "nt":
            try:
                full, _work = self._win_screen_rects()
                return tuple(int(round(v)) for v in full)
            except Exception:
                pass
        try:
            import webview as _webview

            screen = _webview.screens[0]
            return (
                int(getattr(screen, "x", 0) or 0),
                int(getattr(screen, "y", 0) or 0),
                int(getattr(screen, "width", 1440) or 1440),
                int(getattr(screen, "height", 900) or 900),
            )
        except Exception:
            return self._visible_screen_rect()

    def _start_page_fullscreen(self) -> bool:
        """Global Settings → Start Page: True when the launcher fills the
        display instead of the centered 1040×680 half-screen card."""
        try:
            from record_controller import _load_global_settings

            value = str(_load_global_settings().get("startPage") or "half").strip().lower()
            return value in {"full", "fullscreen", "full_screen"}
        except Exception:
            return False

    @staticmethod
    def _any_window_fullscreen() -> bool:
        """True when any NSWindow of the app is in a native Fullscreen Space."""
        if sys.platform != "darwin":
            return False
        try:
            from AppKit import NSApplication, NSWindowStyleMaskFullScreen

            app = NSApplication.sharedApplication()
            if app is None:
                return False
            try:
                windows = app.windows() or []
            except Exception:
                windows = []
            fullscreen_bit = int(NSWindowStyleMaskFullScreen)
            for win in windows:
                try:
                    if int(win.styleMask()) & fullscreen_bit:
                        return True
                except Exception:
                    continue
            return False
        except Exception:
            return False

    @staticmethod
    def _set_presentation(fullscreen: bool = False) -> None:
        """Reset AppKit presentation options — ONLY strictly in windowed mode.

        While an NSWindow is in a native Fullscreen Space, AppKit owns
        ``presentationOptions()`` (``NSApplicationPresentationFullScreen |
        AutoHideMenuBar | AutoHideDock``).  Calling
        ``setPresentationOptions_(NSApplicationPresentationDefault)`` (0) in
        that state WIPES OUT ``AutoHideMenuBar`` / ``FullScreen`` — which
        kills the top-edge 3-dot menu-bar/titlebar auto-reveal on the first
        fullscreen entry (it only comes back after Esc -> re-entering
        fullscreen or an app switch).

        So: if ANY window is in native fullscreen — or the app's current
        presentationOptions carry the FullScreen bit — DO NOT touch them.
        In windowed mode, only reset when stale kiosk bits are actually set.
        """
        if sys.platform != "darwin":
            return
        try:
            from AppKit import (
                NSApplication,
                NSApplicationPresentationDefault,
                NSApplicationPresentationFullScreen,
            )
        except Exception:
            return
        try:
            if fullscreen or _ShellApi._any_window_fullscreen():
                return
            app = NSApplication.sharedApplication()
            if app is None:
                return
            try:
                current = int(app.presentationOptions())
            except Exception:
                current = 0
            # Never clear a fullscreen presentation state.
            if current & int(NSApplicationPresentationFullScreen):
                return
            # Windowed + already at default (0): nothing stuck, do not call.
            if current == int(NSApplicationPresentationDefault):
                return
            options = int(NSApplicationPresentationDefault)
            app.setPresentationOptions_(options)
            _direct_log(f"presentation options={options}")
        except Exception as exc:
            _direct_log(f"presentation options failed: {exc}")

    @staticmethod
    def _show_system_menu_bar(label: str = "") -> None:
        """Force the macOS menu bar visible — NEVER inside a Fullscreen Space.

        ``NSMenu.setMenuBarVisible_(True)`` while a window is in native
        fullscreen corrupts AppKit's fullscreen menu-bar auto-reveal
        controller (the top-edge slide-down 3-dot bar stops appearing until
        Esc + re-entering fullscreen).  Only apply it while windowed.
        """
        if sys.platform != "darwin":
            return
        try:
            if _ShellApi._any_window_fullscreen():
                return
            from AppKit import NSMenu

            NSMenu.setMenuBarVisible_(True)
            if label:
                _direct_log(f"menu bar visible · {label}")
        except Exception as exc:
            _direct_log(f"menu bar visible failed: {exc}")

    @staticmethod
    def _apply_titlebar_appearance(native) -> None:
        """Light (Aqua) native titlebar + white window background.

        Matches the shell's light `--canvas` (#ffffff) so the real OS
        titlebar strip blends with the page instead of showing a dark/transparent
        overlay.
        """
        try:
            from AppKit import NSAppearance, NSColor

            try:
                from AppKit import NSAppearanceNameAqua as _aqua
            except Exception:
                _aqua = "NSAppearanceNameAqua"
            appearance = NSAppearance.appearanceNamed_(_aqua)
            if appearance is not None:
                native.setAppearance_(appearance)
            native.setBackgroundColor_(NSColor.whiteColor())
        except Exception:
            pass

    @staticmethod
    def _apply_launcher_style(native) -> None:
        """True Borderless (``NSWindowStyleMaskBorderless``, 0) Half-Screen card.

        The Half-Screen Start Page is a pure rectangular 1040×680 card:
        ZERO top white strip, ZERO rounded titlebar, ZERO traffic lights.
        A Titled window forces a 32pt contentLayoutRect inset (the WKWebView
        sits below the titlebar) plus macOS's rounded top corners, so the
        launcher must be genuinely borderless and the WKWebView must fill
        (0, 0, width, height) edge-to-edge.

        Keyboard input stays intact: pywebview's cocoa backend subclasses
        NSWindow (``BrowserView.WindowHost`` -> ``canBecomeKeyWindow``) — the
        window is created with ``frameless=True`` for the Half-Screen Start
        Page, so ``<input>`` fields (e.g. the "New Project" name) stay typable
        on the borderless window.

        The FIRST fullscreen entry is NOT done from this mask: see
        ``_prepare_fullscreen_chrome`` — it turns the borderless window into a
        real Titled window IN WINDOWED SPACE (mask, opaque titlebar, traffic
        lights, WKWebView re-framed, makeKeyAndOrderFront, displayIfNeeded)
        and only calls ``toggleFullScreen:`` ~150 ms later, after the
        WindowServer has registered the real titlebar container.

        Never applied inside a Fullscreen Space (the mask must only change
        once the exit animation has completed — see ``_finish_launcher_restore``).
        """
        if native is None:
            return
        # Never apply the launcher chrome inside a Fullscreen Space — the
        # mask must only change once the exit animation has completed
        # (see _finish_launcher_restore).
        try:
            from AppKit import NSWindowStyleMaskFullScreen as _fullscreen

            if int(native.styleMask()) & int(_fullscreen):
                _direct_log("launcher style deferred: still in native fullscreen")
                return
        except Exception:
            pass
        try:
            from AppKit import NSWindowStyleMaskBorderless as _borderless
        except Exception:
            try:
                from AppKit import NSBorderlessWindowMask as _borderless
            except Exception:
                _borderless = 0

        # Borderless (int 0): no native titlebar strip, no rounded top
        # corners, no traffic lights — the WKWebView fills the entire
        # 1040×680 frame from y=0.
        try:
            native.setStyleMask_(int(_borderless))
        except Exception:
            pass
        try:
            native.setTitle_("AIoScout")
        except Exception:
            pass
        try:
            native.setTitlebarAppearsTransparent_(False)
        except Exception:
            pass
        try:
            native.setOpaque_(True)
        except Exception:
            pass
        try:
            native.setHasShadow_(True)
        except Exception:
            pass
        _ShellApi._apply_titlebar_appearance(native)
        _ShellApi._set_standard_window_buttons(native, False)
        # Square corners: macOS 11+ WindowServer rounds titled windows, and
        # the borderless card must stay a pure 0.0-radius rectangle.  Zero the
        # contentView (and its superview, when present) CALayer corner radius
        # and clip to bounds.
        try:
            view = native.contentView()
            if view is not None:
                view.setWantsLayer_(True)
                layer = view.layer()
                if layer is not None:
                    layer.setCornerRadius_(0.0)
                    layer.setMasksToBounds_(True)
                try:
                    superview = view.superview()
                    if superview is not None:
                        superview.setWantsLayer_(True)
                        slayer = superview.layer()
                        if slayer is not None:
                            slayer.setCornerRadius_(0.0)
                except Exception:
                    pass
        except Exception:
            pass
        try:
            layer = native.layer()
            if layer is not None:
                layer.setCornerRadius_(0.0)
        except Exception:
            pass
        # Content view (the WKWebView) fills the whole borderless window.
        _ShellApi._fill_content_view(native)
        try:
            native.displayIfNeeded()
        except Exception:
            pass

    @staticmethod
    def _apply_workspace_style(native) -> None:
        """Real native titled, resizable window — content BELOW the titlebar.

        Workspace mode (and the Full-Screen Start Page) shows the REAL native
        white titlebar that houses the red / yellow / green traffic lights.
        The old mask added the full-size content-view style bit (1 << 15) with
        a transparent titlebar: the webview then filled the whole window and
        the traffic lights floated directly over the HTML's top-left
        #btnReturnHome / #btnSystemMenu buttons whenever the window was
        un-maximized.  Here that bit is explicitly CLEARED (the bitwise ~) and
        the titlebar is opaque, so it reserves its own strip — the content view
        starts cleanly below the traffic lights, never overlapping (0, 0) of
        the webview HTML.
        """
        if native is None:
            return
        try:
            from AppKit import (
                NSWindowStyleMaskClosable,
                NSWindowStyleMaskFullScreen,
                NSWindowStyleMaskMiniaturizable,
                NSWindowStyleMaskResizable,
                NSWindowStyleMaskTitled,
                NSWindowTitleVisible,
            )

            try:
                from AppKit import (
                    NSWindowStyleMaskFullSizeContentView as _full_size_content_view,
                )

                _full_size_bit = int(_full_size_content_view)
            except Exception:
                _full_size_bit = 1 << 15

            # Standard titled mask for the Workspace / Full-Screen Start Page,
            # with NSWindowStyleMaskFullSizeContentView explicitly cleared so
            # the native titlebar keeps its own non-overlapping height.
            mask = (
                NSWindowStyleMaskTitled
                | NSWindowStyleMaskClosable
                | NSWindowStyleMaskMiniaturizable
                | NSWindowStyleMaskResizable
            ) & ~_full_size_bit
            try:
                if int(native.styleMask()) & int(NSWindowStyleMaskFullScreen):
                    # Never clear the FullScreen bit here — that breaks the
                    # Fullscreen Space; exit via toggleFullScreen_ instead.
                    mask |= int(NSWindowStyleMaskFullScreen)
            except Exception:
                pass
            native.setStyleMask_(mask)
            try:
                native.setTitle_("AIoScout")
                # Visible title text in the opaque workspace titlebar strip.
                native.setTitleVisibility_(int(NSWindowTitleVisible))
                # Clean, opaque (non-transparent) white/theme titlebar.
                native.setTitlebarAppearsTransparent_(False)
                native.setMovableByWindowBackground_(False)
            except Exception:
                pass
            _ShellApi._ensure_fullscreen_primary_behavior(native)
            native.setOpaque_(True)
            _ShellApi._apply_titlebar_appearance(native)
            _ShellApi._set_standard_window_buttons(native, True)
            try:
                native.displayIfNeeded()
            except Exception:
                pass
            # Re-layout so the webview sits cleanly BELOW the restored titlebar.
            _ShellApi._refresh_content_layout(native)
        except Exception:
            pass

    @staticmethod
    def _set_standard_window_buttons(native, visible: bool) -> None:
        """Show/hide the macOS traffic lights (close / miniaturize / zoom)."""
        if native is None:
            return
        for button_index in (0, 1, 2):
            try:
                button = native.standardWindowButton_(button_index)
            except Exception:
                continue
            if button is None:
                continue
            try:
                button.setHidden_(not visible)
            except Exception:
                pass
            try:
                button.setEnabled_(bool(visible))
            except Exception:
                pass

    @staticmethod
    def _fill_content_view(native) -> None:
        """Make the content view (the WKWebView) fill the window edge-to-edge.

        For the borderless Half-Screen card the contentLayoutRect equals the
        full window frame, so the WKWebView must sit at (0, 0, width, height)
        with a 0 top inset (no 32pt titlebar strip, no rounded corners).
        Sizes both the content view and any subview of a wrapper content view
        to the full window bounds and forces an immediate layout pass.
        """
        if native is None:
            return
        try:
            from AppKit import NSMakeRect, NSViewHeightSizable, NSViewWidthSizable

            view = native.contentView()
            if view is None:
                return
            frame = native.frame()
            full = NSMakeRect(0, 0, frame.size.width, frame.size.height)
            mask = int(NSViewWidthSizable) | int(NSViewHeightSizable)
            try:
                view.setAutoresizingMask_(mask)
            except Exception:
                pass
            try:
                view.setFrame_(full)
            except Exception:
                pass
            try:
                bounds = view.bounds()
                for sub in (view.subviews() or []):
                    try:
                        sub.setAutoresizingMask_(mask)
                    except Exception:
                        pass
                    try:
                        sub.setFrame_(bounds)
                    except Exception:
                        pass
            except Exception:
                pass
            try:
                view.setNeedsLayout_(True)
                view.layoutSubtreeIfNeeded()
            except Exception:
                pass
        except Exception:
            pass

    @staticmethod
    def _refresh_content_layout(native) -> None:
        """Force AppKit to re-layout after a style-mask change so the webview
        sits cleanly \u2014 never overlapping #btnReturnHome \u2014 under the
        restored native titlebar; the WKWebView is re-framed to
        ``contentView.bounds()`` (content BELOW the titlebar, 0 overlap)."""
        if native is None:
            return
        try:
            view = native.contentView()
            if view is not None:
                try:
                    bounds = view.bounds()
                    for sub in (view.subviews() or []):
                        try:
                            sub.setFrame_(bounds)
                        except Exception:
                            pass
                except Exception:
                    pass
                view.setNeedsLayout_(True)
                view.layoutSubtreeIfNeeded()
        except Exception:
            pass

    @staticmethod
    def _sync_pywebview_frameless(window, frameless: bool) -> None:
        """Keep pywebview's own ``frameless`` flag in sync with the chrome.

        ``create_window(frameless=True)`` leaves ``Window.frameless`` AND the
        Cocoa ``BrowserView.frameless`` attr True for the whole session;
        pywebview's delegate hooks (easy-drag, fullscreen handling) read it
        and treat the window as frameless.  When the NSWindow flips to a real
        Titled window for Workspace (and back to borderless for Home) both
        pywebview-side flags must follow so pywebview treats it as a normal
        titled window.
        """
        if window is None:
            return
        try:
            window.frameless = bool(frameless)
        except Exception:
            pass
        try:
            from webview.platforms.cocoa import BrowserView

            uid = getattr(window, "uid", None)
            instances = getattr(BrowserView, "instances", None)
            inst = None
            if isinstance(instances, dict):
                if uid is not None:
                    inst = instances.get(uid)
                if inst is None and len(instances) == 1:
                    inst = next(iter(instances.values()))
            if inst is not None:
                inst.frameless = bool(frameless)
        except Exception:
            pass

    @staticmethod
    def _disable_webview_element_fullscreen(window) -> bool:
        """Disable WKWebView HTML5 Element Fullscreen (``fullScreenEnabled``).

        A page calling ``document.documentElement.requestFullscreen()`` makes
        WebKit spawn its own ``WKFullScreenWindowController`` — a SECOND
        chromeless video-style fullscreen window that shows as a ghost
        rectangle behind the real window during transitions AND blocks the
        native 3-dot slide-down titlebar until the user presses Esc.  All
        fullscreen transitions must go exclusively through the native Cocoa
        NSWindow, so flip ``fullScreenEnabled`` off on the WKWebView's
        configuration preferences.

        Runs on the Cocoa main thread; idempotent.
        """
        if sys.platform != "darwin" or window is None:
            return False

        def _apply() -> None:
            try:
                if getattr(window, "_aioscout_fs_disabled", False):
                    return
                wv = None
                try:
                    from webview.platforms.cocoa import BrowserView

                    uid = getattr(window, "uid", None)
                    instances = getattr(BrowserView, "instances", None)
                    inst = None
                    if isinstance(instances, dict):
                        inst = instances.get(uid) if uid is not None else None
                        if inst is None and len(instances) == 1:
                            inst = next(iter(instances.values()))
                    if inst is not None:
                        wv = getattr(inst, "webview", None)
                except Exception:
                    wv = None
                if wv is None:
                    # After the page loads pywebview sets contentView = WKWebView.
                    native = getattr(window, "native", None) or getattr(window, "_window", None)
                    try:
                        content = native.contentView() if native is not None else None
                    except Exception:
                        content = None
                    if content is not None and hasattr(content, "configuration"):
                        wv = content
                if wv is None:
                    return
                config = wv.configuration()
                prefs = config.preferences() if config is not None else None
                if prefs is None:
                    return
                # WKPreferences SPI (WebKit): stop element fullscreen spawning
                # a competing WKFullScreenWindowController.
                try:
                    prefs.setValue_forKey_(False, "fullScreenEnabled")
                except Exception:
                    pass
                # macOS 12+ public API — same switch, belt and braces.
                try:
                    if prefs.respondsToSelector_("setElementFullscreenEnabled:"):
                        prefs.setElementFullscreenEnabled_(False)
                except Exception:
                    pass
                try:
                    prefs.setValue_forKey_(False, "elementFullscreenEnabled")
                except Exception:
                    pass
                try:
                    window._aioscout_fs_disabled = True
                except Exception:
                    pass
                _direct_log("WKWebView element fullscreen disabled (fullScreenEnabled=False)")
            except Exception as exc:
                _direct_log(f"WKWebView fullscreen disable failed: {exc}")

        _dispatch_ui(_apply)
        return True

    @staticmethod
    def _ensure_fullscreen_primary_behavior(native) -> None:
        """Make sure ``collectionBehavior`` includes FullScreenPrimary."""
        if native is None:
            return
        try:
            from AppKit import NSWindowCollectionBehaviorFullScreenPrimary as _primary
        except Exception:
            _primary = 1 << 7
        try:
            behavior = int(native.collectionBehavior())
        except Exception:
            behavior = 0
        try:
            native.setCollectionBehavior_(behavior | int(_primary))
        except Exception:
            pass

    @staticmethod
    def _prepare_fullscreen_chrome(native) -> bool:
        """Step A — turn the borderless launcher card into a REAL Titled
        window in WINDOWED space, before the deferred fullscreen toggle.

        The Half-Screen Start Page is truly ``NSWindowStyleMaskBorderless``
        (no titlebar strip / rounded corners).  macOS only builds the
        slide-down fullscreen 3-dot titlebar (``NSToolbarFullScreenWindow``)
        when ``toggleFullScreen:`` is invoked on a window whose titlebar
        container is already a real, visible titled window in a windowed
        Space — so this pre-flight, on the Cocoa main thread while still
        windowed, does:

          * ``setPresentationOptions_(NSApplicationPresentationDefault)``
            ONLY when strictly windowed (never while in fullscreen — that
            would wipe AppKit's AutoHideMenuBar / FullScreen presentation
            state and kill the top-edge 3-dot reveal),
          * styleMask = ``Titled | Closable | Miniaturizable | Resizable``
            (``15``; ``FullSizeContentView`` cleared; if the window is somehow
            already in ``NSWindowStyleMaskFullScreen`` the mask is repaired
            IN PLACE keeping ``FullScreen`` set),
          * opaque titlebar + ``NSWindowTitleVisible`` + ``setHasShadow_(True)``,
          * ``collectionBehavior`` includes ``FullScreenPrimary``,
          * re-query the three standard window buttons AFTER ``setStyleMask_``
            and unhide + enable each traffic light,
          * re-frame the WKWebView to ``contentView.bounds()``,
          * ``makeKeyAndOrderFront_`` + ``displayIfNeeded()``.

        NO frame resize / ``setFrame_display_`` here: the window is kept at
        its current centered 1040×680 frame (no jump-resize, no visible
        28pt titled box sitting on the desktop).  Step B
        (``_enter_native_fullscreen``) then calls ``toggleFullScreen:``
        immediately on the SAME main-thread turn
        (``_FULLSCREEN_PREFLIGHT_DELAY_S = 0.0``).

        Returns True when the window was already in native FullScreen — in
        that case the caller must NOT toggle fullscreen again (e.g. the
        user clicked [⛶] Full Screen on the Launcher and then opened a
        project: the window is already in the native Fullscreen Space and
        stays there smoothly).
        """
        if native is None:
            return False
        try:
            from AppKit import (
                NSWindowStyleMaskClosable,
                NSWindowStyleMaskFullScreen,
                NSWindowStyleMaskMiniaturizable,
                NSWindowStyleMaskResizable,
                NSWindowStyleMaskTitled,
                NSWindowTitleVisible,
            )
        except Exception:
            return False
        try:
            from AppKit import (
                NSWindowStyleMaskFullSizeContentView as _full_size_content_view,
            )

            _full_size_bit = int(_full_size_content_view)
        except Exception:
            _full_size_bit = 1 << 15
        # Make sure no stale menu-bar presentation flag is stuck before the
        # native fullscreen transition (the auto-showing menu bar depends on
        # NSApplicationPresentationDefault == 0).
        _ShellApi._set_presentation(False)
        try:
            current = int(native.styleMask())
        except Exception:
            current = 0
        fullscreen_bit = int(NSWindowStyleMaskFullScreen)
        in_fullscreen = bool(current & fullscreen_bit)
        titled = (
            int(NSWindowStyleMaskTitled)
            | int(NSWindowStyleMaskClosable)
            | int(NSWindowStyleMaskMiniaturizable)
            | int(NSWindowStyleMaskResizable)
        ) & ~_full_size_bit
        if in_fullscreen:
            # Edge case: the window somehow entered a Fullscreen Space with a
            # chrome-less / borderless mask.  Repair the mask IN PLACE, keeping
            # FullScreen set (clearing it here would break the macOS Space).
            repaired = (current | titled | fullscreen_bit) & ~_full_size_bit
            if repaired != current:
                try:
                    native.setStyleMask_(repaired)
                except Exception:
                    pass
        else:
            try:
                native.setStyleMask_(titled)
            except Exception:
                pass
        try:
            native.setTitlebarAppearsTransparent_(False)
            native.setTitleVisibility_(int(NSWindowTitleVisible))
            native.setMovableByWindowBackground_(False)
            native.setHasShadow_(True)
        except Exception:
            pass
        _ShellApi._ensure_fullscreen_primary_behavior(native)
        # Re-query AFTER setStyleMask_ — AppKit may replace the button views
        # when the style mask changes — and show + enable each traffic light.
        _ShellApi._set_standard_window_buttons(native, True)
        # Re-frame the WKWebView to contentView.bounds() and bring the window
        # to front + force a display pass.  Do NOT jump-resize / re-apply the
        # frame here (no visible titled box paused on the desktop).
        _ShellApi._refresh_content_layout(native)
        try:
            native.makeKeyAndOrderFront_(None)
        except Exception:
            pass
        try:
            native.displayIfNeeded()
        except Exception:
            pass
        return in_fullscreen

    def _enter_native_fullscreen(self, native) -> None:
        """Step A + Step B on the same main-thread turn.

        Step A (``_prepare_fullscreen_chrome``) commits the Titled mask,
        traffic lights, FullScreenPrimary behavior and a display pass
        synchronously on the Cocoa main thread while still windowed; Step B
        invokes ``toggleFullScreen:`` right after
        (``_FULLSCREEN_PREFLIGHT_DELAY_S = 0.0`` → ``_dispatch_ui`` runs the
        callback on the SAME main-thread turn).  No 150 ms desktop pause, no
        resized titled box visible behind the fullscreen animation.
        """
        mode = self._window_mode
        if self._fullscreen_enter_mode == mode:
            # An enter for this transition is already queued / animating: do
            # NOT touch the style mask or toggle again (that would cancel it).
            try:
                from AppKit import NSWindowStyleMaskFullScreen

                if int(native.styleMask()) & int(NSWindowStyleMaskFullScreen):
                    # The transition settled (notification may still arrive).
                    self._fullscreen_enter_mode = None
                    self._fullscreen_exit_mode = None
            except Exception:
                pass
            return
        already_fullscreen = self._prepare_fullscreen_chrome(native)
        if already_fullscreen:
            self._fullscreen_enter_mode = None
            self._fullscreen_exit_mode = None
            try:
                native.makeKeyAndOrderFront_(None)
            except Exception:
                pass
            return
        self._fullscreen_enter_mode = mode
        _dispatch_ui_after(
            self._FULLSCREEN_PREFLIGHT_DELAY_S,
            lambda: self._commit_fullscreen_toggle(native, mode),
        )

    def _commit_fullscreen_toggle(self, native, expected_mode: str) -> None:
        """Step B — invoke ``toggleFullScreen:`` right after the Step-A commit.

        Runs on the Cocoa main thread on the same turn as Step A (delay 0.0).
        Skips the toggle if a newer window transition superseded/invalidated
        this request or if the window is already in native FullScreen.  Never
        toggles while the borderless launcher mask (no ``Titled`` bit) is
        active: that would snapshot a titlebar-less window for the Fullscreen
        Space.
        """
        if native is None or self._fullscreen_enter_mode != expected_mode:
            return
        if self._window_mode != expected_mode:
            self._fullscreen_enter_mode = None
            return
        try:
            from AppKit import NSWindowStyleMaskFullScreen, NSWindowStyleMaskTitled

            mask = int(native.styleMask())
            if not (mask & int(NSWindowStyleMaskTitled)):
                # The borderless launcher chrome was re-applied after Step A
                # (e.g. Home clicked during the pre-flight delay).  Re-run
                # Step A synchronously and re-defer Step B instead of toggling.
                self._fullscreen_enter_mode = None
                self._enter_native_fullscreen(native)
                return
            if not (mask & int(NSWindowStyleMaskFullScreen)):
                self._fullscreen_exit_mode = None
                # _fullscreen_enter_mode stays set until the enter notification
                # (on_window_entered_fullscreen) so a duplicate request during
                # the animation cannot re-mask or re-toggle.
                native.toggleFullScreen_(None)
            else:
                self._fullscreen_enter_mode = None
                self._fullscreen_exit_mode = None
                native.makeKeyAndOrderFront_(None)
        except Exception:
            if self._fullscreen_enter_mode == expected_mode:
                self._fullscreen_enter_mode = None

    @staticmethod
    def _winforms_apply_mode(window, mode: str) -> None:
        """WinForms/Win32 (Windows): frameless Launcher card vs. real native
        titlebar in the workspace.

        Half-Screen Launcher: the native Windows titlebar (caption + min /
        maximize / close) is STRIPPED so the card renders as a crisp frameless
        1040x680 panel — the HTML owns its own [x] / [fullscreen] controls.
        Workspace / Full-Screen Start Page: the full ``WS_OVERLAPPEDWINDOW``
        chrome (caption + sys-menu + min/max + resizable frame) is restored.

        Both go through WinForms' FormBorderStyle plus a Win32 ``GWL_STYLE`` +
        ``SetWindowPos(..., SWP_FRAMECHANGED)`` pass so the change lands without
        recreating the window.  Runs on the WinForms UI thread; any failure is
        a silent no-op (older pythonnet / non-WinForms host).
        """
        if os.name != "nt" or window is None:
            return
        try:
            native = getattr(window, "native", None)
            if native is None:
                return
            import clr

            clr.AddReference("System.Windows.Forms")
            from System import Action
            from System.Windows.Forms import FormBorderStyle

            workspace = str(mode) == "workspace"
            frameless = not workspace
            # FormBorderStyle.None is a Python keyword, so reach it reflectively.
            border = FormBorderStyle.Sizable if workspace else getattr(FormBorderStyle, "None")

            def _apply() -> None:
                try:
                    native.FormBorderStyle = border
                    native.MaximizeBox = bool(workspace)
                except Exception:
                    pass
                _ShellApi._win32_apply_titlebar(native, frameless)

            try:
                if bool(getattr(native, "InvokeRequired", False)):
                    native.Invoke(Action(_apply))
                else:
                    _apply()
            except Exception:
                _apply()
        except Exception:
            pass

    @staticmethod
    def _win32_apply_titlebar(native, frameless: bool) -> None:
        """Strip (frameless) or restore the native Windows titlebar chrome via
        ``GWL_STYLE`` + ``SetWindowPos(SWP_FRAMECHANGED)``.

        A silent no-op off Windows (``ctypes.windll`` is Windows-only).
        """
        if os.name != "nt" or native is None:
            return
        try:
            hwnd = getattr(native, "Handle", None)
            if hwnd is None:
                return
            import ctypes

            user32 = ctypes.windll.user32
            GWL_STYLE = -16
            WS_CAPTION = 0x00C00000
            WS_THICKFRAME = 0x00040000
            WS_SYSMENU = 0x00080000
            WS_MINIMIZEBOX = 0x00020000
            WS_MAXIMIZEBOX = 0x00010000
            SWP_NOSIZE = 0x0001
            SWP_NOMOVE = 0x0002
            SWP_NOZORDER = 0x0004
            SWP_NOACTIVATE = 0x0010
            SWP_FRAMECHANGED = 0x0020

            handle = ctypes.c_void_p(int(hwnd))
            chrome = (
                WS_CAPTION | WS_THICKFRAME | WS_SYSMENU | WS_MINIMIZEBOX | WS_MAXIMIZEBOX
            )
            style = int(user32.GetWindowLongW(handle, GWL_STYLE))
            style = (style & ~chrome) if frameless else (style | chrome)
            user32.SetWindowLongW(handle, GWL_STYLE, style)
            user32.SetWindowPos(
                handle,
                None,
                0,
                0,
                0,
                0,
                SWP_FRAMECHANGED | SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE,
            )
        except Exception:
            pass

    def _log_window_state(self, label: str) -> None:
        window = self._window
        if sys.platform != "darwin":
            # Windows/Linux: just record the pywebview geometry (logical px).
            if window is None:
                _direct_log(f"{label}: window unavailable")
                return

            def _log_plain() -> None:
                try:
                    _direct_log(
                        f"{label}: x={int(getattr(window, 'x', 0) or 0)}, "
                        f"y={int(getattr(window, 'y', 0) or 0)}, "
                        f"size={int(getattr(window, 'width', 0) or 0)}x"
                        f"{int(getattr(window, 'height', 0) or 0)}"
                    )
                except Exception as exc:
                    _direct_log(f"{label} state log failed: {exc}")

            _dispatch_ui(_log_plain)
            return
        native = getattr(window, "native", None) if window is not None else None
        if native is None and window is not None:
            native = getattr(window, "_window", None)
        if native is None:
            _direct_log(f"{label}: native window unavailable")
            return

        def _log() -> None:
            try:
                from AppKit import NSApplication, NSWindowStyleMaskFullScreen

                mask = int(native.styleMask())
                fullscreen = bool(mask & NSWindowStyleMaskFullScreen)
                try:
                    presentation = int(NSApplication.sharedApplication().presentationOptions())
                except Exception:
                    presentation = 0
                try:
                    close_button = native.standardWindowButton_(0)
                    close_enabled = bool(
                        close_button is not None
                        and not close_button.isHidden()
                        and close_button.isEnabled()
                    )
                except Exception:
                    close_enabled = False
                if label == "Launcher":
                    _direct_log(
                        f"Launcher: styleMask={mask}, fullscreen={fullscreen} "
                        f"(launcher card), presentationOptions={presentation}"
                    )
                else:
                    _direct_log(
                        "Workspace: "
                        f"NSWindowStyleMaskFullScreen={fullscreen}, "
                        f"presentationOptions={presentation}, "
                        f"closeButtonEnabled={close_enabled}, styleMask={mask}"
                    )
            except Exception as exc:
                _direct_log(f"{label} state log failed: {exc}")

        _dispatch_ui(_log)

    def _configure_native_window(self, window: "webview.Window") -> bool:
        """Apply the Launcher's native window style.

        Half-Screen Start Page -> true borderless 1040×680 card (no titlebar
        strip, no rounded corners, no traffic lights; frameless=True so
        pywebview keeps keyboard input working); Full-Screen Start Page ->
        the real native titled window (same as the workspace).
        """
        if sys.platform != "darwin":
            return False
        native = getattr(window, "native", None) or getattr(window, "_window", None)
        if native is None:
            return False
        full_page = self._start_page_fullscreen()
        _patch_pywebview_window_host()
        self._disable_webview_element_fullscreen(window)

        def _apply() -> None:
            if full_page:
                self._sync_pywebview_frameless(window, False)
                self._apply_workspace_style(native)
            else:
                self._sync_pywebview_frameless(window, True)
                self._apply_launcher_style(native)
            self._log_window_state("Launcher")

        _dispatch_ui(_apply)
        return True

    def _pywebview_top_y(self, y_bottom: int, height: int) -> int:
        """Convert a Cocoa bottom-left y into pywebview's top-origin y.

        macOS only: pywebview's cocoa backend implements ``move(x, y)`` as
        ``flipped_y = screen.height - y`` against the FULL screen frame.
        Callers here hold ``visibleFrame`` coordinates (bottom-left origin,
        menu bar / Dock excluded), so passing ``y`` straight through shifted
        the window down by the Dock offset — the off-screen-to-the-bottom
        bug.  Resize first (it preserves the top-left), then move with this
        converted value.

        On Windows the WinForms backend already speaks top-origin logical
        pixels (``SetWindowPos`` with a top-left y, scaled by its DPI
        factor), so the value passes through unchanged.
        """
        if sys.platform != "darwin":
            return int(y_bottom)
        try:
            import webview as _webview

            full_height = int(getattr(_webview.screens[0], "height", 0) or 0)
            if full_height > 0:
                return max(0, full_height - (int(y_bottom) + int(height)))
        except Exception:
            pass
        return int(y_bottom)

    @staticmethod
    def _set_native_frame(native, x: int, y: int, width: int, height: int) -> bool:
        """Set a Cocoa frame in its native bottom-left coordinate space."""
        if native is None or not hasattr(native, "setFrame_display_"):
            return False
        try:
            from AppKit import NSMakeRect

            native.setFrame_display_(NSMakeRect(int(x), int(y), int(width), int(height)), True)
            try:
                native.makeKeyAndOrderFront_(None)
            except Exception:
                pass
            return True
        except Exception:
            return False

    def _fill_screen_frame(self, window) -> bool:
        """Fill the whole display (full-screen workspace / full-screen Start
        Page) using logical coordinates — Windows' ``move``/``resize`` are
        DPI-scaled, see ``_win_dpi_scale``."""
        rect = self._full_screen_rect()
        if rect is None:
            return False
        x, y, width, height = rect
        try:
            window.resize(width, height)
            window.move(x, y)
            return True
        except Exception:
            return False

    def _center_launcher_frame(self, native, window, width: int = 1040, height: int = 680) -> bool:
        # Global Settings → Start Page: "full" fills the display, "half" is
        # the centered 1040×680 card.  On macOS the full-screen Start Page is
        # a native fullscreen window (handled in enter_launcher_window), so
        # this placement is always the windowed 1040×680 frame there.
        if sys.platform != "darwin" and self._start_page_fullscreen():
            return self._fill_screen_frame(window)
        rect = self._visible_screen_rect()
        if rect is not None:
            sx, sy, sw, sh = rect
            x = sx + max(0, (sw - width) // 2)
            y = sy + max(0, (sh - height) // 2)
            if self._set_native_frame(native, x, y, width, height):
                # Keep the WKWebView filling the resized borderless window
                # (0 top inset, edge-to-edge).
                _ShellApi._fill_content_view(native)
                return True
            try:
                window.resize(width, height)
                window.move(x, self._pywebview_top_y(y, height))
                _ShellApi._fill_content_view(native)
                return True
            except Exception:
                pass
        try:
            window.resize(width, height)
        except Exception:
            pass
        return False

    def _finish_launcher_restore(self, _attempt: int = 0) -> None:
        """Apply the borderless Launcher card once any Fullscreen Space exit
        has finished.

        The style mask must not change while ``NSWindowStyleMaskFullScreen``
        (bit ``1 << 14``) is still set (it breaks macOS Spaces).  The native
        exit animation takes ~0.5–0.7 s, so poll on the main thread every
        ~40 ms (up to ~1.5 s) until the bit clears — the
        NSWindowDidExitFullScreen notification and this poll both converge
        here.  THE MOMENT the bit reads 0: immediately switch to
        ``NSWindowStyleMaskBorderless`` (mask 0, hidden traffic lights, the
        WKWebView stretched to (0, 0, 1040, 680)), recenter the 1040×680 card
        and keep the window key (``makeKeyAndOrderFront_``) so ``<input>``
        typing keeps working; pywebview's frameless flag returns to True.
        """
        window = self._window
        if window is None:
            return
        native = getattr(window, "native", None) or getattr(window, "_window", None)

        def _apply() -> None:
            if self._window_mode != "launcher":
                # Superseded by a workspace transition while waiting.
                return
            if sys.platform == "darwin" and native is not None:
                try:
                    from AppKit import NSWindowStyleMaskFullScreen

                    in_fullscreen = bool(
                        int(native.styleMask()) & int(NSWindowStyleMaskFullScreen)
                    )
                except Exception:
                    in_fullscreen = False
                if in_fullscreen:
                    # Still inside the Fullscreen Space (exit animation
                    # running): never change the mask here.  Poll until the bit
                    # clears; the exit notification also re-enters.
                    if _attempt < self._LAUNCHER_EXIT_POLL_MAX:
                        _dispatch_ui_after(
                            self._LAUNCHER_EXIT_POLL_INTERVAL_S,
                            lambda: self._finish_launcher_restore(_attempt + 1),
                        )
                    else:
                        _direct_log("Launcher restore: fullscreen exit timed out")
                    return
            self._fullscreen_exit_mode = None
            self._fullscreen_enter_mode = None
            self._sync_pywebview_frameless(window, True)
            self._apply_launcher_style(native)
            self._center_launcher_frame(native, window, 1040, 680)
            self._log_window_state("Launcher")

        _dispatch_ui(_apply)

    def on_window_entered_fullscreen(self) -> None:
        """windowDidEnterFullScreen_: transition settled — ensure the native
        traffic lights remain (for BOTH workspace and launcher fullscreen).

        Never calls ``NSMenu.setMenuBarVisible_`` here: doing so inside a
        native Fullscreen Space corrupts AppKit's menu-bar/titlebar
        auto-reveal controller (top-edge 3-dot bar stops appearing until Esc
        + re-entering fullscreen).
        """
        self._fullscreen_enter_mode = None
        self._fullscreen_exit_mode = None
        window = self._window
        if window is None:
            return
        native = getattr(window, "native", None) or getattr(window, "_window", None)
        if native is None:
            return
        label = "Workspace" if self._window_mode == "workspace" else "Launcher"

        def _apply() -> None:
            for button_index in (0, 1, 2):
                try:
                    button = native.standardWindowButton_(button_index)
                    if button is not None:
                        button.setHidden_(False)
                        button.setEnabled_(True)
                except Exception:
                    pass
            self._log_window_state(label)

        _dispatch_ui(_apply)

    def on_window_restored(self, _retry: int = 0) -> None:
        """windowDidExitFullScreen_.

        Inside a project the green button only leaves *native fullscreen*; it
        must NOT drop to the fixed Launcher style (that removes the resizable
        window and the green zoom button, so there is then no way back).  Only
        an explicit enter_launcher_window() returns to the Launcher card.  On
        this path the workspace re-applies its titled resizable style, whose
        native titlebar keeps the traffic lights ABOVE the webview content.
        """
        window = self._window
        if window is None:
            return
        native = getattr(window, "native", None) or getattr(window, "_window", None)

        def _apply() -> None:
            if sys.platform == "darwin" and native is not None:
                try:
                    from AppKit import NSWindowStyleMaskFullScreen

                    in_fullscreen = bool(
                        int(native.styleMask()) & int(NSWindowStyleMaskFullScreen)
                    )
                except Exception:
                    in_fullscreen = False
                if in_fullscreen:
                    if self._window_mode == "launcher":
                        # Exit animation still running: wait for the FullScreen
                        # bit to clear before stripping Titled (see
                        # _finish_launcher_restore).
                        self._finish_launcher_restore()
                        return
                    # The notification can arrive while the exit animation
                    # still reports the FullScreen bit.  Re-check instead of
                    # bailing out — bailing left a workspace window with no
                    # traffic lights and no way back into fullscreen.
                    if _retry < 8:
                        _dispatch_ui_after(
                            0.15, lambda: self.on_window_restored(_retry + 1)
                        )
                    return
            if self._window_mode == "workspace":
                self._fullscreen_enter_mode = None
                self._fullscreen_exit_mode = None
                self._sync_pywebview_frameless(window, False)
                self._apply_workspace_style(native)
                for button_index in (0, 1, 2):
                    try:
                        button = native.standardWindowButton_(button_index) if native is not None else None
                        if button is not None:
                            button.setHidden_(False)
                            button.setEnabled_(True)
                    except Exception:
                        pass
                self._show_system_menu_bar("workspace windowed")
                self._log_window_state("Workspace")
                return
            self._finish_launcher_restore()

        _dispatch_ui(_apply)

    def enter_workspace_window(self) -> bool:
        """Enter real macOS native fullscreen with system traffic lights."""
        window = self._window
        if window is None:
            return False
        self._compact_size = (1040, 680)
        self._window_mode = "workspace"
        self._drag_origin = None

        def _apply() -> None:
            self._set_presentation(False)
            native = getattr(window, "native", None) or getattr(window, "_window", None)
            if sys.platform == "darwin" and native is not None:
                # Belt and braces: no WKWebView HTML5 element fullscreen may
                # compete with the native NSWindow fullscreen transition.
                self._disable_webview_element_fullscreen(window)
                _patch_pywebview_window_host()
                # Flip pywebview's own frameless flag first so its Cocoa
                # delegate treats the window as a normal titled window.
                self._sync_pywebview_frameless(window, False)
                # Step A (synchronous Titled chrome on the main thread) then
                # Step B (toggleFullScreen_ on the same main-thread turn) —
                # no desktop pause, no visible intermediate titled box.
                self._enter_native_fullscreen(native)
                # windowDidEnterFullScreen_ fires events.maximized, which
                # logs the settled FullScreen=True state (proof line).
                self._log_window_state("Workspace")
                return
            # Non-Cocoa fallback (Windows): resizable native-titlebar window,
            # filled to the screen frame.
            self._winforms_apply_mode(window, "workspace")
            if self._fill_screen_frame(window):
                return
            try:
                window.maximize()
            except Exception:
                pass

        _dispatch_ui(_apply)
        return True

    def enter_launcher_window(self) -> bool:
        """Restore the sharp-cornered Launcher frame.

        Global Settings → Start Page decides the size: "half" is the centered
        1040×680 card, "full" fills the display (native fullscreen on macOS,
        like the workspace; the full screen bounds on Windows).
        """
        window = self._window
        if window is None:
            return False
        self._window_mode = "launcher"
        self._drag_origin = None
        width, height = 1040, 680
        full_page = self._start_page_fullscreen()

        def _apply() -> None:
            self._set_presentation(False)
            # On macOS pywebview's restore() (deminiaturize_) must NOT run
            # while in a native Fullscreen Space: it zooms/resizes the window
            # frame right before toggleFullScreen_ and leaves a second
            # shifting rectangle (ghost block) behind the exit animation.
            if sys.platform != "darwin":
                try:
                    window.restore()
                except Exception:
                    pass
            native = getattr(window, "native", None) or getattr(window, "_window", None)
            if sys.platform == "darwin" and native is not None:
                self._disable_webview_element_fullscreen(window)
                _patch_pywebview_window_host()
                in_fullscreen = False
                try:
                    from AppKit import NSWindowStyleMaskFullScreen

                    in_fullscreen = bool(
                        int(native.styleMask()) & NSWindowStyleMaskFullScreen
                    )
                except Exception:
                    pass
                if full_page:
                    # Full-screen Start Page: same presentation as the
                    # workspace (menu bar / Dock auto-hide, traffic lights).
                    # Step A restores the Titled frame in windowed space
                    # BEFORE the deferred toggleFullScreen_ (Step B).
                    self._sync_pywebview_frameless(window, False)
                    self._enter_native_fullscreen(native)
                    self._log_window_state("Launcher")
                    return
                if in_fullscreen:
                    # Exit fullscreen FIRST.  _finish_launcher_restore applies
                    # the chromeless 1040×680 launcher chrome only once the
                    # exit animation has finished and the FullScreen bit is
                    # clear (changing the mask inside the Space breaks macOS
                    # Spaces).  The native exit notification also calls
                    # on_window_restored -> _finish_launcher_restore.
                    self._fullscreen_enter_mode = None
                    if self._fullscreen_exit_mode != "launcher":
                        self._fullscreen_exit_mode = "launcher"
                        try:
                            native.toggleFullScreen_(None)
                        except Exception:
                            pass
                    _dispatch_ui_after(
                        self._LAUNCHER_EXIT_POLL_INTERVAL_S,
                        lambda: self._finish_launcher_restore(0),
                    )
                    return
                # A queued Step-B enter toggle for this mode is now stale: the
                # window goes back to the borderless launcher card instead.
                self._fullscreen_enter_mode = None
                self._sync_pywebview_frameless(window, True)
                self._apply_launcher_style(native)
                self._center_launcher_frame(native, window, width, height)
                self._log_window_state("Launcher")
                return
            # Non-Cocoa (Windows): fixed-size native-titlebar card, centered
            # (or the full screen frame for the full-screen Start Page).
            self._winforms_apply_mode(window, "launcher")
            self._center_launcher_frame(None, window, width, height)

        _dispatch_ui(_apply)
        return True

    def toggle_fullscreen(self) -> bool:
        """Ctrl+Cmd+F / View > Toggle Full Screen / Launcher [⛶].

        NEVER changes ``self._window_mode``: a Launcher Start Page stays
        "launcher" (toggling [⛶] only flips native fullscreen — the exit
        path must return to the Borderless 1040×680 card, not the Workspace
        titled style), a Workspace project stays "workspace".
        """
        window = self._window
        if window is None:
            return False

        def _apply() -> None:
            native = getattr(window, "native", None) or getattr(window, "_window", None)
            if sys.platform == "darwin" and native is not None:
                self._disable_webview_element_fullscreen(window)
                _patch_pywebview_window_host()
                in_fullscreen = False
                try:
                    from AppKit import NSWindowStyleMaskFullScreen

                    in_fullscreen = bool(
                        int(native.styleMask()) & int(NSWindowStyleMaskFullScreen)
                    )
                except Exception:
                    in_fullscreen = False
                if in_fullscreen:
                    # Toggling OFF: leave the native Fullscreen Space.
                    self._fullscreen_enter_mode = None
                    if self._window_mode == "launcher":
                        # Start Page stays "launcher": _finish_launcher_restore
                        # strips Titled back to Borderless 1040×680 once the
                        # FullScreen bit clears (never the Workspace style).
                        if self._fullscreen_exit_mode != "launcher":
                            self._fullscreen_exit_mode = "launcher"
                            try:
                                native.toggleFullScreen_(None)
                            except Exception:
                                pass
                        _dispatch_ui_after(
                            self._LAUNCHER_EXIT_POLL_INTERVAL_S,
                            lambda: self._finish_launcher_restore(0),
                        )
                        return
                    # Workspace: the exit notification re-applies the titled
                    # workspace style.
                    if self._fullscreen_exit_mode != "workspace":
                        self._fullscreen_exit_mode = "workspace"
                        try:
                            native.toggleFullScreen_(None)
                        except Exception:
                            pass
                    return
                try:
                    # Toggling ON: Step A (synchronous titled chrome) then
                    # Step B (toggleFullScreen_ on the same main-thread turn),
                    # keeping _window_mode unchanged (launcher Start Page ->
                    # native Fullscreen Start Page; workspace -> fullscreen).
                    self._sync_pywebview_frameless(window, False)
                    self._enter_native_fullscreen(native)
                    return
                except Exception:
                    pass
            try:
                window.toggle_fullscreen()
            except Exception:
                pass

        _dispatch_ui(_apply)
        return True

    # Back-compat names used by older shell builds.
    def enter_workspace(self) -> bool:
        return self.enter_workspace_window()

    def exit_workspace(self) -> bool:
        return self.enter_launcher_window()

    def begin_window_drag(self) -> bool:
        """Capture the frame origin for a Launcher-only custom window drag."""
        if self._window_mode != "launcher" or self._window is None:
            return False
        window = self._window
        self._drag_origin = None

        def _capture() -> None:
            if sys.platform == "darwin":
                # Cocoa frame origin (bottom-left points): exact, so the drag
                # never mixes the top-origin y that window.x/window.y report.
                try:
                    native = getattr(window, "native", None) or getattr(window, "_window", None)
                    frame = native.frame() if native is not None else None
                    if frame is not None:
                        self._drag_origin = (int(frame.origin.x), int(frame.origin.y))
                        return
                except Exception:
                    pass
            try:
                x = getattr(window, "x", None)
                y = getattr(window, "y", None)
                if x is not None and y is not None:
                    self._drag_origin = (int(x), int(y))
                    return
            except Exception:
                pass

        _dispatch_ui(_capture)
        return True

    def window_drag_to(self, dx=0, dy=0) -> bool:
        """Move the window by a cursor delta from `begin_window_drag`."""
        if self._window_mode != "launcher" or self._window is None:
            return False
        window = self._window
        offset_x = int(float(dx or 0))
        offset_y = int(float(dy or 0))

        def _apply() -> None:
            origin = self._drag_origin
            if origin is None:
                return
            target_x = int(origin[0]) + offset_x
            try:
                native = getattr(window, "native", None) or getattr(window, "_window", None)
                if sys.platform == "darwin" and native is not None and hasattr(native, "setFrameOrigin_"):
                    # Cocoa origin is bottom-left: dragging down (positive dy
                    # from the top-origin pointer) lowers the frame origin.
                    native.setFrameOrigin_((target_x, int(origin[1]) - offset_y))
                    return
            except Exception:
                pass
            try:
                # Windows: top-origin logical px; pywebview scales by the
                # window's DPI factor (see _win_dpi_scale).
                window.move(target_x, int(origin[1]) + offset_y)
            except Exception:
                pass

        _dispatch_ui(_apply)
        return True

    def begin_window_resize(self, edge: str = "e") -> bool:
        """Capture the Launcher's frame for an HTML resize-grip drag."""
        if self._window_mode != "launcher" or self._window is None:
            return False
        if sys.platform != "darwin":
            return False
        window = self._window
        native = getattr(window, "native", None) or getattr(window, "_window", None)
        if native is None or not hasattr(native, "frame"):
            return False
        self._resize_edge = str(edge or "e").lower()
        self._resize_frame = None

        def _capture() -> None:
            try:
                frame = native.frame()
                self._resize_frame = (
                    int(frame.origin.x),
                    int(frame.origin.y),
                    int(frame.size.width),
                    int(frame.size.height),
                )
            except Exception:
                self._resize_frame = None

        _dispatch_ui(_capture)
        return True

    def window_resize_to(self, dx=0, dy=0) -> bool:
        """Resize the Launcher from cumulative pointer deltas (top-origin).

        Deltas are measured from the pointer-down point; the 960×640 minimum
        size is enforced here, not by pywebview.  The top edge stays anchored
        for the "s" (bottom) grip.
        """
        if self._window_mode != "launcher" or self._window is None:
            return False
        if self._resize_frame is None:
            return False
        try:
            offset_x = int(float(dx or 0))
            offset_y = int(float(dy or 0))
        except Exception:
            return False
        edge = self._resize_edge or "e"
        window = self._window

        def _apply() -> None:
            frame = self._resize_frame
            if frame is None:
                return
            x, y, width, height = frame
            min_width, min_height = 960, 640
            if "e" in edge:
                width = max(min_width, width + offset_x)
            if "w" in edge:
                new_width = max(min_width, width - offset_x)
                x += width - new_width
                width = new_width
            if "n" in edge:
                height = max(min_height, height - offset_y)
            if "s" in edge:
                new_height = max(min_height, height + offset_y)
                y += height - new_height
                height = new_height
            native = getattr(window, "native", None) or getattr(window, "_window", None)
            _ShellApi._set_native_frame(native, x, y, width, height)

        _dispatch_ui(_apply)
        return True

    def request_reflow(self, reason: str = "") -> bool:
        if self._window is None:
            return False
        _schedule_window_layout_refresh(self._window, reason=reason)
        _maybe_native_resize_nudge(self._window, reason=reason)
        return True

    def pick_upload_files(self, base_url: str, session: str, class_name: str) -> list:
        """Native file picker for the SPA upload button.

        The SPA's <input type="file"> does not reliably open a dialog inside
        pywebview on macOS, so the SPA calls this JS API instead: open the
        native open-file dialog, read the chosen images, and POST them to
        the local controller's /upload endpoint.

        Returns a list of per-file results:
          {"filename": str, "saved_filename": str, "ok": bool, "error": str, "thumb_b64": str}
        so the SPA can show a detailed summary instead of a single success toast.
        """
        import base64 as _b64
        import pathlib as _pl
        import urllib.error as _ue

        results = []
        try:
            import webview as _webview

            paths = _webview.create_file_dialog(
                _webview.OPEN_DIALOG,
                allow_multiple=True,
                file_types=("Image files (*.png;*.jpg;*.jpeg;*.bmp;*.gif;*.webp)",),
            )
            if not paths:
                return results
            base_url = str(base_url or "").strip()
            session = str(session or "").strip()
            class_name = str(class_name or "").strip()
            if not base_url or not session or not class_name:
                results.append({"filename": "", "saved_filename": "", "ok": False, "error": "missing upload context (reload page)", "thumb_b64": ""})
                return results
            endpoint = f"{base_url}/upload"
            for p in paths:
                fpath = _pl.Path(str(p))
                fname = fpath.name
                saved = ""
                try:
                    data = fpath.read_bytes()
                except Exception as e:
                    results.append({"filename": fname, "saved_filename": "", "ok": False, "error": f"read failed: {e}", "thumb_b64": ""})
                    continue
                payload = {
                    "session": session,
                    "class": class_name,
                    "image_b64": _b64.b64encode(data).decode("ascii"),
                    "filename": fname,
                }
                ok = False
                err = ""
                thumb = ""
                try:
                    req = urllib.request.Request(
                        endpoint,
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Accept": "application/json"},
                    )
                    with urllib.request.urlopen(req, timeout=45) as resp:
                        raw = resp.read()
                        body = json.loads(raw.decode("utf-8") or "{}")
                    ok = str(body.get("ok") or "0") == "1"
                    err = "" if ok else str(body.get("error") or "upload rejected")
                    thumb = str(body.get("thumb_b64") or "")
                    saved = str(body.get("filename") or "")
                except _ue.HTTPError as he:
                    err_body = ""
                    try:
                        raw = he.read()
                        err_body = json.loads(raw.decode("utf-8") or "{}").get("error", "")
                    except Exception:
                        err_body = ""
                    ok = False
                    err = f"server HTTP {he.code}: {err_body or he.reason}"
                    thumb = ""
                except _ue.URLError as ue:
                    ok = False
                    err = f"network unreachable: {ue.reason}"
                    thumb = ""
                except Exception as e:
                    ok = False
                    err = f"upload failed: {e}"
                    thumb = ""
                results.append({
                    "filename": fname,
                    "saved_filename": saved,
                    "ok": bool(ok),
                    "error": str(err or ""),
                    "thumb_b64": thumb if ok else "",
                })
        except Exception as e:
            results.append({"filename": "", "saved_filename": "", "ok": False, "error": f"picker failed: {e}", "thumb_b64": ""})
        return results

    def pick_single_image_file(self) -> dict:
        """Native single-image picker for the preview Upload-File source."""
        import base64 as _b64
        import pathlib as _pl
        import mimetypes as _mt

        try:
            import webview as _webview

            paths = _webview.create_file_dialog(
                _webview.OPEN_DIALOG,
                allow_multiple=False,
                file_types=("Image files (*.png;*.jpg;*.jpeg;*.bmp;*.gif;*.webp)",),
            )
            if not paths:
                return {}
            fpath = _pl.Path(str(paths[0]))
            data = fpath.read_bytes()
            mime = _mt.guess_type(fpath.name)[0] or "image/png"
            return {"name": fpath.name, "mime": mime, "b64": _b64.b64encode(data).decode("ascii")}
        except Exception:
            return {}


def _startup_window_logic(window: "webview.Window") -> None:
    _schedule_window_layout_refresh(window, reason="startup")
    _maybe_native_resize_nudge(window, reason="startup")


def _run_legacy_streamlit() -> None:
    """Rollback path: the pre-Phase-1 Streamlit host, kept behind --legacy-ui."""
    _configure_multiprocessing_executable()
    try:
        multiprocessing.set_start_method("spawn", force=True)
    except Exception:
        pass
    _raise_fd_limit()
    multiprocessing.freeze_support()
    port = _find_free_port()
    url = f"http://127.0.0.1:{port}"
    log_path = _prepare_log_file()
    proc = multiprocessing.Process(target=_run_streamlit_server, args=(port, log_path), daemon=True)
    proc.start()
    try:
        deadline = time.time() + 25.0
        last_err: Exception | None = None
        while time.time() < deadline:
            if not proc.is_alive():
                break
            try:
                with urllib.request.urlopen(url, timeout=2) as resp:
                    if 200 <= resp.status < 500:
                        last_err = None
                        break
            except Exception as e:
                last_err = e
            time.sleep(0.25)

        if last_err is not None:
            raise RuntimeError(f"Streamlit not ready: {url} ({last_err}). Log: {log_path}")
        if not proc.is_alive():
            raise RuntimeError(f"Streamlit process exited. Log: {log_path}")

        import webview

        shell_api = _ShellApi()
        window = webview.create_window("TF Lite Training", url, width=1200, height=800, js_api=shell_api)
        shell_api.bind(window)
        window.events.loaded += lambda: _schedule_window_layout_refresh(window, reason="loaded")
        window.events.shown += lambda: _schedule_window_layout_refresh(window, reason="shown")
        window.events.restored += lambda: _schedule_window_layout_refresh(window, reason="restored")
        window.events.maximized += lambda: _schedule_window_layout_refresh(window, reason="maximized")
        window.events.resized += lambda width, height: _schedule_window_layout_refresh(window, reason=f"resized:{width}x{height}")
        window.events.closed += lambda: _shutdown_and_exit(proc)
        webview.start(_startup_window_logic, window)
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)


def _direct_log_path() -> Path:
    try:
        path = _app_data_dir() / "logs" / "aioscout.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
    except Exception:
        path = Path(tempfile.gettempdir()) / "TFLiteTraining" / "logs" / "aioscout.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path


def _direct_log(message: str) -> None:
    try:
        with _direct_log_path().open("a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")
    except Exception:
        pass


_MENU_SPEC = (
    ("File", (
        ("new", "New Project…"),
        ("open", "Open .tmproj…"),
        ("open-backup", "Open Backup File…"),
        None,
        ("save", "Save"),
        ("save-as", "Save As…"),
        None,
        ("export-dataset", "Export Dataset…"),
        ("export", "Export Model…"),
        None,
        ("quit", "Quit AIoScout"),
    )),
    ("Edit", (
        ("inspect-class", "Inspect Active Class"),
        ("rename", "Rename Active Class"),
        ("delete-class", "Delete Active Class"),
        None,
        ("edit-chars", "Edit Characters…"),
        ("emnist-settings", "EMNIST Settings…"),
        ("plates", "Manage Plate Whitelist…"),
        None,
        ("reset", "Reset Project"),
    )),
    ("View", (
        ("view-collect", "01 Collect"),
        ("view-edit", "02 Edit"),
        ("view-train", "03 Train"),
        ("view-preview", "04 Preview"),
        None,
        ("toggle-fullscreen", "Toggle Full Screen  (⌃⌘F)"),
        ("toggle-theme", "Toggle Light/Dark Mode"),
    )),
    ("Settings", (
        ("project-settings", "Project Settings…"),
        ("global-settings", "Global Settings…"),
        None,
        ("close-project", "Close Project"),
    )),
    ("Help", (
        ("tutorial", "Tutorial"),
        ("eula", "EULA"),
        ("licenses", "Third-Party Licenses"),
    )),
)


def _build_macos_menu(window: "webview.Window") -> list:
    """Mirror window.AIoScoutNativeMenu's ids into a real NSMenu.

    pywebview's MenuAction has no enabled/shortcut fields; the shell owns
    enabled state and keyboard accelerators.  Every action dispatches the
    same command id as the in-app menu and ⌘K palette.
    """
    try:
        from webview.menu import Menu, MenuAction, MenuSeparator
    except Exception:
        return []

    def dispatch(command_id: str) -> None:
        try:
            payload = json.dumps(str(command_id))
            window.evaluate_js(f"window.AIoScoutNativeMenu && window.AIoScoutNativeMenu.dispatch({payload})")
        except Exception:
            pass

    # `__app__` items are inserted between About and Services by pywebview.
    # The app menu title itself is renamed to AIoScout after startup.
    menus = [Menu("__app__", [MenuAction("Settings…", lambda: dispatch("global-settings"))])]
    for title, items in _MENU_SPEC:
        entries = []
        for item in items:
            if item is None:
                entries.append(MenuSeparator())
                continue
            command_id, label = item
            entries.append(MenuAction(label, lambda cid=command_id: dispatch(cid)))
        menus.append(Menu(title, entries))
    return menus


def _run_direct_ui() -> None:
    """Serve the shell + API from one local origin in a native OS window.

    The only js_api surface is the quit hook; all data/layout flows over HTTP
    and the in-app #fsBrowserModal (no native dialogs for picking folders).
    The Half-Screen Start Page is created ``frameless=True`` and styled
    ``NSWindowStyleMaskBorderless`` (0): a pure 1040×680 rectangle where the
    WKWebView fills the whole window from y=0 (no titlebar strip, no rounded
    corners, no traffic lights; pywebview's ``WindowHost`` keeps keyboard
    input working).  Entering Workspace flips the window to a real Titled
    window IN WINDOWED SPACE (mask 15, traffic lights, WKWebView re-framed,
    makeKeyAndOrderFront + displayIfNeeded) and calls ``toggleFullScreen:``
    ~150 ms later, so macOS gives the first fullscreen entry its slide-down
    3-dot titlebar.  WKWebView HTML5 Element Fullscreen is disabled on the
    web view's preferences (``fullScreenEnabled=False``) so WebKit never
    spawns a competing ``WKFullScreenWindowController`` — the native Cocoa
    NSWindow is the only fullscreen surface.  The Workspace shows the real
    macOS traffic lights / Windows min-max-close in a native titlebar strip
    ABOVE the webview.
    """
    _raise_fd_limit()
    from record_controller import RecordController

    controller = RecordController()
    controller.start()
    port = int(controller.port)
    shell_path = getattr(controller, "_shell_path", None)
    _direct_log(f"direct launch · http://127.0.0.1:{port}/ · shell={shell_path}")
    if shell_path is None:
        try:
            controller.release_all_resources()
        except Exception:
            pass
        raise RuntimeError(
            "AIoScout_UI_Shell.html was not found. Set AIOSCOUT_UI_SHELL to the shell path "
            "or run from the repository root."
        )
    import webview

    # pywebview otherwise inserts its own View + Edit menus BEFORE ours,
    # producing Python | Edit | View | File | Edit | View | Settings | Help.
    try:
        webview.settings["SHOW_DEFAULT_MENUS"] = False
    except Exception:
        pass
    try:
        from AppKit import NSProcessInfo

        NSProcessInfo.processInfo().setProcessName_("AIoScout")
    except Exception:
        pass

    shell_api = _ShellApi(controller)
    menu = []
    # macOS: make pywebview's NSWindow subclass key/main-capable even when
    # borderless (the Half-Screen Start Page is NSWindowStyleMaskBorderless 0).
    _patch_pywebview_window_host()
    # Startup frame: frameless=True ONLY for the Half-Screen Start Page — a
    # true NSWindowStyleMaskBorderless (0) 1040×680 card with the WKWebView
    # filling the whole window from y=0 (frameless=True also keeps
    # pywebview's WindowHost key-capable, so <input> typing works).  A
    # Full-Screen Start Page is created with frameless=False (Titled at
    # birth).  The first Workspace entry flips frameless=False + Titled
    # chrome in windowed space BEFORE the deferred toggleFullScreen_ (see
    # _prepare_fullscreen_chrome), so the 3-dot titlebar appears on the first
    # fullscreen entry.  Windows/Linux keep the frameless Half-Screen card
    # (chrome is managed by _winforms_apply_mode / GWL_STYLE).
    launch_fullscreen = shell_api._start_page_fullscreen()
    window = webview.create_window(
        "AIoScout",
        f"http://127.0.0.1:{port}/",
        width=1040,
        height=680,
        min_size=(960, 640),
        resizable=True,
        frameless=not launch_fullscreen,
        easy_drag=False,
        js_api=shell_api,
    )
    shell_api.bind(window)
    controller.set_quit_handler(shell_api.quit_app)
    controller.set_window_mode_handler(
        lambda mode: shell_api.enter_workspace_window()
        if str(mode) == "workspace"
        else shell_api.enter_launcher_window()
    )
    if sys.platform == "darwin":
        menu = _build_macos_menu(window)
        shell_api._menu_target = menu
        try:
            window.menu = menu
        except Exception:
            pass
        # Earliest hook with a live WKWebView: disable HTML5 Element Fullscreen
        # so WebKit never spawns a competing WKFullScreenWindowController.
        try:
            window.events.shown += lambda: shell_api._disable_webview_element_fullscreen(window)
        except Exception:
            pass

    def _on_loaded() -> None:
        # Half-Screen Start Page: true borderless 1040×680 card (no titlebar
        # strip, no rounded corners, WKWebView edge-to-edge from y=0).
        # Full-Screen Start Page: real native titlebar (see enter_launcher_window).
        shell_api._disable_webview_element_fullscreen(window)
        shell_api._configure_native_window(window)
        if shell_api._window_mode == "launcher":
            shell_api.enter_launcher_window()
        if sys.platform == "darwin":
            try:
                from AppKit import NSApplication

                main_menu = NSApplication.sharedApplication().mainMenu()
                if main_menu is not None and main_menu.numberOfItems() > 0:
                    first = main_menu.itemAtIndex_(0)
                    first.setTitle_("AIoScout")
                    submenu = first.submenu()
                    if submenu is not None:
                        submenu.setTitle_("AIoScout")
                    titles = [
                        str(main_menu.itemAtIndex_(index).title())
                        for index in range(main_menu.numberOfItems())
                    ]
                    _direct_log("menu: " + " | ".join(titles))
            except Exception as exc:
                _direct_log(f"menu inspect failed: {exc}")
            shell_api._show_system_menu_bar("loaded")
        if sys.platform == "darwin":
            try:
                from AppKit import (
                    NSWindowDidEnterFullScreenNotification,
                    NSWindowDidExitFullScreenNotification,
                )
                from Foundation import NSNotificationCenter

                native = getattr(window, "native", None) or getattr(window, "_window", None)
                if native is not None:
                    NSNotificationCenter.defaultCenter().addObserverForName_object_queue_usingBlock_(
                        NSWindowDidEnterFullScreenNotification,
                        native,
                        None,
                        lambda note: shell_api.on_window_entered_fullscreen(),
                    )
                    NSNotificationCenter.defaultCenter().addObserverForName_object_queue_usingBlock_(
                        NSWindowDidExitFullScreenNotification,
                        native,
                        None,
                        lambda note: shell_api.on_window_restored(),
                    )
            except Exception as exc:
                _direct_log(f"fullscreen observer failed: {exc}")
        mounted = "true" if sys.platform == "darwin" else "false"
        try:
            window.evaluate_js(f"window.AIoScoutNativeMenu && window.AIoScoutNativeMenu.setNativeMenuMounted({mounted})")
        except Exception:
            pass

    def _on_closing() -> None:
        # The system 🔴 Close button goes through pywebview's
        # windowShouldClose_ -> this event.  Release camera/serial BEFORE the
        # window disappears so the LED goes out and no worker survives.
        try:
            controller.release_all_resources()
        except Exception:
            pass
        _direct_log("direct launch · closing via window control")

    def _on_closed() -> None:
        try:
            controller.release_all_resources()
        except Exception:
            pass
        _direct_log("direct launch · closed")
        _force_exit(0)

    window.events.loaded += _on_loaded
    window.events.closing += _on_closing
    window.events.closed += _on_closed
    if sys.platform != "darwin":
        # On macOS the NSNotificationCenter DidEnter/DidExitFullScreen
        # observers registered in _on_loaded drive these handlers exactly
        # once.  window.events.maximized/.restored are ALSO fired by
        # pywebview's WindowDelegate (and .restored on deminiaturize), which
        # double-fired every callback — and a plain zoom/deminiaturize must
        # not be mistaken for a fullscreen transition.
        window.events.maximized += lambda: shell_api.on_window_entered_fullscreen()
        window.events.restored += lambda: shell_api.on_window_restored()
    try:
        webview.start(menu=menu)
    finally:
        try:
            controller.release_all_resources()
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--legacy-ui", action="store_true", help="Use the Streamlit host (rollback path)")
    args, _unknown = parser.parse_known_args()
    if args.legacy_ui:
        _run_legacy_streamlit()
        return
    _run_direct_ui()


def _shutdown_and_exit(proc: multiprocessing.Process) -> None:
    if proc.is_alive():
        # SIGTERM → the child's handler releases the camera sessions and
        # exits gracefully (its atexit handlers run).
        proc.terminate()
        proc.join(timeout=5)
    if proc.is_alive():
        # The child ignored/hung on SIGTERM (e.g. blocked in a camera read).
        # SIGKILL it so it can never outlive the window and keep the camera
        # claimed — the OS reclaims the capture hardware on process death.
        try:
            proc.kill()
        except Exception:
            pass
        proc.join(timeout=3)
    os._exit(0)



if __name__ == "__main__":
    main()
