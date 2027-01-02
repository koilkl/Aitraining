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


def _dispatch_ui_after(delay_s: float, callback) -> bool:
    """Run ``callback`` on the Cocoa main thread after ``delay_s`` seconds.

    ``AppHelper.callLater`` posts a delayed selector onto the main run loop
    (thread-safe), so a style-mask commit made in one main-thread callback is
    processed by AppKit before the follow-up callback runs.  Used for the
    Step-B ``toggleFullScreen:`` hand-off: macOS snapshots the window's
    titlebar chrome at the exact moment ``toggleFullScreen:`` is invoked.
    """
    delay_s = max(0.0, float(delay_s))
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
    # Step A (restore the visible native titled chrome synchronously on the
    # main thread) must commit before Step B invokes toggleFullScreen_: macOS
    # snaps the window's titlebar/traffic-light state at that instant, and a
    # window still wearing the chromeless launcher chrome gets a Fullscreen
    # Space with no top-hover 3-dot titlebar.  The window ALWAYS keeps
    # NSWindowStyleMaskTitled (never Borderless) — the launcher only hides the
    # titlebar behind FullSizeContentView + a transparent titlebar.
    _FULLSCREEN_PREFLIGHT_DELAY_S = 0.05
    # Poll interval while waiting for a native Fullscreen Space exit
    # animation to finish before applying the chromeless launcher chrome.
    _LAUNCHER_EXIT_POLL_INTERVAL_S = 0.05
    _LAUNCHER_EXIT_POLL_MAX = 160  # ~8 s safety bound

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
    def _set_presentation(fullscreen: bool = False) -> None:
        """Keep AppKit at the standard presentation (NO kiosk flags)."""
        if sys.platform != "darwin":
            return
        try:
            from AppKit import NSApplication, NSApplicationPresentationDefault

            options = NSApplicationPresentationDefault
            NSApplication.sharedApplication().setPresentationOptions_(options)
            _direct_log(f"presentation options={int(options)}")
        except Exception as exc:
            _direct_log(f"presentation options failed: {exc}")

    @staticmethod
    def _show_system_menu_bar(label: str = "") -> None:
        """Force the macOS menu bar visible (native fullscreen auto-hides it)."""
        if sys.platform != "darwin":
            return
        try:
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
        """Chromeless Half-Screen Start Page card — Titled mask KEPT ON.

        NEVER switch the macOS NSWindow to ``NSWindowStyleMaskBorderless``.
        macOS WindowServer only initializes its fullscreen titlebar tracking
        (``NSToolbarFullScreenWindow``) for windows that are born ``Titled``
        and never flip in and out of Borderless; toggling Borderless <->
        Titled broke the registration on the FIRST fullscreen jump, so the
        3-dot slide-down titlebar only appeared after Esc + re-entering
        fullscreen.

        The card therefore LOOKS chromeless while the native frame stays
        intact:
          * mask = ``Titled | Closable | Miniaturizable | FullSizeContentView``
            (the card is fixed-size, so ``Resizable`` is cleared; the
            full-size content-view bit lets the webview fill the whole
            1040×680 frame, exactly like the old borderless card),
          * transparent titlebar + hidden title text,
          * all three traffic lights hidden,
          * not movable by window background (the HTML drag strip owns drag).

        Keyboard input stays intact: the window remains a real Titled NSWindow
        (pywebview's ``BrowserView.WindowHost`` overrides
        ``canBecomeKeyWindow``), so ``<input>`` fields stay typable.

        The Full-Screen Start Page takes the workspace style instead (see
        ``enter_launcher_window``) so its real native titlebar is present.
        """
        if native is None:
            return
        try:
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
                from AppKit import (
                    NSWindowStyleMaskClosable,
                    NSWindowStyleMaskFullSizeContentView,
                    NSWindowStyleMaskMiniaturizable,
                    NSWindowStyleMaskTitled,
                    NSWindowTitleHidden,
                )
            except Exception:
                return

            # Titled stays ON; FullSizeContentView lets the webview fill the
            # whole 1040×680 frame behind the (invisible) titlebar strip.
            mask = (
                int(NSWindowStyleMaskTitled)
                | int(NSWindowStyleMaskClosable)
                | int(NSWindowStyleMaskMiniaturizable)
                | int(NSWindowStyleMaskFullSizeContentView)
            )
            native.setStyleMask_(mask)
            try:
                native.setTitle_("AIoScout")
                native.setTitlebarAppearsTransparent_(True)
                native.setTitleVisibility_(int(NSWindowTitleHidden))
                native.setMovableByWindowBackground_(False)
            except Exception:
                pass
            native.setOpaque_(True)
            native.setHasShadow_(True)
            _ShellApi._apply_titlebar_appearance(native)
            _ShellApi._set_standard_window_buttons(native, False)
            try:
                native.displayIfNeeded()
            except Exception:
                pass
            _ShellApi._refresh_content_layout(native)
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
    def _refresh_content_layout(native) -> None:
        """Force AppKit to re-layout after a style-mask change so the webview
        sits cleanly \u2014 never overlapping #btnReturnHome \u2014 under the
        restored native titlebar."""
        if native is None:
            return
        try:
            view = native.contentView()
            if view is not None:
                view.setNeedsLayout_(True)
                view.layoutSubtreeIfNeeded()
        except Exception:
            pass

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
        """Step A — synchronously restore the visible native titled chrome.

        The window is NEVER borderless on macOS: it is born ``Titled`` and the
        Half-Screen Launcher only hides the titlebar behind
        ``FullSizeContentView`` + a transparent titlebar (see
        ``_apply_launcher_style``).  Before the FIRST native fullscreen jump,
        this pre-flight puts the window back into the real titled chrome while
        it is still windowed:

          * ``setPresentationOptions_(NSApplicationPresentationDefault)``
            (0 — no stuck AutoHideMenuBar/HideMenuBar flags),
          * styleMask = ``Titled | Closable | Miniaturizable | Resizable``
            (``FullSizeContentView`` CLEARED, ``FullScreen`` preserved if the
            window is somehow already in a Fullscreen Space — e.g. an
            unmasked/borderless mask is repaired IN PLACE),
          * opaque titlebar + ``NSWindowTitleVisible``,
          * ``collectionBehavior`` includes ``FullScreenPrimary``,
          * re-query the three standard window buttons AFTER ``setStyleMask_``
            and unhide + enable each traffic light,
          * ``displayIfNeeded()``.

        Runs on the Cocoa main thread BEFORE the caller schedules
        ``toggleFullScreen:`` (Step B, via ``_enter_native_fullscreen``).

        Returns True when the window was already in native FullScreen.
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
            # Edge case: the window somehow enters a Fullscreen Space with a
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
        except Exception:
            pass
        _ShellApi._ensure_fullscreen_primary_behavior(native)
        # Re-query AFTER setStyleMask_ — AppKit may replace the button views
        # when the style mask changes — and show + enable each traffic light.
        _ShellApi._set_standard_window_buttons(native, True)
        try:
            native.displayIfNeeded()
        except Exception:
            pass
        _ShellApi._refresh_content_layout(native)
        return in_fullscreen

    def _enter_native_fullscreen(self, native) -> None:
        """Step A + Step B: titled chrome NOW, ``toggleFullScreen:`` next tick.

        Step A (``_prepare_fullscreen_chrome``) commits synchronously on the
        Cocoa main thread.  Step B is deferred one main-runloop beat
        (``_FULLSCREEN_PREFLIGHT_DELAY_S``) so AppKit has processed the
        style-mask change before it snapshots the window for the new
        Fullscreen Space.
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
        """Step B — invoke ``toggleFullScreen:`` after the Step-A commit.

        Runs on the Cocoa main thread one main-runloop beat later.  Skips the
        toggle if a newer window transition superseded/invalidated this
        request or if the window is already in native FullScreen.  Never
        toggles while the chromeless launcher chrome (FullSizeContentView) is
        still active: that would snapshot a titlebar-less window for the
        Fullscreen Space.
        """
        if native is None or self._fullscreen_enter_mode != expected_mode:
            return
        if self._window_mode != expected_mode:
            self._fullscreen_enter_mode = None
            return
        try:
            from AppKit import (
                NSWindowStyleMaskFullScreen,
                NSWindowStyleMaskFullSizeContentView,
            )

            mask = int(native.styleMask())
            if mask & int(NSWindowStyleMaskFullSizeContentView):
                # The chromeless launcher chrome was re-applied after Step A
                # (e.g. Home clicked during the pre-flight beat).  Re-run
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

        Half-Screen Start Page -> chromeless card (Titled + FullSizeContentView,
        transparent titlebar, hidden traffic lights); Full-Screen Start Page ->
        the real native titled window (same as the workspace).
        """
        if sys.platform != "darwin":
            return False
        native = getattr(window, "native", None) or getattr(window, "_window", None)
        if native is None:
            return False
        full_page = self._start_page_fullscreen()

        def _apply() -> None:
            if full_page:
                self._apply_workspace_style(native)
            else:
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
                return True
            try:
                window.resize(width, height)
                window.move(x, self._pywebview_top_y(y, height))
                return True
            except Exception:
                pass
        try:
            window.resize(width, height)
        except Exception:
            pass
        return False

    def _finish_launcher_restore(self, _attempt: int = 0) -> None:
        """Apply the chromeless Launcher card once any Fullscreen Space exit
        has finished.

        The style mask must not change while ``NSWindowStyleMaskFullScreen``
        is still set (it breaks macOS Spaces), so if the exit animation is
        still running (the FullScreen bit is still set) wait for it — the
        native NSWindowDidExitFullScreen notification and this bounded poll
        both converge here — and only then apply the launcher chrome
        (FullSizeContentView + transparent titlebar + hidden traffic lights,
        ``Titled`` stays ON) and recenter the 1040×680 card.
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
                    # running): never strip Titled here.  Poll until the bit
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
            self._apply_launcher_style(native)
            self._center_launcher_frame(native, window, 1040, 680)
            self._log_window_state("Launcher")

        _dispatch_ui(_apply)

    def on_window_entered_fullscreen(self) -> None:
        """windowDidEnterFullScreen_: transition settled — ensure the native
        traffic lights remain."""
        self._fullscreen_enter_mode = None
        self._fullscreen_exit_mode = None
        if self._window_mode != "workspace" or self._window is None:
            return
        native = getattr(self._window, "native", None) or getattr(self._window, "_window", None)
        if native is None:
            return

        def _apply() -> None:
            for button_index in (0, 1, 2):
                try:
                    button = native.standardWindowButton_(button_index)
                    if button is not None:
                        button.setHidden_(False)
                        button.setEnabled_(True)
                except Exception:
                    pass
            self._show_system_menu_bar("workspace fullscreen")
            self._log_window_state("Workspace")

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
                # Step A (synchronous titled chrome on the main thread) then
                # Step B (deferred toggleFullScreen_) so macOS snapshots a
                # real Titled frame with visible traffic lights when it
                # creates the Fullscreen Space.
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
            try:
                window.restore()
            except Exception:
                pass
            native = getattr(window, "native", None) or getattr(window, "_window", None)
            if sys.platform == "darwin" and native is not None:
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
                    # Step A restores the Titled frame BEFORE the deferred
                    # toggleFullScreen_ (Step B).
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
                # window goes back to the chromeless launcher card instead.
                self._fullscreen_enter_mode = None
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
        """Ctrl+Cmd+F / View > Toggle Full Screen."""
        window = self._window
        if window is None:
            return False
        if self._window_mode == "launcher":
            return self.enter_workspace_window()
        self._window_mode = "workspace"

        def _apply() -> None:
            native = getattr(window, "native", None) or getattr(window, "_window", None)
            if sys.platform == "darwin" and native is not None:
                try:
                    from AppKit import NSWindowStyleMaskFullScreen

                    in_fullscreen = bool(
                        int(native.styleMask()) & int(NSWindowStyleMaskFullScreen)
                    )
                except Exception:
                    in_fullscreen = False
                if in_fullscreen:
                    # Toggling OFF: leave the native Fullscreen Space; the
                    # exit notification re-applies the titled workspace style.
                    self._fullscreen_enter_mode = None
                    if self._fullscreen_exit_mode != "workspace":
                        self._fullscreen_exit_mode = "workspace"
                        try:
                            native.toggleFullScreen_(None)
                        except Exception:
                            pass
                    return
                try:
                    # Toggling ON: Step A (synchronous titled chrome) then
                    # Step B (deferred toggleFullScreen_), exactly like the
                    # Launcher -> Workspace transition.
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
        """No-op: the Launcher window is fixed-size (not resizable) by design.

        Kept so an older shell build's resize grips cannot change the frame.
        """
        return False

    def window_resize_to(self, dx=0, dy=0) -> bool:
        """No-op: the Launcher window is fixed-size (not resizable) by design."""
        return False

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
    On macOS the NSWindow is ALWAYS created with the native Titled frame
    (frameless=False) so AppKit initializes native fullscreen titlebar/menu
    tracking from birth; the Half-Screen Start Page looks chromeless via
    FullSizeContentView + a transparent titlebar + hidden traffic lights
    (see ``_apply_launcher_style``).  The Workspace shows the real macOS
    traffic lights / Windows min-max-close in a native titlebar strip ABOVE
    the webview, never over the HTML toolbar.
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
    # macOS: ALWAYS create the NSWindow with frameless=False.  pywebview's
    # frameless flag sticks on BrowserView.frameless and a frameless/borderless
    # NSWindow breaks AppKit's first fullscreen titlebar tracking (the 3-dot
    # slide-down titlebar only appeared after Esc + re-entering fullscreen).
    # The Half-Screen Start Page is made chromeless on load via
    # FullSizeContentView + transparent titlebar + hidden traffic lights while
    # NSWindowStyleMaskTitled stays ON (see _apply_launcher_style).  Windows /
    # Linux keep the frameless Half-Screen card (chrome is managed by
    # _winforms_apply_mode / GWL_STYLE).
    launch_fullscreen = shell_api._start_page_fullscreen()
    create_frameless = False if sys.platform == "darwin" else (not launch_fullscreen)
    window = webview.create_window(
        "AIoScout",
        f"http://127.0.0.1:{port}/",
        width=1040,
        height=680,
        min_size=(960, 640),
        resizable=True,
        frameless=create_frameless,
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

    def _on_loaded() -> None:
        # Half-Screen Start Page: chromeless card (Titled mask + FullSizeContentView
        # + transparent titlebar + hidden traffic lights — never borderless).
        # Full-Screen Start Page: real native titlebar (see enter_launcher_window).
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
