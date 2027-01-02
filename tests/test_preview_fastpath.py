"""Regression tests for the window/toolbar/training/preview performance pass.

Covers the four live-testing regressions:

1. Exiting native fullscreen inside a workspace keeps the titled mask and the
   traffic lights (no Borderless strip) and retries while the exit animation
   still reports NSWindowStyleMaskFullScreen.
2. The in-app system menu and every workspace toolbar control stay present and
   wired when the native macOS menu is mounted.
3. The auto-search fast paths are output-identical to the reference flood fill
   (cv2 labelling + argwhere-only scan change speed, not boxes).
4. Compact live previews encode ONLY the requested stage image, and skip the
   unused preview arrays.
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
SHELL = REPO_ROOT / "AIoScout_UI_Shell.html"


# ── FIX 1: workspace fullscreen / green zoom button ────────────────────────
class _FakeButton:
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


class _FakeNative:
    def __init__(self, mask: int = 0):
        from AppKit import NSWindowStyleMaskFullScreen

        self.mask = int(mask)
        self.fullscreen_bit = int(NSWindowStyleMaskFullScreen)
        self.buttons = [_FakeButton() for _ in range(3)]
        self.frame = None
        self.collection_behavior = None
        self.opaque = None

    def styleMask(self):
        return self.mask

    def setStyleMask_(self, mask):
        self.mask = int(mask)

    def setCollectionBehavior_(self, value):
        self.collection_behavior = int(value)

    def setOpaque_(self, value):
        self.opaque = bool(value)

    def setTitleVisibility_(self, _value):
        pass

    def setTitlebarAppearsTransparent_(self, _value):
        pass

    def standardWindowButton_(self, index):
        return self.buttons[int(index)]

    def contentView(self):
        return None

    def layer(self):
        return None

    def setFrame_display_(self, frame, _display):
        self.frame = frame

    def makeKeyAndOrderFront_(self, _):
        pass

    def toggleFullScreen_(self, _):
        pass


class _FakeWindow:
    def __init__(self, native):
        self.native = native

    def restore(self):
        pass

    def resize(self, *_a):
        pass

    def move(self, *_a):
        pass


def test_workspace_exit_fullscreen_keeps_traffic_lights(monkeypatch):
    import desktop_launcher

    monkeypatch.setattr(desktop_launcher, "_dispatch_ui", lambda cb: cb() or True)
    monkeypatch.setattr(desktop_launcher._ShellApi, "_show_system_menu_bar", staticmethod(lambda *_: None))
    monkeypatch.setattr(desktop_launcher._ShellApi, "_log_window_state", lambda *_: None)

    native = _FakeNative(mask=0)
    api = desktop_launcher._ShellApi()
    api.bind(_FakeWindow(native))
    api._window_mode = "workspace"
    api.on_window_restored()

    from AppKit import (
        NSWindowStyleMaskBorderless,
        NSWindowStyleMaskClosable,
        NSWindowStyleMaskMiniaturizable,
        NSWindowStyleMaskResizable,
        NSWindowStyleMaskTitled,
    )

    assert native.mask & NSWindowStyleMaskTitled
    assert native.mask & NSWindowStyleMaskClosable
    assert native.mask & NSWindowStyleMaskMiniaturizable
    assert native.mask & NSWindowStyleMaskResizable
    assert native.mask != NSWindowStyleMaskBorderless
    # All three lights visible AND enabled (the green one is the way back).
    assert all((not b.hidden) and b.enabled for b in native.buttons)


def test_workspace_exit_fullscreen_retries_during_animation(monkeypatch):
    import desktop_launcher

    monkeypatch.setattr(desktop_launcher, "_dispatch_ui", lambda cb: cb() or True)
    started = []

    class _Timer:
        def __init__(self, interval, function):
            started.append((interval, function))
            self.daemon = False

        def start(self):
            pass

    monkeypatch.setattr(desktop_launcher.threading, "Timer", _Timer)
    native = _FakeNative(mask=16384)  # still reports FullScreen
    api = desktop_launcher._ShellApi()
    api.bind(_FakeWindow(native))
    api._window_mode = "workspace"
    api.on_window_restored(0)
    assert started and started[0][0] == 0.15
    assert native.mask == 16384  # untouched while the exit is animating


def test_launcher_exit_fullscreen_strips_to_borderless(monkeypatch):
    import desktop_launcher

    monkeypatch.setattr(desktop_launcher, "_dispatch_ui", lambda cb: cb() or True)
    monkeypatch.setattr(desktop_launcher._ShellApi, "_visible_screen_rect", staticmethod(lambda: (0, 0, 1440, 900)))
    monkeypatch.setattr(desktop_launcher._ShellApi, "_log_window_state", lambda *_: None)

    native = _FakeNative(mask=0)
    api = desktop_launcher._ShellApi()
    api.bind(_FakeWindow(native))
    api._window_mode = "launcher"
    api.on_window_restored()

    from AppKit import NSWindowStyleMaskBorderless

    assert native.mask == NSWindowStyleMaskBorderless
    assert native.frame is not None
    assert int(native.frame.size.width) == 1040
    assert int(native.frame.size.height) == 680


def test_view_menu_has_toggle_full_screen():
    import desktop_launcher

    labels = [item[1] for item in dict(desktop_launcher._MENU_SPEC)["View"] if item is not None]
    assert any("Toggle Full Screen" in label for label in labels)
    html = SHELL.read_text(encoding="utf-8")
    assert "event.ctrlKey && event.metaKey" in html
    assert "handleCommand('toggle-fullscreen')" in html


# ── FIX 2: toolbar stays visible + wired with the native menu mounted ─────
def test_workspace_toolbar_controls_exist_and_stay_visible():
    html = SHELL.read_text(encoding="utf-8")
    for control in (
        "btnReturnHome",
        "btnSystemMenu",
        "systemMenu",
        "toolbarWebcamSelect",
        "toolbarPortSelect",
        "btnRescanPorts",
        "toolbarInputSize",
        "toolbarChannels",
        "wsProjectBadge",
        "btnTutorial",
        "classViewToggle",
    ):
        assert f'id="{control}"' in html, control
    # Mounting the native menu must never hide the in-app menu wrapper.
    set_mounted = html[html.index("function setNativeMenuMounted"): html.index("window.AIoScoutNativeMenu")]
    assert "wrap.hidden = false" in set_mounted
    assert "wrap.hidden = true" not in set_mounted
    # Every top-level toolbar control has a handler bound.
    for control in (
        "btnReturnHome",
        "btnTutorial",
        "btnRescanPorts",
        "toolbarWebcamSelect",
        "toolbarPortSelect",
        "toolbarInputSize",
        "toolbarChannels",
        "wsProjectBadge",
        "btnSystemMenu",
    ):
        assert f"$('#{control}').addEventListener" in html, control
    # The system menu dropdown still dispatches every [data-cmd].
    assert "data-cmd=\"toggle-fullscreen\"" in html
    assert "#systemMenu [data-cmd]" in html


def test_preview_css_and_scheduler_are_snappy():
    html = SHELL.read_text(encoding="utf-8")
    assert re.search(r"\.out-fill\{[^}]*transition:width \.06s linear", html)
    # Adaptive remainder-of-period scheduling, not a fixed post-completion sleep.
    assert "const period = preview.source === 'device' ? 45 : 52;" in html
    assert "period - elapsed" in html
    # Upload mode is event driven (no continuous polling).
    assert "if (preview.source === 'upload') return;" in html


# ── FIX 3: search-box fast paths are output-identical ─────────────────────
def _reference_connected_bbox(mask, seed_x, seed_y):
    """The pre-optimisation 4-connected BFS, verbatim."""
    h, w = mask.shape
    if h <= 0 or w <= 0:
        return None
    sx = int(max(0, min(w - 1, seed_x)))
    sy = int(max(0, min(h - 1, seed_y)))
    if not mask[sy, sx]:
        return None
    visited = np.zeros_like(mask, dtype=bool)
    stack = [(sx, sy)]
    visited[sy, sx] = True
    min_x = max_x = sx
    min_y = max_y = sy
    while stack:
        px, py = stack.pop()
        min_x = min(min_x, px)
        max_x = max(max_x, px)
        min_y = min(min_y, py)
        max_y = max(max_y, py)
        if px > 0 and mask[py, px - 1] and not visited[py, px - 1]:
            visited[py, px - 1] = True
            stack.append((px - 1, py))
        if px + 1 < w and mask[py, px + 1] and not visited[py, px + 1]:
            visited[py, px + 1] = True
            stack.append((px + 1, py))
        if py > 0 and mask[py - 1, px] and not visited[py - 1, px]:
            visited[py - 1, px] = True
            stack.append((px, py - 1))
        if py + 1 < h and mask[py + 1, px] and not visited[py + 1, px]:
            visited[py + 1, px] = True
            stack.append((px, py + 1))
    return min_x, min_y, max_x, max_y


def test_connected_bbox_fast_path_matches_reference():
    import image_preprocess as ip

    rng = np.random.default_rng(1234)
    for _ in range(120):
        h, w = int(rng.integers(1, 40)), int(rng.integers(1, 40))
        mask = rng.random((h, w)) < float(rng.uniform(0.2, 0.9))
        if not mask.any():
            continue
        ys, xs = np.nonzero(mask)
        i = int(rng.integers(0, len(xs)))
        seed = (int(xs[i]), int(ys[i]))
        assert ip._connected_bbox_from_seed(mask, *seed) == _reference_connected_bbox(mask, *seed)


def test_focus_bbox_matches_reference_implementation(monkeypatch):
    import image_preprocess as ip

    rng = np.random.default_rng(7)
    frames = []
    for _ in range(6):
        frame = np.full((96, 96), 235, np.uint8)
        y = int(rng.integers(18, 50))
        x = int(rng.integers(18, 50))
        frame[y:y + 30, x:x + 30] = int(rng.integers(5, 80))
        frames.append(frame)

    fast = [ip._focus_bbox(frame) for frame in frames]
    monkeypatch.setattr(ip, "_connected_bbox_from_seed", _reference_connected_bbox)
    slow = [ip._focus_bbox(frame) for frame in frames]
    assert fast == slow


# ── FIX 4: compact preview encodes only the active stage view ─────────────
class _StubInterpreter:
    def __init__(self):
        self.invocations = 0

    def set_tensor(self, _index, _value):
        pass

    def invoke(self):
        self.invocations += 1

    def get_tensor(self, _index):
        return np.array([[0, 127]], dtype=np.int8)


def _preview_controller(tmp_path):
    import record_controller as rc

    ctl = rc.RecordController()
    session = "fastpath"
    interp = _StubInterpreter()
    ctl._configs[session] = SimpleNamespace(
        dataset_root=tmp_path,
        direct_tensor_stream=False,
        project_type="image",
    )
    ctl._preview[session] = {
        "interpreter": interp,
        "input_details": {
            "shape": np.array([1, 28, 28, 1]),
            "dtype": np.int8,
            "quantization": (1.0 / 255.0, -128),
            "index": 0,
        },
        "output_details": {
            "dtype": np.int8,
            "quantization": (1.0 / 255.0, -128),
            "index": 1,
        },
        "labels": ["A", "B"],
        "preprocess_mode": rc.PREPROCESS_MODE_AUTO_BY_LABEL,
        "crop_mode": rc.CROP_MODE_AUTO_SEARCH,
        "manual_roi": None,
        "class_preprocess": {},
        "model_source": "latest",
    }
    # The seeded entry IS the loaded model for this unit test (no run dir on
    # disk); bypass the deployed/latest stamp lookup.
    ctl._preview_load_model = lambda session_id: ctl._preview[session_id]
    img = Image.new("RGB", (64, 64), (240, 240, 240))
    for y in range(20, 44):
        for x in range(20, 44):
            img.putpixel((x, y), (20, 20, 20))
    return ctl, session, img


def _stub_prepare(monkeypatch):
    import record_controller as rc

    seen = {}

    def fake_prepare(arr, out_size, color_mode="grayscale", **kwargs):
        seen["previews"] = kwargs.get("previews")
        model_input = np.zeros((int(out_size), int(out_size), 1), dtype=np.float32)
        full = np.full_like(model_input, 255.0, dtype=np.float32)
        return {
            "default": model_input,
            "masked_preview": model_input,
            "crop_preview": model_input,
            "full_preview": full,
            "search_box": [0.2, 0.2, 0.8, 0.8],
            "mask_stats": {"sign_pct": 12.0},
        }

    monkeypatch.setattr(rc, "prepare_inference_inputs", fake_prepare)
    return seen


def test_compact_roi_encodes_only_processed(monkeypatch, tmp_path):
    seen = _stub_prepare(monkeypatch)
    ctl, session, img = _preview_controller(tmp_path)
    pred = ctl._preview_predict(
        session_id=session, png=img, source="webcam", compact=True, view_roi=True
    )
    assert seen["previews"] is False
    assert pred["processed_image_b64"]
    assert pred["crop_image_b64"] == ""
    assert pred["full_image_b64"] == ""


def test_compact_default_encodes_only_full_preview(monkeypatch, tmp_path):
    seen = _stub_prepare(monkeypatch)
    ctl, session, img = _preview_controller(tmp_path)
    pred = ctl._preview_predict(
        session_id=session, png=img, source="webcam", compact=True
    )
    assert seen["previews"] is True
    assert pred["full_image_b64"]
    assert pred["processed_image_b64"] == ""
    assert pred["crop_image_b64"] == ""


def test_compact_roi_plus_orig_encodes_only_raw_crop(monkeypatch, tmp_path):
    seen = _stub_prepare(monkeypatch)
    ctl, session, img = _preview_controller(tmp_path)
    pred = ctl._preview_predict(
        session_id=session, png=img, source="webcam", compact=True,
        view_roi=True, view_orig=True,
    )
    assert seen["previews"] is False
    assert pred["crop_image_b64"]
    assert pred["processed_image_b64"] == ""
    assert pred["full_image_b64"] == ""
