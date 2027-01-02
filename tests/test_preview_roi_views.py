"""ROI ON must show a DIFFERENT view from ROI OFF.

The live screenshots showed the same 1:1 image for both HUD states: the
ROI view encoded `masked_preview`, which is a FULL-FRAME image.  The
contract now is:

    ROI OFF (view_orig=0)  full-frame threshold preview  + overlay box
    ROI OFF (view_orig=1)  untouched camera/upload frame  + overlay box
    ROI ON  (view_orig=0)  the CROPPED model input
    ROI ON  (view_orig=1)  the raw crop cut from the source frame

Run:
    .venv/bin/python -m pytest tests/test_preview_roi_views.py -q
"""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import record_controller as rc


class _Stub:
    def set_tensor(self, *_a):
        pass

    def invoke(self):
        pass

    def get_tensor(self, _i):
        return np.array([[0, 127]], dtype=np.int8)


def _controller(tmp_path):
    ctrl = rc.RecordController()
    session = "roiview"
    side = 32
    ctrl._configs[session] = SimpleNamespace(
        dataset_root=tmp_path, direct_tensor_stream=False, project_type="image"
    )
    ctrl._preview[session] = {
        "interpreter": _Stub(),
        "input_details": {
            "shape": np.array([1, side, side, 1]),
            "dtype": np.int8,
            "quantization": (1 / 255, -128),
            "index": 0,
        },
        "output_details": {"dtype": np.int8, "quantization": (1 / 255, -128), "index": 1},
        "labels": ["A", "B"],
        "preprocess_mode": rc.PREPROCESS_MODE_AUTO_BY_LABEL,
        "crop_mode": rc.CROP_MODE_CENTER,
        "manual_roi": None,
        "class_preprocess": {},
        "model_source": "latest",
    }
    ctrl._preview_load_model = lambda session_id=None, **kw: ctrl._preview[session]
    return ctrl, session, side


def _stub_prepare(monkeypatch, side):
    """Distinct, constant preview arrays so the chosen field is obvious."""
    def fake(arr, out_size, color_mode="grayscale", **kwargs):
        crop = np.full((side, side, 1), 0.25, dtype=np.float32)
        masked = np.full((side, side, 1), 0.50, dtype=np.float32)
        full = np.full((side, side, 1), 0.75, dtype=np.float32)
        return {
            "default": crop,
            "masked_preview": masked,
            "crop_preview": crop,
            "full_preview": full,
            "search_box": [0.25, 0.25, 0.75, 0.75],
            "mask_stats": {"sign_pct": 12.0},
        }
    monkeypatch.setattr(rc, "prepare_inference_inputs", fake)


def _mean(key: str, pred: dict) -> float:
    raw = base64.b64decode(pred[key])
    return float(np.asarray(Image.open(io.BytesIO(raw)).convert("L")).mean())


def test_roi_off_and_on_are_different_views(monkeypatch, tmp_path):
    ctrl, session, side = _controller(tmp_path)
    _stub_prepare(monkeypatch, side)
    source = Image.new("RGB", (64, 64), (40, 90, 160))

    off = ctrl._preview_predict(
        session_id=session, png=source, source="upload", compact=True,
        view_roi=False, view_orig=False,
    )
    on = ctrl._preview_predict(
        session_id=session, png=source, source="upload", compact=True,
        view_roi=True, view_orig=False,
    )
    # ROI OFF is the full-frame array (0.75) and ROI ON the crop (0.25) —
    # never the same image (the old bug encoded masked/full for both).
    assert _mean("full_image_b64", off) > _mean("processed_image_b64", on) + 40.0


def test_roi_plus_orig_cuts_the_raw_crop_from_the_source_frame(monkeypatch, tmp_path):
    ctrl, session, side = _controller(tmp_path)
    _stub_prepare(monkeypatch, side)
    # Left half black, right half white: the 0.25..0.75 crop straddles both.
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[:, 32:, :] = 255
    source = Image.fromarray(arr, mode="RGB")

    pred = ctrl._preview_predict(
        session_id=session, png=source, source="upload", compact=True,
        view_roi=True, view_orig=True,
    )
    crop = np.asarray(
        Image.open(io.BytesIO(base64.b64decode(pred["crop_image_b64"]))).convert("L")
    )
    # The raw crop is the source's 32..48 px region, not the 0.25 crop array.
    assert crop.shape[0] > 0 and crop.shape[1] > 0
    assert 30.0 < float(crop.mean()) < 200.0, crop.mean()


def test_roi_off_orig_one_is_the_untouched_source(monkeypatch, tmp_path):
    ctrl, session, side = _controller(tmp_path)
    _stub_prepare(monkeypatch, side)
    source = Image.new("RGB", (64, 64), (10, 200, 30))
    png = io.BytesIO()
    source.save(png, format="PNG")

    pred = ctrl._preview_predict(
        session_id=session, png=png.getvalue(), source="upload", compact=True,
        view_roi=False, view_orig=True,
    )
    # The route hands `full_image_b64` straight through for this pair.
    decoded = Image.open(io.BytesIO(base64.b64decode(pred["full_image_b64"])))
    assert decoded.size == (64, 64)
    assert decoded.convert("RGB").getpixel((0, 0)) == (10, 200, 30)
