"""Unit checks for the live ROI stabilizer and accuracy normalisation.

The green ROI box used to jitter with every live frame and jump between
unrelated blobs (and the full-frame fallback) when no plate was in view.
`_stabilize_live_boxes` is the fix: an IoU deadband, an EMA blend, and a
2-frame snap for genuine scene changes.  Uploads must pass through
untouched.

Run:
    .venv/bin/python -m pytest tests/test_preview_roi_stabilization.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import record_controller as rc


def _tracker():
    return rc.RecordController()


def test_upload_boxes_pass_through_and_reset_tracker():
    ctrl = _tracker()
    box = [0.2, 0.2, 0.6, 0.6]
    assert ctrl._stabilize_live_boxes("s", "sign", [box], live=False) == [box]
    # A previous live state must not leak into a later static upload.
    ctrl._stabilize_live_boxes("s", "sign", [[0.1, 0.1, 0.5, 0.5]], live=True)
    assert ctrl._stabilize_live_boxes("s", "sign", [box], live=False) == [box]
    assert not ctrl._roi_track


def test_first_live_box_is_adopted():
    ctrl = _tracker()
    box = [0.2, 0.2, 0.6, 0.6]
    assert ctrl._stabilize_live_boxes("s", "sign", [box], live=True) == [box]


def test_sub_percent_jitter_is_ignored():
    ctrl = _tracker()
    prev = [0.2, 0.2, 0.6, 0.6]
    ctrl._stabilize_live_boxes("s", "sign", [prev], live=True)
    jitter = [0.201, 0.2, 0.601, 0.6]
    out = ctrl._stabilize_live_boxes("s", "sign", [jitter], live=True)
    assert out == [prev], out


def test_moderate_change_is_blended_not_snapped():
    ctrl = _tracker()
    prev = [0.2, 0.2, 0.6, 0.6]
    ctrl._stabilize_live_boxes("s", "sign", [prev], live=True)
    moved = [0.3, 0.3, 0.7, 0.7]
    out = ctrl._stabilize_live_boxes("s", "sign", [moved], live=True)
    for got, old, new in zip(out[0], prev, moved):
        expected = rc.ROI_EMA_ALPHA * new + (1.0 - rc.ROI_EMA_ALPHA) * old
        assert abs(got - expected) < 1e-9, (out, expected)


def test_large_scene_change_needs_two_consecutive_frames():
    ctrl = _tracker()
    prev = [0.2, 0.2, 0.6, 0.6]
    jumped = [0.0, 0.0, 0.15, 0.15]
    ctrl._stabilize_live_boxes("s", "sign", [prev], live=True)
    held = ctrl._stabilize_live_boxes("s", "sign", [jumped], live=True)
    assert held == [prev], "one-frame false detection must not move the box"
    snapped = ctrl._stabilize_live_boxes("s", "sign", [jumped], live=True)
    assert snapped == [jumped], snapped


def test_all_slots_move_together_as_one_group():
    ctrl = _tracker()
    boxes = [[0.1, 0.2, 0.2, 0.6], [0.25, 0.2, 0.35, 0.6], [0.4, 0.2, 0.5, 0.6]]
    ctrl._stabilize_live_boxes("s", "sign", boxes, live=True)
    shifted = [[b[0] + 0.02, b[1], b[2] + 0.02, b[3]] for b in boxes]
    out = ctrl._stabilize_live_boxes("s", "sign", shifted, live=True)
    assert len(out) == 3
    for got, old, new in zip(out, boxes, shifted):
        assert old[0] < got[0] < new[0], (got, old, new)


def test_accuracy_fraction_one_is_one_hundred_percent():
    assert rc._accuracy_percent(1.0) == 100.0
    assert rc._accuracy_percent(0.86) == 86.0
    assert rc._accuracy_percent(78.0) == 78.0
    assert rc._accuracy_percent(None) is None
