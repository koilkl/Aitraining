"""Synthetic sign previews must composite GLYPHS, not whole sample scenes.

Class samples are saved at capture resolution.  `_dataset_glyph_alpha`
used to Otsu-crop such a photo to its ink bbox and paste the result into
a synthetic slot — which put the entire camera frame in a character cell
(the reported "robot car in slot 3" bug).  A multi-glyph sample must now
go through the sign front-end and yield only its own class's glyph; a
tight single-glyph sample keeps the direct path.

Run:
    .venv/bin/python -m pytest tests/test_sign_synth_segmentation.py -q
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import ocr_dataset as od
from ocr_preprocess import binarize_ink, otsu_threshold_u8, split_sign_glyph_boxes


def _scene(seed: int = 4) -> np.ndarray:
    """A whole A-1-7 board in a full camera-style frame."""
    return od.render_template_sign_frame(["A", "1", "7"], side=160, seed=seed)


def test_scene_sample_yields_one_glyph_not_the_whole_frame():
    with tempfile.TemporaryDirectory() as td:
        dataset = Path(td) / "tm_dataset"
        (dataset / "7").mkdir(parents=True)
        Image.fromarray(_scene(), mode="L").save(dataset / "7" / "board.png")
        rng = np.random.default_rng(0)
        alpha = od._dataset_glyph_alpha(
            "7",
            dataset,
            rng,
            sequences=[["A", "1", "7"]],
            reading_order="ltr",
        )
    assert alpha is not None, "the scene sample produced no alpha"
    height, width = alpha.shape
    # A '7' is a single character: not a 160 px-wide scene strip.
    assert height >= 12 and width >= 6, alpha.shape
    assert width < 1.6 * height, ("the whole scene leaked in", alpha.shape)
    # ...and it occupies a small fraction of the frame it came from.
    assert height * width < 0.25 * 160 * 160, alpha.shape
    assert 0.0 < float(alpha.max()) <= 1.0


def test_tight_glyph_sample_still_uses_its_own_otsu_alpha():
    glyph = np.asarray(od._synthetic_glyph_28("A"), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as td:
        dataset = Path(td) / "tm_dataset"
        (dataset / "A").mkdir(parents=True)
        Image.fromarray(glyph, mode="L").save(dataset / "A" / "glyph.png")
        rng = np.random.default_rng(0)
        alpha = od._dataset_glyph_alpha("A", dataset, rng, sequences=[["A", "1", "7"]])
    assert alpha is not None
    assert alpha.ndim == 2 and alpha.size > 0
    assert 0.0 < float(alpha.max()) <= 1.0


def test_unmappable_scene_falls_back_to_the_bank():
    """A multi-glyph scene that matches none of the plate list is not
    pasted whole — `None` lets the EMNIST bank draw the glyph."""
    with tempfile.TemporaryDirectory() as td:
        dataset = Path(td) / "tm_dataset"
        (dataset / "7").mkdir(parents=True)
        Image.fromarray(_scene(), mode="L").save(dataset / "7" / "board.png")
        rng = np.random.default_rng(0)
        alpha = od._dataset_glyph_alpha(
            "7",
            dataset,
            rng,
            sequences=[["B", "2", "4"]],  # the scene is not this plate
            reading_order="ltr",
        )
    assert alpha is None


def test_composited_plate_still_splits_into_three_glyphs():
    with tempfile.TemporaryDirectory() as td:
        dataset = Path(td) / "tm_dataset"
        for ch in ("A", "1", "7"):
            (dataset / ch).mkdir(parents=True)
            Image.fromarray(_scene(), mode="L").save(dataset / ch / "board.png")
        png = od.synthesize_sign_preview_png(
            ["A", "1", "7"],
            dataset_root=dataset,
            seed=7,
            sample_sequences=[["A", "1", "7"]],
            sample_reading_order="ltr",
        )
    import io

    plate = np.asarray(Image.open(io.BytesIO(png)).convert("L"), dtype=np.uint8)
    ink = binarize_ink(plate, otsu_threshold_u8(plate), polarity=od.INK_DARK)
    boxes = split_sign_glyph_boxes(ink, count=3)
    assert len(boxes) == 3, boxes
