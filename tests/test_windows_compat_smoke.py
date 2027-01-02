"""Cross-platform smoke + design.md guard tests (Phase 1).

These tests are deliberately dependency-light: they do not start pywebview,
TensorFlow, a camera, or the HTTP server.  They pin the static rules that the
desktop shell and the cross-platform serial/preprocess contract must keep.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from image_preprocess import normalize_class_preprocess
from serial_device import parse_sync_header


REPO_ROOT = Path(__file__).resolve().parents[2]
SHELL = REPO_ROOT / "AIoScout_UI_Shell.html"


def _shell_text() -> str:
    assert SHELL.is_file(), f"missing shell: {SHELL}"
    return SHELL.read_text(encoding="utf-8")


def test_shell_has_no_sub_10px_css_fonts() -> None:
    text = _shell_text()
    sizes = [float(value) for value in re.findall(r"font-size:\s*([0-9]+(?:\.[0-9]+)?)px", text)]
    assert sizes, "expected at least one CSS font-size declaration"
    too_small = sorted({value for value in sizes if value < 10.0})
    assert not too_small, f"desktop shell contains <10px fonts: {too_small}"


def test_shell_never_mentions_imx219() -> None:
    assert "IMX219" not in _shell_text(), "user-facing shell must not name the camera module IMX219"


def test_shell_has_only_zero_border_radius() -> None:
    text = _shell_text()
    values = [value.strip() for value in re.findall(r"border-radius:\s*([^;!}\n]+)", text)]
    bad = sorted({value for value in values if not re.fullmatch(r"0(?:px)?", value)})
    assert not bad, f"desktop shell contains non-zero border-radius values: {bad}"


def test_shell_has_no_shadows_or_gradients() -> None:
    text = _shell_text()
    assert "box-shadow" not in text, "desktop shell must not use box-shadow"
    assert not re.search(r"(?:linear|radial|conic)-gradient\s*\(", text), "desktop shell must not use CSS gradients"


def test_shell_keeps_160_default_and_96_secondary_only() -> None:
    text = _shell_text()
    assert "160 × 160" in text
    # 96 × 96 must be confined to the two selectors that offer it as a
    # secondary option; no other surface may summarize an image tensor at 96.
    matches = re.findall(r".{0,90}96 × 96.{0,90}", text)
    assert matches
    for snippet in matches:
        assert ("<option" in snippet or "value=\"96 × 96\"" in snippet or "parseInt" in snippet), (
            f"96 × 96 leaked outside the Input size/Project Settings options: {snippet!r}"
        )


@pytest.mark.parametrize("raw", ["AA 55 AA", "0xAA55", "AA55", "0xAA 0x55", "aa55"])
def test_parse_sync_header_accepts_spaced_and_compact_forms(raw: str) -> None:
    assert parse_sync_header(raw), f"empty parse for {raw!r}"


def test_parse_sync_header_compact_and_spaced_agree() -> None:
    assert parse_sync_header("0xAA55") == parse_sync_header("AA 55")
    assert parse_sync_header("AA55AA") == parse_sync_header("AA 55 AA")
    assert parse_sync_header("AA 55 AA") == bytes([0xAA, 0x55, 0xAA])


def test_dark_threshold_accepts_full_0_255_range() -> None:
    cfg = normalize_class_preprocess({"mode": "auto_by_label", "bg_dark_thresh": 200, "bg_lum_thresh": 255})
    assert cfg["bg_dark_thresh"] == 200
    assert cfg["bg_lum_thresh"] == 255
    cfg_low = normalize_class_preprocess({"mode": "auto_by_label", "bg_dark_thresh": 17})
    assert cfg_low["bg_dark_thresh"] == 17
