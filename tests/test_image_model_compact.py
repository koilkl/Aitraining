"""Image-project CNN head size / TFLM-compatibility regression tests.

`trainer.classifier_head_layers` used to Flatten the 20x20x128 map from the
shared conv stack straight into Dense(128).  At the image project's default
160x160 input that single Dense owned 6.55M weights and the INT8 .tflite
exported at ~6.6 MB (2.4 MB at 96x96).  The head now adds one MaxPool2D and a
1x1 Conv2D(16) bottleneck before Flatten, so the same 160x160 model exports
at ~306 KiB and 96x96 at ~178 KiB while emitting only ops the TFLite Micro
resolver already registers (no MEAN from GlobalAveragePooling2D).

Run:
    .venv/bin/python tests/test_image_model_compact.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tensorflow as tf  # noqa: E402

import trainer  # noqa: E402

GIB = 1024
# The acceptable INT8 footprint for an image-project model (the task's
# 100 KB - 400 KB budget; 160x160 lands at ~306 KiB).
MIN_INT8_BYTES = 100 * GIB
MAX_INT8_BYTES = 400 * GIB

# Fallback Add<Name>() -> TFLite op mapping, used only if the shipped header
# parser finds nothing (the header is the source of truth for "ops already
# registered in model_resolver.h").
_ADD_TO_TFLITE_OP = {
    "Conv2D": "CONV_2D",
    "MaxPool2D": "MAX_POOL_2D",
    "Shape": "SHAPE",
    "StridedSlice": "STRIDED_SLICE",
    "Pack": "PACK",
    "Reshape": "RESHAPE",
    "FullyConnected": "FULLY_CONNECTED",
    "Softmax": "SOFTMAX",
    "Mean": "MEAN",
}


def _build(img_size: int, color_mode: str = "grayscale", num_classes: int = 2) -> tf.keras.Model:
    cfg = trainer.TrainConfig(img_size=img_size, color_mode=color_mode)
    channels = 1 if color_mode == "grayscale" else 3
    return trainer.build_model((img_size, img_size, channels), num_classes, cfg)


def _convert_int8(model: tf.keras.Model, img_size: int, color_mode: str = "grayscale") -> bytes:
    channels = 1 if color_mode == "grayscale" else 3
    sample = np.random.default_rng(0).random((1, img_size, img_size, channels)).astype(np.float32)

    def rep():
        for _ in range(12):
            yield [sample]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def _interpreter(tflite_bytes: bytes) -> tf.lite.Interpreter:
    interp = tf.lite.Interpreter(
        model_content=tflite_bytes,
        experimental_op_resolver_type=(
            tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
        ),
    )
    interp.allocate_tensors()
    return interp


def _ops(tflite_bytes: bytes) -> list:
    interp = _interpreter(tflite_bytes)
    ops = []
    for detail in interp._get_ops_details():
        op = str(detail.get("op_name") or "")
        if op and op != "DELEGATE" and op not in ops:
            ops.append(op)
    return ops


def _resolver_header_ops() -> set:
    """TFLite op names the shipped TFLite_Sign model_resolver.h registers."""
    header = REPO / "TFLite_Sign" / "model_resolver.h"
    if not header.exists():
        return set(_ADD_TO_TFLITE_OP.values())
    names = re.findall(r"resolver\.Add(\w+)\(\)", header.read_text(encoding="utf-8"))
    return {_ADD_TO_TFLITE_OP[n] for n in names if n in _ADD_TO_TFLITE_OP}


def _flatten_input_dims(model: tf.keras.Model) -> int:
    flatten = [l for l in model.layers if isinstance(l, tf.keras.layers.Flatten)]
    assert len(flatten) == 1
    shape = flatten[0].input.shape
    dims = 1
    for d in list(shape)[1:]:
        dims *= int(d)
    return dims


def test_head_pools_and_bottlenecks_before_flatten():
    model = _build(160)
    # 160 -> 80 -> 40 -> 20 (backbone) -> 10 (head pool) x16 bottleneck.
    assert _flatten_input_dims(model) == 10 * 10 * 16
    names = [type(l).__name__ for l in model.layers]
    flat_idx = names.index("Flatten")
    bottleneck = model.layers[flat_idx - 1]
    assert isinstance(bottleneck, tf.keras.layers.Conv2D)
    assert bottleneck.filters == 16
    assert bottleneck.kernel_size == (1, 1)
    assert isinstance(model.layers[flat_idx - 2], tf.keras.layers.MaxPooling2D)
    # The old bare-Flatten head fed 51,200 floats into Dense(128); the Dense
    # kernel must no longer be the multi-MB tensor it used to be.
    dense = [l for l in model.layers if isinstance(l, tf.keras.layers.Dense)][0]
    assert dense.kernel.shape == (10 * 10 * 16, max(int(trainer.TrainConfig().dense_units), 64))


def test_160_image_model_is_compact_and_int8_convertible():
    model = _build(160, "grayscale", 2)
    assert model.count_params() < 400_000, model.count_params()
    tflite_bytes = _convert_int8(model, 160, "grayscale")
    assert MIN_INT8_BYTES <= len(tflite_bytes) <= MAX_INT8_BYTES, (
        f"160x160 INT8 model is {len(tflite_bytes):,} bytes, expected 100-400 KiB"
    )
    interp = _interpreter(tflite_bytes)
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    assert tuple(int(x) for x in inp["shape"]) == (1, 160, 160, 1)
    interp.set_tensor(inp["index"], np.zeros(inp["shape"], dtype=np.int8))
    interp.invoke()
    assert tuple(interp.get_tensor(out["index"]).shape) == (1, 2)


def test_160_rgb_image_model_stays_in_budget():
    model = _build(160, "rgb", 2)
    assert model.count_params() < 400_000, model.count_params()
    tflite_bytes = _convert_int8(model, 160, "rgb")
    assert MIN_INT8_BYTES <= len(tflite_bytes) <= MAX_INT8_BYTES, len(tflite_bytes)


def test_96_image_model_is_within_budget():
    model = _build(96, "grayscale", 2)
    assert model.count_params() < 400_000, model.count_params()
    assert _flatten_input_dims(model) == 6 * 6 * 16
    tflite_bytes = _convert_int8(model, 96, "grayscale")
    assert MIN_INT8_BYTES <= len(tflite_bytes) <= MAX_INT8_BYTES, len(tflite_bytes)


def test_image_model_ops_are_in_the_shipped_tflm_resolver():
    tflite_bytes = _convert_int8(_build(160, "grayscale", 2), 160, "grayscale")
    ops = set(_ops(tflite_bytes))
    registered = _resolver_header_ops()
    assert ops <= registered, f"ops missing from model_resolver.h: {sorted(ops - registered)}"
    # GlobalAveragePooling2D would emit MEAN, which the shipped glyph
    # resolver does not register — the bottleneck head must not need it.
    assert "MEAN" not in ops


def test_odd_and_small_input_sizes_build():
    # The extra head pool uses padding="same" so odd maps round up instead of
    # erroring; these sizes must at least build (and keep the head shape).
    for side in (48, 64, 72, 100, 192):
        model = _build(side)
        assert any(isinstance(l, tf.keras.layers.MaxPooling2D) for l in model.layers)
        assert model.count_params() < 500_000, (side, model.count_params())


if __name__ == "__main__":
    raise SystemExit(__import__("pytest").main([__file__, "-q"]))
