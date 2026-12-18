from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from onnx_vision_kit.errors import InputError, ManifestError
from onnx_vision_kit.manifest import InputSpec, ModelSpec
from onnx_vision_kit.preprocessing import prepare_input
from onnx_vision_kit.session import TensorInfo


def fake_model(shape, name="images"):
    return SimpleNamespace(inputs=[TensorInfo(name=name, shape=tuple(shape), type="tensor(float)")], outputs=[])


def test_stretch_nchw_values() -> None:
    image = Image.new("RGB", (2, 1))
    image.putpixel((0, 0), (255, 0, 0))
    image.putpixel((1, 0), (0, 255, 0))
    model = fake_model([1, 3, 4, 2])
    spec = ModelSpec.from_dict({"input": {"size": [2, 4], "layout": "nchw"}})
    prepared = prepare_input(image, model, spec)
    assert prepared.layout == "nchw"
    assert prepared.tensor.shape == (1, 3, 4, 2)
    assert prepared.resize == "stretch"
    assert prepared.input_size == (2, 4)
    assert prepared.tensor.dtype == np.float32
    assert prepared.tensor[0, 0, 0, 0] == pytest.approx(1.0)
    assert prepared.tensor[0, 0, 3, 1] == pytest.approx(0.0, abs=1e-6)
    assert prepared.tensor[0, 1, 0, 0] == pytest.approx(0.0)
    # Red column / green column should stay distinct after nearest-free resize.
    assert np.isclose(prepared.tensor[0, 2].sum(), 0.0)


def test_nhwc_and_mean_std() -> None:
    image = Image.new("RGB", (4, 4), (51, 102, 153))
    model = fake_model([1, 4, 4, 3])
    spec = ModelSpec.from_dict(
        {
            "input": {
                "size": [4, 4],
                "layout": "nhwc",
                "mean": [0.1, 0.2, 0.3],
                "std": [0.5, 0.5, 0.5],
                "interpolation": "nearest",
            }
        }
    )
    prepared = prepare_input(image, model, spec)
    assert prepared.layout == "nhwc"
    assert prepared.tensor.shape == (1, 4, 4, 3)
    expected = (np.array([51, 102, 153]) / 255.0 - np.array([0.1, 0.2, 0.3])) / 0.5
    assert np.allclose(prepared.tensor[0, 0, 0], expected, atol=1e-5)


def test_letterbox_geometry_and_box_mapping() -> None:
    image = Image.new("RGB", (640, 480), (10, 20, 30))
    model = fake_model([1, 3, 640, 640])
    spec = ModelSpec.from_dict({"input": {"size": [640, 640], "resize": "letterbox"}})
    prepared = prepare_input(image, model, spec)
    assert prepared.resize == "letterbox"
    assert prepared.scale_x == 1.0
    assert prepared.scale_y == 1.0
    assert (prepared.pad_top, prepared.pad_bottom) == (80, 80)
    assert (prepared.pad_left, prepared.pad_right) == (0, 0)
    assert prepared.tensor[0, 0, 0, 0] == pytest.approx(114 / 255.0)
    assert prepared.tensor[0, 0, 100, 100] == pytest.approx(10 / 255.0)
    boxes = np.array([[270, 230, 370, 330]], dtype=np.float32)
    mapped = prepared.to_original_boxes(boxes)
    assert np.allclose(mapped, [[270, 150, 370, 250]])
    meta = prepared.to_metadata()
    assert meta["padding"] == {"left": 0, "top": 80, "right": 0, "bottom": 80}


def test_center_crop_geometry() -> None:
    image = Image.new("RGB", (640, 480), (50, 60, 70))
    model = fake_model([1, 3, 224, 224])
    spec = ModelSpec.from_dict(
        {"input": {"size": [224, 224], "resize": "center_crop", "interpolation": "nearest"}}
    )
    prepared = prepare_input(image, model, spec)
    assert prepared.resize == "center_crop"
    assert prepared.input_size == (224, 224)
    assert prepared.scale_x == pytest.approx(299 / 640)
    assert prepared.crop_top == 0
    assert prepared.crop_left == (round(640 * 224 / 480) - 224) // 2
    meta = prepared.to_metadata()
    assert meta["crop"]["top"] == 0
    # A crop-space point maps back into the original frame.
    boxes = np.array([[0, 0, 224, 224]], dtype=np.float32)
    mapped = prepared.to_original_boxes(boxes)
    assert mapped[0, 0] == pytest.approx(prepared.crop_left / prepared.scale_x)
    assert mapped[0, 2] == pytest.approx((224 + prepared.crop_left) / prepared.scale_x)


def test_center_crop_ratio_matches_resize_shortest_side_pattern() -> None:
    image = Image.new("RGB", (640, 480), (10, 20, 30))
    model = fake_model([1, 3, 224, 224])
    spec = ModelSpec.from_dict(
        {
            "input": {
                "size": [224, 224],
                "resize": "center_crop",
                "crop_ratio": 256 / 224,
                "interpolation": "nearest",
            }
        }
    )
    prepared = prepare_input(image, model, spec)
    assert prepared.input_size == (224, 224)
    assert prepared.scale_x == pytest.approx(341 / 640)
    assert prepared.scale_y == pytest.approx(256 / 480)
    assert prepared.crop_top == 16
    assert prepared.crop_left == 58


def test_dynamic_size_required_and_mismatch_rejected() -> None:
    image = Image.new("RGB", (32, 32))
    dynamic_model = fake_model([1, 3, "height", "width"])
    with pytest.raises(ManifestError, match="dynamic spatial"):
        prepare_input(image, dynamic_model, ModelSpec())
    prepared = prepare_input(
        image, dynamic_model, ModelSpec.from_dict({"input": {"size": [16, 24]}})
    )
    assert prepared.tensor.shape == (1, 3, 24, 16)
    static_model = fake_model([1, 3, 32, 32])
    with pytest.raises(ManifestError, match="does not match"):
        prepare_input(image, static_model, ModelSpec.from_dict({"input": {"size": [16, 16]}}))


def test_grayscale_and_bgr() -> None:
    image = Image.new("RGB", (4, 4), (255, 0, 0))
    gray_model = fake_model([1, 1, 4, 4])
    prepared = prepare_input(
        image, gray_model, ModelSpec.from_dict({"input": {"size": [4, 4], "interpolation": "nearest"}})
    )
    assert prepared.channels == 1
    assert prepared.tensor.shape == (1, 1, 4, 4)
    assert np.allclose(prepared.tensor, 0.299, atol=0.01)
    bgr_model = fake_model([1, 3, 4, 4])
    bgr = prepare_input(
        image,
        bgr_model,
        ModelSpec.from_dict({"input": {"size": [4, 4], "color": "bgr", "interpolation": "nearest"}}),
    )
    assert bgr.tensor[0, 0, 0, 0] == pytest.approx(0.0)
    assert bgr.tensor[0, 2, 0, 0] == pytest.approx(1.0)


def test_wrong_input_name_and_multi_input() -> None:
    image = Image.new("RGB", (8, 8))
    model = fake_model([1, 3, 8, 8], name="actual")
    spec = ModelSpec.from_dict({"input": {"name": "other", "size": [8, 8]}})
    with pytest.raises(InputError, match="does not match"):
        prepare_input(image, model, spec)
    multi = SimpleNamespace(
        inputs=[
            TensorInfo("a", (1, 3, 8, 8), "tensor(float)"),
            TensorInfo("b", (1,), "tensor(float)"),
        ],
        outputs=[],
    )
    with pytest.raises(InputError, match="exactly one input"):
        prepare_input(image, multi, ModelSpec.from_dict({"input": {"size": [8, 8]}}))
