from __future__ import annotations

import base64

import numpy as np
import pytest
from PIL import Image

from onnx_vision_kit.errors import InputError, RenderError
from onnx_vision_kit.imaging import (
    class_color,
    colormap,
    draw_panel,
    image_to_data_url,
    load_image,
    save_image,
)


def test_load_image_from_paths_arrays_and_pil(tmp_path) -> None:
    path = tmp_path / "x.png"
    Image.new("RGB", (10, 8), (1, 2, 3)).save(path)
    assert load_image(path).size == (10, 8)
    assert load_image(str(path)).mode == "RGB"
    arr = np.zeros((4, 5, 3), dtype=np.uint8)
    arr[..., 0] = 255
    assert load_image(arr).getpixel((0, 0)) == (255, 0, 0)
    rgba = np.zeros((4, 5, 4), dtype=np.uint8)
    rgba[..., 1] = 255
    assert load_image(rgba).getpixel((0, 0)) == (0, 255, 0)
    assert load_image(Image.new("L", (4, 4), 128)).mode == "RGB"
    with pytest.raises(InputError):
        load_image(tmp_path / "missing.png")
    bad = tmp_path / "bad.png"
    bad.write_text("not an image", encoding="utf-8")
    with pytest.raises(InputError):
        load_image(bad)
    with pytest.raises(InputError):
        load_image(object())  # type: ignore[arg-type]


def test_save_and_data_url(tmp_path) -> None:
    image = Image.new("RGB", (6, 4), (10, 20, 30))
    out = save_image(image, tmp_path / "nested" / "out.png")
    assert out.is_file()
    assert load_image(out).size == (6, 4)
    data_url = image_to_data_url(image)
    assert data_url.startswith("data:image/png;base64,")
    decoded = base64.b64decode(data_url.split(",", 1)[1])
    assert decoded.startswith(b"\x89PNG")
    jpeg = image_to_data_url(image, "JPEG")
    assert jpeg.startswith("data:image/jpeg;base64,")


def test_colormaps_and_colors() -> None:
    values = np.linspace(0, 1, 12).reshape(3, 4)
    for name in ("viridis", "magma", "plasma", "gray"):
        out = colormap(values, name)
        assert out.shape == (3, 4, 3)
        assert out.dtype == np.uint8
    with pytest.raises(RenderError):
        colormap(values, "nope")
    colors = {class_color(i) for i in range(40)}
    assert len(colors) == 40
    assert all(len(color) == 3 for color in colors)


def test_draw_panel_changes_image() -> None:
    image = Image.new("RGB", (64, 48), (100, 100, 100))
    out = draw_panel(image, (5, 5, 40, 30), radius=6)
    assert out.size == image.size
    assert out.getpixel((10, 10)) != image.getpixel((10, 10))
