from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import onnx
from onnx import helper, numpy_helper
from PIL import Image

from onnx_vision_kit.preprocessing import PreparedInput


def constant_model(
    path: str | Path,
    input_shape: list[int],
    outputs: Mapping[str, np.ndarray],
    *,
    input_name: str = "images",
    input_dtype: np.dtype | type = np.float32,
) -> Path:
    nodes = []
    output_infos = []
    for name, value in outputs.items():
        array = np.asarray(value)
        nodes.append(
            helper.make_node(
                "Constant",
                inputs=[],
                outputs=[name],
                value=numpy_helper.from_array(array, name=f"{name}_value"),
                name=f"const_{name}",
            )
        )
        output_infos.append(
            helper.make_tensor_value_info(
                name,
                helper.np_dtype_to_tensor_dtype(array.dtype),
                list(array.shape),
            )
        )
    graph_input = helper.make_tensor_value_info(
        input_name,
        helper.np_dtype_to_tensor_dtype(np.dtype(input_dtype)),
        list(input_shape),
    )
    graph = helper.make_graph(nodes, "constant_graph", [graph_input], output_infos)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def channel_classifier(path: str | Path, size: int = 8) -> Path:
    """A tiny real ONNX model: classify an image by its dominant RGB channel."""

    weights = numpy_helper.from_array(
        np.diag([4.0, 4.0, 4.0]).astype(np.float32), name="W"
    )
    nodes = [
        helper.make_node("GlobalAveragePool", ["images"], ["gap"], name="gap"),
        helper.make_node("Flatten", ["gap"], ["vector"], axis=1, name="flatten"),
        helper.make_node("MatMul", ["vector", "W"], ["logits"], name="matmul"),
    ]
    graph_input = helper.make_tensor_value_info("images", 1, [1, 3, size, size])
    graph_output = helper.make_tensor_value_info("logits", 1, [1, 3])
    graph = helper.make_graph(
        nodes,
        "channel_classifier",
        [graph_input],
        [graph_output],
        initializer=[weights],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def scaled_classifier(path: str | Path, size: int = 8) -> Path:
    """A two-input classifier: image features multiplied by a scalar feed."""

    weights = numpy_helper.from_array(
        np.diag([4.0, 4.0, 4.0]).astype(np.float32), name="W"
    )
    nodes = [
        helper.make_node("GlobalAveragePool", ["images"], ["gap"], name="gap"),
        helper.make_node("Flatten", ["gap"], ["vector"], axis=1, name="flatten"),
        helper.make_node("MatMul", ["vector", "W"], ["features"], name="matmul"),
        helper.make_node("Mul", ["features", "scale"], ["logits"], name="scale_mul"),
    ]
    graph_inputs = [
        helper.make_tensor_value_info("images", 1, [1, 3, size, size]),
        helper.make_tensor_value_info("scale", 1, [1, 1]),
    ]
    graph_output = helper.make_tensor_value_info("logits", 1, [1, 3])
    graph = helper.make_graph(
        nodes,
        "scaled_classifier",
        graph_inputs,
        [graph_output],
        initializer=[weights],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def solid_image(color: tuple[int, int, int], size: tuple[int, int] = (32, 24)) -> Image.Image:
    return Image.new("RGB", size, color)


def prepared_stub(
    *,
    input_size: tuple[int, int] = (32, 32),
    original_size: tuple[int, int] = (32, 32),
    resize: str = "stretch",
    pad_left: int = 0,
    pad_top: int = 0,
    pad_right: int = 0,
    pad_bottom: int = 0,
    crop_left: int = 0,
    crop_top: int = 0,
    scale_x: float | None = None,
    scale_y: float | None = None,
) -> PreparedInput:
    sx = scale_x if scale_x is not None else input_size[0] / original_size[0]
    sy = scale_y if scale_y is not None else input_size[1] / original_size[1]
    return PreparedInput(
        input_name="images",
        tensor=np.zeros((1, 3, input_size[1], input_size[0]), dtype=np.float32),
        original_size=original_size,
        input_size=input_size,
        layout="nchw",
        color="rgb",
        channels=3,
        resize=resize,
        scale_x=sx,
        scale_y=sy,
        pad_left=pad_left,
        pad_top=pad_top,
        pad_right=pad_right,
        pad_bottom=pad_bottom,
        crop_left=crop_left,
        crop_top=crop_top,
        mean=(0.0, 0.0, 0.0),
        std=(1.0, 1.0, 1.0),
        scale=1.0 / 255.0,
        dtype="float32",
    )
