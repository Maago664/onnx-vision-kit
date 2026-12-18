"""Create the tiny synthetic demo models and sample images used in the README.

Requires the optional ``onnx`` package (``pip install "onnx-vision-kit[onnx]"``).
The generated files are deterministic and small enough to commit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import onnx
from onnx import helper, numpy_helper
import numpy as np
from PIL import Image, ImageDraw


def _save(model: onnx.ModelProto, path: Path) -> None:
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def make_classifier(path: Path) -> None:
    size = 8
    weights = numpy_helper.from_array(np.diag([4.0, 4.0, 4.0]).astype(np.float32), name="W")
    nodes = [
        helper.make_node("GlobalAveragePool", ["images"], ["gap"], name="gap"),
        helper.make_node("Flatten", ["gap"], ["vector"], axis=1, name="flatten"),
        helper.make_node("MatMul", ["vector", "W"], ["logits"], name="matmul"),
    ]
    graph_input = helper.make_tensor_value_info("images", 1, [1, 3, size, size])
    graph_output = helper.make_tensor_value_info("logits", 1, [1, 3])
    graph = helper.make_graph(nodes, "ovk_demo_classifier", [graph_input], [graph_output], initializer=[weights])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    _save(model, path)


def make_detector(path: Path) -> None:
    # Output layout is (1, 4 + num_classes, num_anchors).
    anchors = np.zeros((1, 6, 2), dtype=np.float32)
    # anchor 0: a "box" near the top-left with class 0 score 0.92
    anchors[0, :, 0] = [24, 24, 16, 16, 0.92, 0.02]
    # anchor 1: a "circle" near the bottom-right with class 1 score 0.88
    anchors[0, :, 1] = [44, 40, 12, 10, 0.05, 0.88]
    nodes = [
        helper.make_node(
            "Constant",
            inputs=[],
            outputs=["output0"],
            value=numpy_helper.from_array(anchors, name="anchors"),
            name="const_output0",
        )
    ]
    graph_input = helper.make_tensor_value_info("images", 1, [1, 3, 64, 64])
    graph_output = helper.make_tensor_value_info("output0", 1, [1, 6, 2])
    graph = helper.make_graph(nodes, "ovk_demo_detector", [graph_input], [graph_output])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    _save(model, path)


def write_manifests(out: Path) -> None:
    classifier_manifest = {
        "schema": "ovk.manifest.v1",
        "name": "ovk-color-classifier-demo",
        "description": "Synthetic demo model that classifies the dominant RGB channel.",
        "task": "classification",
        "labels": ["red", "green", "blue"],
        "input": {"size": [8, 8], "resize": "stretch"},
        "params": {"top_k": 3, "activation": "auto"},
    }
    detector_manifest = {
        "schema": "ovk.manifest.v1",
        "name": "ovk-fixed-detector-demo",
        "description": "Synthetic demo model that always emits two boxes.",
        "task": "detection",
        "labels": ["box", "circle"],
        "input": {"size": [64, 64], "resize": "letterbox"},
        "params": {"format": "yolov8", "confidence": 0.25, "iou": 0.45},
    }
    (out / "ovk_classifier.json").write_text(
        json.dumps(classifier_manifest, indent=2) + "\n", encoding="utf-8"
    )
    (out / "ovk_detector.json").write_text(
        json.dumps(detector_manifest, indent=2) + "\n", encoding="utf-8"
    )


def make_samples(out: Path) -> None:
    # A scene with a blue-dominant background and a few bright shapes.
    image = Image.new("RGB", (480, 320), (18, 34, 64))
    draw = ImageDraw.Draw(image)
    for y in range(0, 320, 40):
        for x in range(0, 480, 40):
            if (x // 40 + y // 40) % 2 == 0:
                draw.rectangle((x, y, x + 39, y + 39), fill=(22, 44, 82))
    draw.rounded_rectangle((60, 90, 200, 230), radius=18, fill=(235, 70, 70))
    draw.ellipse((210, 80, 330, 200), fill=(238, 196, 60))
    draw.polygon([(360, 230), (410, 130), (460, 230)], fill=(70, 220, 140))
    draw.rectangle((0, 268, 480, 320), fill=(12, 22, 42))
    image.save(out / "sample_scene.png")

    red = Image.new("RGB", (320, 240), (210, 48, 48))
    red_draw = ImageDraw.Draw(red)
    red_draw.ellipse((80, 40, 240, 200), fill=(250, 120, 110))
    red.save(out / "sample_red.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="demo_models", help="Output directory (default: demo_models)")
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    make_classifier(out / "ovk_classifier.onnx")
    make_detector(out / "ovk_detector.onnx")
    write_manifests(out)
    make_samples(out)
    print(f"Wrote demo models and samples to {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
