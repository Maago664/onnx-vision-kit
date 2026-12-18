from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from helpers import channel_classifier, constant_model, scaled_classifier, solid_image
from onnx_vision_kit import Adapter, VisionPipeline, inspect_model, register_adapter, run_image
from onnx_vision_kit.adapters.classification import ClassificationAdapter
from onnx_vision_kit.adapters.heuristics import guess_task
from onnx_vision_kit.errors import ManifestError
from onnx_vision_kit.manifest import ModelSpec
from onnx_vision_kit.preprocessing import prepare_input
from onnx_vision_kit.session import TensorInfo

CPU = ["CPUExecutionProvider"]


def test_classifier_end_to_end(tmp_path) -> None:
    model = channel_classifier(tmp_path / "cls.onnx")
    spec = ModelSpec.from_dict(
        {
            "task": "classification",
            "labels": ["red", "green", "blue"],
            "input": {"size": [8, 8], "resize": "stretch"},
        }
    )
    pipeline = VisionPipeline.from_model(model, spec=spec, providers=CPU)
    assert pipeline.adapter_name == "classification"
    image = solid_image((240, 20, 20), (32, 24))
    result = pipeline.run(image)
    assert result.adapter == "classification"
    data = result.to_dict()
    assert data["schema"] == "ovk.result.v1"
    assert data["result"]["predictions"][0]["label"] == "red"
    assert data["result"]["predictions"][0]["score"] > 0.8
    assert result.annotated is not None and result.annotated.size == (32, 24)
    assert data["timings_ms"]["total"] >= 0
    assert data["preprocessing"]["input_size"] == [8, 8]
    assert data["model"]["name"] == "cls"
    assert result.artifacts == {}


def test_auto_task_without_manifest(tmp_path) -> None:
    model = channel_classifier(tmp_path / "cls.onnx")
    pipeline = VisionPipeline.from_model(model, providers=CPU, auto_sidecar=False)
    assert pipeline.adapter_name == "classification"
    result = pipeline.run(solid_image((10, 220, 10)), render=False)
    assert result.annotated is None
    assert result.result.predictions[0].label == "1"


def test_sidecar_manifest_and_inspect(tmp_path) -> None:
    model = channel_classifier(tmp_path / "cls.onnx")
    manifest = {
        "task": "classification",
        "labels": ["red", "green", "blue"],
        "input": {"size": [8, 8]},
        "params": {"top_k": 2},
    }
    (tmp_path / "cls.json").write_text(json.dumps(manifest), encoding="utf-8")
    pipeline = VisionPipeline.from_model(model, providers=CPU)
    assert pipeline.spec.task == "classification"
    assert pipeline.spec.labels == ["red", "green", "blue"]
    assert pipeline.manifest_path is not None and pipeline.manifest_path.name == "cls.json"
    info = pipeline.inspect()
    assert info["adapter"] == "classification"
    assert info["task_source"] == "manifest"
    assert info["inputs"][0]["shape"] == [1, 3, 8, 8]
    assert info["spec"]["params"] == {"top_k": 2}
    assert info["manifest_path"].endswith("cls.json")
    result = pipeline.run(solid_image((20, 20, 220)), render=False)
    assert result.result.predictions[0].label == "blue"
    assert len(result.result.predictions) == 2


def test_with_overrides_shares_model(tmp_path) -> None:
    model = channel_classifier(tmp_path / "cls.onnx")
    spec = ModelSpec.from_dict(
        {
            "task": "classification",
            "labels": ["red", "green", "blue"],
            "input": {"size": [8, 8]},
        }
    )
    base = VisionPipeline.from_model(model, spec=spec, providers=CPU)
    limited = base.with_overrides(params={"top_k": 1})
    assert limited.model is base.model
    result = limited.run(solid_image((220, 10, 10)), render=False)
    assert len(result.result.predictions) == 1
    raw = base.with_overrides(task="raw")
    raw_result = raw.run(solid_image((220, 10, 10)), render=False)
    assert raw_result.adapter == "raw"
    assert set(raw_result.arrays) == {"logits"}
    assert base.adapter_name == "classification"
    assert base.with_overrides() is base


def test_detection_pipeline_and_render(tmp_path) -> None:
    anchors = np.zeros((1, 6, 3), dtype=np.float32)
    anchors[0, :, 0] = [16, 16, 8, 8, 0.9, 0.05]
    anchors[0, :, 1] = [16, 16, 8, 8, 0.8, 0.10]
    anchors[0, :, 2] = [24, 24, 4, 4, 0.10, 0.6]
    model = constant_model(tmp_path / "det.onnx", [1, 3, 32, 32], {"output0": anchors})
    spec = ModelSpec.from_dict(
        {
            "task": "detection",
            "labels": ["box", "thing"],
            "input": {"size": [32, 32], "resize": "stretch"},
            "params": {"format": "yolov8"},
        }
    )
    pipeline = VisionPipeline.from_model(model, spec=spec, providers=CPU)
    result = pipeline.run(Image.new("RGB", (48, 32), (20, 40, 60)))
    assert result.adapter == "detection"
    assert [d.label for d in result.result.detections] == ["box", "thing"]
    assert result.result.detections[0].box == pytest.approx((18, 12, 30, 20))
    assert result.annotated is not None and result.annotated.size == (48, 32)
    assert result.to_dict()["result"]["count"] == 2


def test_depth_pipeline(tmp_path) -> None:
    depth = np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)
    model = constant_model(tmp_path / "dep.onnx", [1, 3, 16, 16], {"depth": depth})
    pipeline = VisionPipeline.from_model(
        model,
        spec=ModelSpec.from_dict(
            {"task": "depth", "input": {"size": [16, 16]}, "params": {"colormap": "magma"}}
        ),
        providers=CPU,
    )
    result = pipeline.run(Image.new("RGB", (32, 24), (30, 30, 30)))
    assert result.adapter == "depth"
    assert result.arrays["depth"].shape == (4, 4)
    assert result.result.maximum == 15.0
    assert result.annotated is not None
    assert result.annotated.width == 32 * 2 + 2
    assert result.annotated.height == 24 + 26
    assert result.result.colormap == "magma"


def test_segmentation_pipeline(tmp_path) -> None:
    logits = np.zeros((1, 3, 4, 4), dtype=np.float32)
    logits[0, 1, :, :2] = 4.0
    logits[0, 2, :, 2:] = 4.0
    model = constant_model(tmp_path / "seg.onnx", [1, 3, 16, 16], {"out": logits})
    pipeline = VisionPipeline.from_model(
        model,
        spec=ModelSpec.from_dict(
            {
                "task": "segmentation",
                "labels": ["bg", "cat", "dog"],
                "input": {"size": [16, 16]},
                "params": {"output_layout": "chw"},
            }
        ),
        providers=CPU,
    )
    result = pipeline.run(Image.new("RGB", (32, 24), (30, 30, 30)))
    assert result.adapter == "segmentation"
    assert result.result.mode == "multiclass"
    assert {item.label for item in result.result.classes} == {"cat", "dog"}
    assert result.arrays["class_map"].shape == (4, 4)
    assert result.annotated is not None and result.annotated.size == (32, 24)


def test_raw_pipeline(tmp_path) -> None:
    model = constant_model(
        tmp_path / "raw.onnx",
        [1, 3, 16, 16],
        {
            "a": np.array([[[1.0, 2.0]]], dtype=np.float32),
            "b": np.array([[1, 2], [3, 4]], dtype=np.int64),
        },
    )
    pipeline = VisionPipeline.from_model(
        model,
        spec=ModelSpec.from_dict({"task": "raw", "input": {"size": [16, 16]}}),
        providers=CPU,
    )
    result = pipeline.run(Image.new("RGB", (16, 16)), render=True)
    assert result.adapter == "raw"
    assert set(result.arrays) == {"a", "b"}
    assert result.result.outputs[1].shape == [2, 2]
    assert result.annotated is not None and result.annotated.size == (16, 16)


def test_inspect_model_and_run_image(tmp_path) -> None:
    model = channel_classifier(tmp_path / "cls.onnx")
    info = inspect_model(model, providers=CPU)
    assert info["auto_task"] == "classification"
    assert info["inputs"][0]["name"] == "images"
    assert info["onnx"]["available"] is True
    short = inspect_model(model, providers=CPU, include_onnx=False)
    assert "onnx" not in short
    result = run_image(
        model,
        solid_image((10, 10, 230)),
        task="classification",
        spec=None,
        providers=CPU,
        auto_sidecar=False,
    )
    assert result.adapter == "classification"
    assert result.result.predictions[0].class_id == 2


def test_guess_task_heuristics() -> None:
    base = dict(metadata={}, inputs=[], outputs=[TensorInfo("out", (1, 84, 8400), "tensor(float)")])
    model = SimpleNamespace(path=Path("yolov8n.onnx"), **base)
    assert guess_task(model) == "detection"
    model.outputs = [TensorInfo("out", (1, 1000), "tensor(float)")]
    assert guess_task(model) == "classification"
    model.outputs = [TensorInfo("out", (1, 518, 518), "tensor(float)")]
    assert guess_task(model) == "depth"
    model.outputs = [TensorInfo("out", (1, 21, 224, 224), "tensor(float)")]
    assert guess_task(model) == "segmentation"
    model.outputs = [TensorInfo("out", (1, 1, 224, 224), "tensor(float)")]
    assert guess_task(model) == "depth"
    model.outputs = [TensorInfo("out", (1, 2, 3, 4, 5), "tensor(float)")]
    assert guess_task(model) == "raw"
    model.metadata = {"ovk.task": "classification"}
    model.outputs = [TensorInfo("out", (1, 84, 8400), "tensor(float)")]
    assert guess_task(model) == "classification"
    explicit = ModelSpec.from_dict({"task": "raw"})
    assert guess_task(model, explicit) == "raw"


def test_manifest_size_mismatch_errors(tmp_path) -> None:
    model = channel_classifier(tmp_path / "cls.onnx")
    pipeline = VisionPipeline.from_model(model, providers=CPU, auto_sidecar=False)
    bad = pipeline.with_overrides(task="classification")
    bad.spec.input.size = (16, 16)
    with pytest.raises(ManifestError, match="does not match"):
        bad.run(solid_image((255, 0, 0)), render=False)


@register_adapter("unit-scaled-classification", replace=True)
class ScaledClassificationAdapter(ClassificationAdapter):
    """Custom adapter demonstrating auxiliary model feeds."""

    renderer = "classification"

    def preprocess(self, image, model):
        prepared = prepare_input(
            image,
            model,
            self.spec,
            default_resize=self.default_resize,
            allow_extra_inputs=True,
        )
        prepared.extra_feeds["scale"] = np.array([[2.0]], dtype=np.float32)
        return prepared


def test_multi_input_adapter_with_extra_feeds(tmp_path) -> None:
    model = scaled_classifier(tmp_path / "scaled.onnx")
    spec = ModelSpec.from_dict(
        {
            "task": "unit-scaled-classification",
            "labels": ["red", "green", "blue"],
            "input": {"size": [8, 8], "name": "images"},
        }
    )
    pipeline = VisionPipeline.from_model(
        model, spec=spec, providers=CPU, auto_sidecar=False
    )
    result = pipeline.run(Image.new("RGB", (8, 8), (128, 0, 0)), render=False)
    assert result.result.predictions[0].label == "red"
    assert result.result.predictions[0].score > 0.9
