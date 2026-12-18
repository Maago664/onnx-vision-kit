from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from helpers import prepared_stub
from onnx_vision_kit.adapters.classification import ClassificationAdapter
from onnx_vision_kit.adapters.depth import DepthAdapter
from onnx_vision_kit.adapters.detection import DetectionAdapter, nms
from onnx_vision_kit.adapters.raw import RawAdapter
from onnx_vision_kit.adapters.segmentation import SegmentationAdapter
from onnx_vision_kit.errors import AdapterError
from onnx_vision_kit.manifest import ModelSpec


def fake_model(name: str = "model.onnx"):
    return SimpleNamespace(path=Path(name), inputs=[], outputs=[])


def test_classification_softmax_and_topk() -> None:
    adapter = ClassificationAdapter(
        ModelSpec.from_dict({"task": "classification", "labels": ["cat", "dog", "bird"], "params": {"top_k": 2}})
    )
    result, arrays = adapter.postprocess(
        {"output": np.array([[0.1, 2.0, 0.5]], dtype=np.float32)},
        prepared_stub(),
        fake_model(),
    )
    assert arrays == {}
    assert result.classes_total == 3
    assert result.activation == "softmax"
    assert [item.label for item in result.predictions] == ["dog", "bird"]
    assert sum(item.score for item in result.predictions) <= 1.0
    assert result.to_dict()["predictions"][0]["class_id"] == 1


def test_classification_auto_probabilities_and_threshold() -> None:
    adapter = ClassificationAdapter(
        ModelSpec.from_dict(
            {
                "task": "classification",
                "params": {"activation": "auto", "top_k": 3, "threshold": 0.2},
            }
        )
    )
    result, _ = adapter.postprocess(
        {"logits": np.array([0.6, 0.3, 0.1], dtype=np.float32)},
        prepared_stub(),
        fake_model(),
    )
    assert result.activation == "none"
    assert [item.label for item in result.predictions] == ["0", "1"]
    assert result.predictions[0].score == pytest.approx(0.6)
    # label count mismatch must be reported clearly
    bad = ClassificationAdapter(ModelSpec.from_dict({"task": "classification", "labels": ["a", "b"]}))
    with pytest.raises(AdapterError, match="labels"):
        bad.postprocess({"x": np.array([1.0, 2.0, 3.0])}, prepared_stub(), fake_model())


def test_classification_sigmoid_and_empty_threshold() -> None:
    adapter = ClassificationAdapter(
        ModelSpec.from_dict({"task": "classification", "params": {"activation": "sigmoid", "threshold": 0.4}})
    )
    result, _ = adapter.postprocess({"x": np.array([[0.0, -2.0]])}, prepared_stub(), fake_model())
    assert result.activation == "sigmoid"
    assert [item.class_id for item in result.predictions] == [0]
    assert result.predictions[0].score == pytest.approx(0.5)


def detection_adapter(labels=("box", "thing"), **params):
    manifest = {"task": "detection", "labels": list(labels), "params": params}
    return DetectionAdapter(ModelSpec.from_dict(manifest))


def test_detection_yolov8_and_nms_and_mapping() -> None:
    # shape (1, 4+2, N=3): rows are anchors for a channels-first output
    arr = np.zeros((1, 6, 3), dtype=np.float32)
    arr[0, :, 0] = [320, 280, 100, 100, 0.9, 0.05]
    arr[0, :, 1] = [320, 280, 100, 100, 0.8, 0.10]
    arr[0, :, 2] = [400, 320, 20, 20, 0.10, 0.60]
    prepared = prepared_stub(
        input_size=(640, 640), original_size=(640, 480), resize="letterbox", pad_top=80, scale_x=1.0, scale_y=1.0
    )
    adapter = detection_adapter(format="auto", confidence=0.25, iou=0.45)
    result, arrays = adapter.postprocess(
        {"output0": arr}, prepared, fake_model()
    )
    assert arrays == {}
    # duplicate anchor suppressed, class-1 box survives, sorted by score
    assert [(d.label, round(d.score, 2)) for d in result.detections] == [
        ("box", 0.9),
        ("thing", 0.6),
    ]
    first = result.detections[0]
    assert first.box == pytest.approx((270, 150, 370, 250))


def test_detection_yolov5_objectness() -> None:
    arr = np.array(
        [
            [[16, 16, 8, 8, 0.9, 0.8, 0.1], [8, 8, 4, 4, 0.5, 0.1, 0.7]],
        ],
        dtype=np.float32,
    )
    prepared = prepared_stub(input_size=(32, 32), original_size=(32, 32))
    adapter = detection_adapter(format="auto", confidence=0.1, iou=0.45)
    result, _ = adapter.postprocess({"output0": arr}, prepared, fake_model())
    scores = {d.label: round(d.score, 3) for d in result.detections}
    assert scores["box"] == pytest.approx(0.72)
    assert scores["thing"] == pytest.approx(0.35)


def test_detection_end2end_normalized_boxes() -> None:
    arr = np.array(
        [[[0.25, 0.25, 0.75, 0.75, 0.9, 1], [0.1, 0.1, 0.2, 0.2, 0.2, 0]]],
        dtype=np.float32,
    )
    prepared = prepared_stub(input_size=(100, 50), original_size=(100, 50))
    adapter = detection_adapter(format="end2end", confidence=0.25, iou=0.45)
    result, _ = adapter.postprocess({"output0": arr}, prepared, fake_model())
    assert len(result.detections) == 1
    detection = result.detections[0]
    assert detection.label == "thing"
    # normalized -> pixels in model frame, then letterbox/stretch scale 1
    assert detection.box == pytest.approx((25, 12.5, 75, 37.5))


def test_detection_shapes_errors_and_nms_helpers() -> None:
    with pytest.raises(AdapterError, match="confidence"):
        detection_adapter(confidence=2.0).postprocess(
            {"x": np.zeros((1, 6, 1), dtype=np.float32)}, prepared_stub(), fake_model()
        )
    with pytest.raises(AdapterError, match="does not match"):
        detection_adapter(labels=("a", "b"), format="yolov8").postprocess(
            {"x": np.zeros((1, 99, 5), dtype=np.float32)}, prepared_stub(), fake_model()
        )
    with pytest.raises(AdapterError, match="class id"):
        arr = np.array([[[10, 10, 20, 20, 0.9, 5]]], dtype=np.float32)
        detection_adapter(labels=("a", "b"), format="end2end").postprocess(
            {"x": arr}, prepared_stub(input_size=(32, 32)), fake_model()
        )
    boxes = np.array([[0, 0, 10, 10], [0, 0, 9, 9], [20, 20, 30, 30]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    classes = np.array([0, 0, 1], dtype=np.int64)
    assert nms(boxes, scores, classes, 0.5) == [0, 2]
    assert nms(boxes, scores, classes, 0.5, agnostic=True) == [0, 2]


def test_depth_normalize_and_constant_map() -> None:
    adapter = DepthAdapter(ModelSpec.from_dict({"task": "depth", "params": {"normalize": "minmax"}}))
    arr = np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)
    result, arrays = adapter.postprocess({"depth": arr}, prepared_stub(), fake_model())
    assert result.minimum == 0.0
    assert result.maximum == 15.0
    assert result.mean == pytest.approx(7.5)
    assert arrays["depth"].shape == (4, 4)
    assert arrays["depth"].min() == 0.0 and arrays["depth"].max() == 1.0
    constant, arrays2 = adapter.postprocess(
        {"depth": np.ones((1, 4, 4), dtype=np.float32)}, prepared_stub(), fake_model()
    )
    assert constant.minimum == 1.0 and constant.maximum == 1.0
    assert np.all(arrays2["depth"] == 0.0)
    with pytest.raises(AdapterError, match="single-channel"):
        adapter.postprocess({"depth": np.zeros((1, 2, 4, 4))}, prepared_stub(), fake_model())


def test_segmentation_multiclass_and_binary() -> None:
    logits = np.zeros((1, 3, 2, 2), dtype=np.float32)
    logits[0, 1, :, 0] = 5.0  # left column -> class 1
    logits[0, 2, :, 1] = 5.0  # right column -> class 2
    adapter = SegmentationAdapter(
        ModelSpec.from_dict({"task": "segmentation", "labels": ["bg", "cat", "dog"]})
    )
    result, arrays = adapter.postprocess({"out": logits}, prepared_stub(), fake_model())
    assert result.mode == "multiclass"
    assert arrays["class_map"].shape == (2, 2)
    assert [c.label for c in result.classes] == ["cat", "dog"]
    assert result.classes[0].area_fraction == 0.5
    binary = SegmentationAdapter(
        ModelSpec.from_dict(
            {"task": "segmentation", "params": {"mode": "binary", "threshold": 0.5, "activation": "none"}}
        )
    )
    bresult, barrays = binary.postprocess(
        {"out": np.array([[0.1, 0.9], [0.8, 0.2]], dtype=np.float32)}, prepared_stub(), fake_model()
    )
    assert bresult.mode == "binary"
    assert barrays["class_map"].tolist() == [[0, 1], [1, 0]]
    assert {item.label for item in bresult.classes} == {"background", "foreground"}
    assert all(item.area_fraction == 0.5 for item in bresult.classes)
    with pytest.raises(AdapterError, match="labels"):
        SegmentationAdapter(
            ModelSpec.from_dict({"task": "segmentation", "labels": ["a", "b"]})
        ).postprocess({"out": logits}, prepared_stub(), fake_model())


def test_raw_adapter_summaries() -> None:
    adapter = RawAdapter(ModelSpec.from_dict({"task": "raw"}))
    result, arrays = adapter.postprocess(
        {
            "a": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            "b": np.array([True, False]),
        },
        prepared_stub(),
        fake_model(),
    )
    assert set(arrays) == {"a", "b"}
    assert result.outputs[0].shape == [2, 2]
    assert result.outputs[0].mean == pytest.approx(2.5)
    assert result.outputs[1].minimum is None
    assert result.to_dict()["outputs"][0]["name"] == "a"
