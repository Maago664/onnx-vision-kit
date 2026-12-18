from __future__ import annotations

import json

import pytest

from onnx_vision_kit.errors import ManifestError
from onnx_vision_kit.manifest import InputSpec, ModelSpec, find_sidecar_manifest


def test_input_spec_validation_and_roundtrip() -> None:
    spec = InputSpec.from_dict(
        {"size": [640, 640], "resize": "letterbox", "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
    )
    assert spec.size == (640, 640)
    assert spec.resize == "letterbox"
    assert spec.to_dict()["mean"] == [0.485, 0.456, 0.406]
    with pytest.raises(ManifestError):
        InputSpec.from_dict({"size": [0, 10]})
    with pytest.raises(ManifestError):
        InputSpec.from_dict({"resise": "stretch"})
    with pytest.raises(ManifestError):
        InputSpec.from_dict({"std": [1.0, 0.0, 1.0]})
    with pytest.raises(ManifestError):
        InputSpec.from_dict({"mean": [1.0, 2.0]})


def test_model_spec_from_dict_resolves_labels_file(tmp_path) -> None:
    labels_file = tmp_path / "labels.txt"
    labels_file.write_text("cat\ndog\n\n bird \n", encoding="utf-8")
    manifest = tmp_path / "model.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": "ovk.manifest.v1",
                "name": "demo",
                "task": "detection",
                "labels_file": "labels.txt",
                "input": {"size": [320, 320], "resize": "letterbox"},
                "params": {"confidence": 0.3},
            }
        ),
        encoding="utf-8",
    )
    spec = ModelSpec.from_file(manifest)
    assert spec.labels == ["cat", "dog", "bird"]
    assert spec.labels_file is None
    assert spec.input.size == (320, 320)
    assert spec.params == {"confidence": 0.3}
    data = spec.to_dict()
    assert data["schema"] == "ovk.manifest.v1"
    assert data["labels"] == ["cat", "dog", "bird"]
    # Round-trip through JSON.
    again = ModelSpec.from_dict(json.loads(json.dumps(data)))
    assert again.labels == ["cat", "dog", "bird"]


def test_manifest_rejects_unknown_keys_and_bad_schema(tmp_path) -> None:
    with pytest.raises(ManifestError, match="Unknown key"):
        ModelSpec.from_dict({"task": "detection", "labls": []})
    with pytest.raises(ManifestError, match="schema"):
        ModelSpec.from_dict({"schema": "something-else", "task": "raw"})
    with pytest.raises(ManifestError, match="not both"):
        ModelSpec.from_dict({"labels": ["a"], "labels_file": "x.txt"})
    with pytest.raises(ManifestError, match="labels_file"):
        ModelSpec.from_dict({"labels_file": "x.txt"})
    manifest = tmp_path / "broken.json"
    manifest.write_text("{oops", encoding="utf-8")
    with pytest.raises(ManifestError, match="Invalid JSON"):
        ModelSpec.from_file(manifest)


def test_sidecar_discovery(tmp_path) -> None:
    model = tmp_path / "m.onnx"
    model.write_bytes(b"not-a-real-model")
    assert find_sidecar_manifest(model) is None

    plain = tmp_path / "m.json"
    plain.write_text(json.dumps({"unrelated": True}), encoding="utf-8")
    assert find_sidecar_manifest(model) is None
    plain.write_text(json.dumps({"task": "detection"}), encoding="utf-8")
    assert find_sidecar_manifest(model) == plain

    preferred = tmp_path / "m.ovk.json"
    preferred.write_text(json.dumps({"task": "raw"}), encoding="utf-8")
    assert find_sidecar_manifest(model) == preferred
