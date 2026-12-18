from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from helpers import channel_classifier, constant_model
from onnx_vision_kit.cli import main


def test_inspect_cli(tmp_path, capsys) -> None:
    model = channel_classifier(tmp_path / "cls.onnx")
    assert main(["inspect", str(model), "--provider", "cpu", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["auto_task"] == "classification"
    assert data["providers"] == ["CPUExecutionProvider"]
    assert data["inputs"][0]["name"] == "images"
    assert data["onnx"]["available"] is True
    assert main(["inspect", str(model), "--provider", "cpu", "--no-onnx"]) == 0
    text = capsys.readouterr().out
    assert "Auto task:  classification" in text
    assert "ONNX info" not in text


def test_run_cli_with_sidecar(tmp_path, capsys) -> None:
    model = channel_classifier(tmp_path / "demo.onnx")
    (tmp_path / "demo.json").write_text(
        json.dumps(
            {
                "task": "classification",
                "labels": ["red", "green", "blue"],
                "input": {"size": [8, 8]},
            }
        ),
        encoding="utf-8",
    )
    image = tmp_path / "red.png"
    Image.new("RGB", (32, 24), (230, 10, 10)).save(image)
    out = tmp_path / "out"
    code = main(["run", str(model), str(image), "-o", str(out), "--provider", "cpu"])
    assert code == 0
    stdout = capsys.readouterr().out
    assert "classification" in stdout
    assert (out / "red.json").is_file()
    assert (out / "red.annotated.png").is_file()
    assert (out / "run.json").is_file()
    report = json.loads((out / "red.json").read_text(encoding="utf-8"))
    assert report["adapter"] == "classification"
    assert report["result"]["predictions"][0]["label"] == "red"
    assert report["artifacts"]["json"] == "red.json"
    assert report["artifacts"]["annotated"] == "red.annotated.png"
    summary = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert summary["schema"] == "ovk.run.v1"
    assert summary["results"][0]["ok"] is True
    assert summary["errors"] == []


def test_run_cli_json_and_overrides(tmp_path, capsys) -> None:
    model = channel_classifier(tmp_path / "cls.onnx")
    image = tmp_path / "blue.png"
    Image.new("RGB", (16, 16), (5, 5, 240)).save(image)
    out = tmp_path / "out"
    code = main(
        [
            "run",
            str(model),
            str(image),
            "-o",
            str(out),
            "--no-sidecar",
            "--task",
            "classification",
            "--param",
            "top_k=1",
            "--json",
            "--provider",
            "cpu",
        ]
    )
    assert code == 0
    reports = json.loads(capsys.readouterr().out)
    assert isinstance(reports, list) and len(reports) == 1
    assert reports[0]["adapter"] == "classification"
    assert len(reports[0]["result"]["predictions"]) == 1
    assert reports[0]["result"]["predictions"][0]["class_id"] == 2
    assert (out / "run.json").is_file()


def test_run_cli_result_kind_and_arrays(tmp_path, capsys) -> None:
    import numpy as np

    anchors = np.zeros((1, 6, 3), dtype=np.float32)
    anchors[0, :, 0] = [16, 16, 8, 8, 0.9, 0.05]
    anchors[0, :, 2] = [24, 24, 4, 4, 0.1, 0.6]
    model = constant_model(tmp_path / "det.onnx", [1, 3, 32, 32], {"output0": anchors})
    manifest = tmp_path / "det.json"
    manifest.write_text(
        json.dumps(
            {
                "task": "detection",
                "labels": ["box", "thing"],
                "input": {"size": [32, 32], "resize": "stretch"},
                "params": {"format": "yolov8"},
            }
        ),
        encoding="utf-8",
    )
    image = tmp_path / "img.png"
    Image.new("RGB", (32, 32), (40, 40, 40)).save(image)
    out = tmp_path / "out"
    code = main(
        ["run", str(model), str(image), "-o", str(out), "--manifest", str(manifest), "--provider", "cpu"]
    )
    assert code == 0
    text = capsys.readouterr().out
    assert "2 detection(s)" in text
    report = json.loads((out / "img.json").read_text(encoding="utf-8"))
    assert report["result"]["count"] == 2


def test_adapters_manifest_and_errors(tmp_path, capsys) -> None:
    assert main(["adapters", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    names = [item["name"] for item in data["adapters"]]
    assert {"classification", "detection", "depth", "segmentation", "raw"} <= set(names)
    assert "available_providers" in data

    assert main(["manifest", "detection"]) == 0
    template = json.loads(capsys.readouterr().out)
    assert template["task"] == "detection"
    assert template["input"]["resize"] == "letterbox"
    assert template["params"]["confidence"] == 0.25

    target = tmp_path / "m.json"
    assert main(["manifest", "classification", "-o", str(target), "--name", "demo"]) == 0
    written = json.loads(target.read_text(encoding="utf-8"))
    assert written["name"] == "demo" and written["task"] == "classification"

    code = main(["inspect", str(tmp_path / "missing.onnx")])
    assert code == 2
    assert "error:" in capsys.readouterr().err

    model = channel_classifier(tmp_path / "cls.onnx")
    image = tmp_path / "red.png"
    Image.new("RGB", (16, 16), (240, 0, 0)).save(image)
    code = main(["run", str(model), str(image), "--task", "does-not-exist", "--provider", "cpu"])
    assert code == 2
    assert "Unknown adapter" in capsys.readouterr().err


def test_run_cli_continues_after_bad_image(tmp_path, capsys) -> None:
    model = channel_classifier(tmp_path / "cls.onnx")
    bad = tmp_path / "bad.png"
    bad.write_text("not an image", encoding="utf-8")
    good = tmp_path / "good.png"
    Image.new("RGB", (16, 16), (240, 0, 0)).save(good)
    out = tmp_path / "out"
    code = main(
        ["run", str(model), str(bad), str(good), "-o", str(out), "--task", "classification", "--provider", "cpu"]
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "error:" in captured.err and "good.png" in captured.out
    summary = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert len(summary["errors"]) == 1
    assert len(summary["results"]) == 2
    # Multiple inputs are prefixed with an index so stems cannot collide.
    assert not list(out.glob("01_bad*"))
    assert any(out.rglob("02_good.json"))
