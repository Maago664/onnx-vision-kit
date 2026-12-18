from __future__ import annotations

import base64
import json
import threading
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest
from PIL import Image

from helpers import channel_classifier
from onnx_vision_kit.ui.server import create_server


@pytest.fixture()
def ui(tmp_path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model = channel_classifier(models_dir / "cls.onnx")
    (models_dir / "cls.json").write_text(
        json.dumps(
            {
                "task": "classification",
                "labels": ["red", "green", "blue"],
                "input": {"size": [8, 8]},
                "params": {"top_k": 3},
            }
        ),
        encoding="utf-8",
    )
    image = tmp_path / "red.png"
    Image.new("RGB", (24, 16), (230, 5, 5)).save(image)
    server = create_server(models_dir, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield SimpleNamespace(base=base, models_dir=models_dir, model=model, image=image, server=server)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request_json(url: str, payload: dict | None = None):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers)
    try:
        with _opener.open(request, timeout=30) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


def request_raw(url: str):
    request = urllib.request.Request(url)
    try:
        with _opener.open(request, timeout=30) as response:
            return response.status, response.headers.get("Content-Type", ""), response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers.get("Content-Type", ""), error.read()


def data_url(path) -> str:
    raw = path.read_bytes()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def test_static_pages(ui) -> None:
    status, content_type, body = request_raw(ui.base + "/")
    assert status == 200 and "text/html" in content_type
    assert b"ONNX Vision Kit" in body
    status, content_type, body = request_raw(ui.base + "/static/app.js")
    assert status == 200 and "javascript" in content_type
    assert b"/api/run" in body
    status, content_type, body = request_raw(ui.base + "/static/styles.css")
    assert status == 200 and "text/css" in content_type
    status, _, body = request_raw(ui.base + "/static/%2e%2e%2fserver.py")
    assert status == 404
    assert b"Not found" in body
    status, _, _ = request_raw(ui.base + "/unknown")
    assert status == 404


def test_state_and_models(ui) -> None:
    status, payload = request_json(ui.base + "/api/state")
    assert status == 200 and payload["ok"] is True
    assert payload["name"] == "ONNX Vision Kit"
    assert any(item["name"] == "classification" for item in payload["adapters"])
    assert payload["models"][0]["name"] == "cls.onnx"
    assert payload["models"][0]["manifest"] == "cls.json"
    assert isinstance(payload["providers"], list)
    status, payload = request_json(ui.base + "/api/models")
    assert status == 200 and payload["models"][0]["name"] == "cls.onnx"


def test_inspect_and_run(ui) -> None:
    status, payload = request_json(ui.base + "/api/inspect", {"model": "cls.onnx"})
    assert status == 200 and payload["ok"] is True
    assert payload["model"]["adapter"] == "classification"
    assert payload["model"]["sidecar_manifest"] == "cls.json"
    assert payload["model"]["inputs"][0]["shape"] == [1, 3, 8, 8]

    status, run = request_json(
        ui.base + "/api/run",
        {
            "model": "cls.onnx",
            "image": data_url(ui.image),
            "task": "auto",
            "params": {"top_k": 2},
        },
    )
    assert status == 200 and run["ok"] is True
    assert run["adapter"] == "classification"
    assert run["annotated_image"].startswith("data:image/png;base64,")
    report = run["report"]
    assert report["result"]["predictions"][0]["label"] == "red"
    assert len(report["result"]["predictions"]) == 2
    assert run["array_names"] == []
    assert report["preprocessing"]["input_size"] == [8, 8]


def test_manifest_override_in_ui(ui) -> None:
    status, run = request_json(
        ui.base + "/api/run",
        {
            "model": "cls.onnx",
            "image": data_url(ui.image),
            "task": "auto",
            "params": {},
            "manifest": {
                "task": "classification",
                "labels": ["r", "g", "b"],
                "input": {"size": [8, 8]},
            },
        },
    )
    assert status == 200 and run["ok"] is True
    assert run["report"]["result"]["predictions"][0]["label"] == "r"
    status, payload = request_json(
        ui.base + "/api/run",
        {
            "model": "cls.onnx",
            "image": data_url(ui.image),
            "task": "auto",
            "params": {},
            "manifest": {"task": "classification", "labels_file": "labels.txt"},
        },
    )
    assert status == 400 and payload["ok"] is False
    assert "labels_file" in payload["error"]


def test_ui_rejects_traversal_and_bad_input(ui) -> None:
    status, payload = request_json(ui.base + "/api/inspect", {"model": "../outside.onnx"})
    assert status == 400 and "inside" in payload["error"]
    status, payload = request_json(ui.base + "/api/inspect", {"model": "cls.json"})
    assert status == 400
    status, payload = request_json(ui.base + "/api/run", {"model": "cls.onnx", "image": "data:image/png;base64,AAAA"})
    assert status == 400 and payload["ok"] is False
    status, payload = request_json(ui.base + "/api/run", {"model": "cls.onnx", "image": data_url(ui.image), "params": []})
    assert status == 400
    status, payload = request_json(ui.base + "/api/nope", {})
    assert status == 404
