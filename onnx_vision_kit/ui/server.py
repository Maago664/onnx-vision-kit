"""Tiny stdlib-only HTTP server for the reference web UI."""

from __future__ import annotations

import base64
import binascii
import io
import json
import logging
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from PIL import Image, UnidentifiedImageError

from .._version import __version__
from ..errors import InputError, ManifestError, OVKError
from ..imaging import image_to_data_url, load_image
from ..manifest import ModelSpec, find_sidecar_manifest
from ..pipeline import VisionPipeline
from ..registry import adapters, discover_plugins, ensure_builtins, renderers
from ..session import available_providers

log = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).with_name("static")
_MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".json": "application/json; charset=utf-8",
}
_MAX_BODY_BYTES = 40 * 1024 * 1024
_MAX_IMAGE_BYTES = 24 * 1024 * 1024


def _adapter_list() -> list[dict[str, Any]]:
    items = []
    for name, cls in adapters.items():
        doc = (cls.__doc__ or "").strip()
        items.append(
            {
                "name": name,
                "renderer": getattr(cls, "renderer", None),
                "default_resize": getattr(cls, "default_resize", None),
                "default_params": dict(getattr(cls, "default_params", {}) or {}),
                "description": doc.splitlines()[0] if doc else "",
            }
        )
    return items


class ModelStore:
    """Restricts web access to models inside one directory and caches sessions."""

    def __init__(self, models_dir: str | Path) -> None:
        self.root = Path(models_dir).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._cache: dict[tuple[Any, ...], VisionPipeline] = {}
        self._lock = threading.Lock()

    def list_models(self) -> list[dict[str, Any]]:
        models = []
        for path in sorted(self.root.rglob("*.onnx")):
            if not path.is_file():
                continue
            sidecar = find_sidecar_manifest(path)
            models.append(
                {
                    "name": path.relative_to(self.root).as_posix(),
                    "size_bytes": path.stat().st_size,
                    "manifest": sidecar.name if sidecar is not None else None,
                }
            )
        return models

    def resolve(self, name: str) -> Path:
        if not isinstance(name, str) or not name.strip():
            raise InputError("A model file name is required.")
        candidate = (self.root / name).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise InputError("Model path must stay inside the configured models directory.") from exc
        if candidate.suffix.lower() != ".onnx":
            raise InputError("Only .onnx model files can be loaded from the web UI.")
        if not candidate.is_file():
            raise InputError(f"Model not found: {name}")
        return candidate

    def base_pipeline(self, name: str) -> VisionPipeline:
        path = self.resolve(name)
        stat = path.stat()
        sidecar = find_sidecar_manifest(path)
        sidecar_key = (
            str(sidecar.resolve()),
            sidecar.stat().st_mtime_ns,
            sidecar.stat().st_size,
        ) if sidecar is not None else None
        key = (str(path), stat.st_mtime_ns, stat.st_size, sidecar_key)
        with self._lock:
            pipeline = self._cache.get(key)
            if pipeline is None:
                pipeline = VisionPipeline.from_model(path, providers=None, auto_sidecar=True)
                self._cache[key] = pipeline
            return pipeline

    def pipeline_for(
        self,
        name: str,
        *,
        task: str | None = None,
        params: dict[str, Any] | None = None,
        manifest: Any = None,
    ) -> VisionPipeline:
        if manifest is not None and manifest != {} and manifest != "":
            if isinstance(manifest, str):
                try:
                    manifest = json.loads(manifest)
                except json.JSONDecodeError as exc:
                    raise ManifestError(
                        f"Manifest override is not valid JSON: {exc.msg} (line {exc.lineno})"
                    ) from exc
            if not isinstance(manifest, dict):
                raise ManifestError("Manifest override must be a JSON object.")
            if manifest.get("labels_file"):
                raise ManifestError("labels_file is not allowed in the web UI; inline 'labels' instead.")
            if manifest.get("plugins"):
                raise ManifestError(
                    "Plugin modules are not loaded from web requests. Install plugins as entry points first."
                )
            spec = ModelSpec.from_dict(manifest, resolve_labels=False)
            if spec.labels_file:
                raise ManifestError("labels_file is not allowed in the web UI; inline 'labels' instead.")
            pipeline = VisionPipeline.from_model(
                self.resolve(name),
                spec=spec,
                auto_sidecar=False,
            )
        else:
            pipeline = self.base_pipeline(name)
        override_task = task.strip() if isinstance(task, str) else None
        if override_task in ("", "auto"):
            override_task = None
        if params is not None and not isinstance(params, dict):
            raise InputError("params must be a JSON object.")
        if override_task is not None or params:
            pipeline = pipeline.with_overrides(task=override_task, params=params or {})
        return pipeline


def _decode_image(data_url: Any) -> Image.Image:
    if not isinstance(data_url, str) or not data_url.strip():
        raise InputError("An image is required.")
    encoded = data_url.strip()
    if encoded.startswith("data:"):
        if "," not in encoded:
            raise InputError("Malformed data URL.")
        encoded = encoded.split(",", 1)[1]
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InputError("Image is not valid base64 data.") from exc
    if len(raw) > _MAX_IMAGE_BYTES:
        raise InputError(f"Image is too large (max {_MAX_IMAGE_BYTES // (1024 * 1024)} MB).")
    try:
        with Image.open(io.BytesIO(raw)) as handle:
            handle.load()
            image = handle.copy()
    except (UnidentifiedImageError, OSError) as exc:
        raise InputError(f"Cannot decode the uploaded image: {exc}") from exc
    return load_image(image)


class _UIHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], store: ModelStore) -> None:
        super().__init__(address, _Handler)
        self.store = store


class _Handler(BaseHTTPRequestHandler):
    server_version = f"OVK/{__version__}"
    server: _UIHTTPServer

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        log.debug("%s - %s", self.address_string(), fmt % args)

    def _send_bytes(self, status: int, payload: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json(status, {"ok": False, "error": message})

    def _read_json(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise InputError("Invalid Content-Length header.") from exc
        if length < 0 or length > _MAX_BODY_BYTES:
            raise InputError("Request body is too large.")
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise InputError("Request body must be valid JSON.") from exc
        if not isinstance(data, dict):
            raise InputError("Request body must be a JSON object.")
        return data

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        try:
            if path in ("/", "/index.html"):
                self._serve_static("index.html")
                return
            if path.startswith("/static/"):
                self._serve_static(path[len("/static/"):])
                return
            if path == "/favicon.ico":
                self._serve_static("favicon.svg")
                return
            if path == "/api/state":
                store = self.server.store
                state = {
                    "ok": True,
                    "name": "ONNX Vision Kit",
                    "version": __version__,
                    "adapters": _adapter_list(),
                    "renderers": renderers.names(),
                    "providers": available_providers(),
                    "models": store.list_models(),
                    "models_dir": str(store.root),
                }
                self._send_json(HTTPStatus.OK, state)
                return
            if path == "/api/models":
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True, "models": self.server.store.list_models(), "models_dir": str(self.server.store.root)},
                )
                return
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Not found: {path}")
        except OVKError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:  # noqa: BLE001
            log.exception("GET %s failed", path)
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"Internal error: {exc}")

    def _serve_static(self, name: str) -> None:
        if not name or "/" in name or "\\" in name or name.startswith("."):
            self._send_error_json(HTTPStatus.NOT_FOUND, "Not found.")
            return
        candidate = (_STATIC_DIR / name).resolve()
        try:
            candidate.relative_to(_STATIC_DIR.resolve())
        except ValueError:
            self._send_error_json(HTTPStatus.NOT_FOUND, "Not found.")
            return
        if not candidate.is_file():
            self._send_error_json(HTTPStatus.NOT_FOUND, "Not found.")
            return
        content_type = _MIME_TYPES.get(candidate.suffix.lower(), "application/octet-stream")
        self._send_bytes(HTTPStatus.OK, candidate.read_bytes(), content_type)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path not in ("/api/inspect", "/api/run"):
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Not found: {path}")
            return
        try:
            body = self._read_json()
            if path == "/api/inspect":
                self._handle_inspect(body)
            else:
                self._handle_run(body)
        except OVKError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:  # noqa: BLE001
            log.exception("POST %s failed", path)
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"Internal error: {exc}")

    def _handle_inspect(self, body: dict[str, Any]) -> None:
        model_name = body.get("model")
        pipeline = self.server.store.base_pipeline(model_name)
        data = pipeline.inspect()
        sidecar = find_sidecar_manifest(pipeline.model.path)
        data["sidecar_manifest"] = sidecar.name if sidecar is not None else None
        self._send_json(HTTPStatus.OK, {"ok": True, "model": data})

    def _handle_run(self, body: dict[str, Any]) -> None:
        model_name = body.get("model")
        image = _decode_image(body.get("image"))
        task = body.get("task")
        params = body.get("params")
        manifest = body.get("manifest")
        pipeline = self.server.store.pipeline_for(
            model_name,
            task=task if isinstance(task, str) else None,
            params=params,
            manifest=manifest,
        )
        result = pipeline.run(image, render=True)
        annotated = result.annotated if result.annotated is not None else image
        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "adapter": result.adapter,
                "annotated_image": image_to_data_url(annotated),
                "report": result.to_dict(),
                "array_names": sorted(result.arrays.keys()),
            },
        )


def create_server(
    models_dir: str | Path,
    host: str = "127.0.0.1",
    port: int = 7860,
) -> _UIHTTPServer:
    ensure_builtins()
    discover_plugins([])
    store = ModelStore(models_dir)
    return _UIHTTPServer((host, int(port)), store)


def run_ui(
    models_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
    open_browser: bool = False,
) -> None:
    server = create_server(models_dir, host, port)
    actual_host, actual_port = server.server_address[0], server.server_address[1]
    display_host = "127.0.0.1" if actual_host in ("0.0.0.0", "::") else actual_host
    url = f"http://{display_host}:{actual_port}/"
    print(f"ONNX Vision Kit UI: {url}")
    print(f"Models directory:   {server.store.root}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    finally:
        server.server_close()
