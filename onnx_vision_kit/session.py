"""ONNX Runtime model wrapper with provider selection and metadata helpers."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .errors import InferenceError, ModelLoadError, ProviderError

log = logging.getLogger(__name__)

try:  # onnxruntime is a declared dependency; keep the import error readable.
    import onnxruntime as ort
except Exception as _ort_exc:  # pragma: no cover - depends on environment
    ort = None
    _ORT_IMPORT_ERROR = _ort_exc
else:
    _ORT_IMPORT_ERROR = None


_PROVIDER_ALIASES = {
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "gpu": "CUDAExecutionProvider",
    "rocm": "ROCMExecutionProvider",
    "dml": "DmlExecutionProvider",
    "directml": "DmlExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "tensorrt": "TensorrtExecutionProvider",
    "trt": "TensorrtExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
}
_AUTO_PROVIDER_ORDER = (
    "CUDAExecutionProvider",
    "ROCMExecutionProvider",
    "DmlExecutionProvider",
    "CoreMLExecutionProvider",
    "CPUExecutionProvider",
)
_DTYPE_MAP = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(uint8)": np.uint8,
    "tensor(int8)": np.int8,
    "tensor(uint16)": np.uint16,
    "tensor(int16)": np.int16,
    "tensor(uint32)": np.uint32,
    "tensor(int32)": np.int32,
    "tensor(uint64)": np.uint64,
    "tensor(int64)": np.int64,
    "tensor(bool)": np.bool_,
}


def _require_ort() -> Any:
    if ort is None:
        raise ModelLoadError(
            "onnxruntime is not available. Install it with "
            "`pip install onnxruntime` (or onnxruntime-gpu / onnxruntime-directml)."
        ) from _ORT_IMPORT_ERROR
    return ort


def available_providers() -> list[str]:
    """List execution providers compiled into the installed onnxruntime."""

    if ort is None:
        return []
    try:
        return list(ort.get_available_providers())
    except Exception:  # pragma: no cover - defensive
        return []


def normalize_provider(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ProviderError("Execution provider names must be non-empty strings.")
    key = name.strip()
    if key.endswith("ExecutionProvider"):
        return key
    canonical = _PROVIDER_ALIASES.get(key.lower())
    if canonical is None:
        known = ", ".join(sorted(_PROVIDER_ALIASES))
        raise ProviderError(
            f"Unknown execution provider '{name}'. Use one of: {known} "
            "or a full provider name such as CUDAExecutionProvider."
        )
    return canonical


def resolve_providers(requested: Iterable[str] | None = None) -> list[str]:
    """Resolve CLI/API provider names into valid ONNX Runtime provider names."""

    providers = available_providers()
    if requested is None or (isinstance(requested, (list, tuple)) and len(requested) == 0):
        chosen = [p for p in _AUTO_PROVIDER_ORDER if p in providers]
        return chosen or ["CPUExecutionProvider"]
    if isinstance(requested, str):
        requested = [requested]
    resolved: list[str] = []
    for item in requested:
        provider = normalize_provider(item)
        if providers and provider not in providers:
            raise ProviderError(
                f"Execution provider '{provider}' is not available in this onnxruntime "
                f"build. Available: {', '.join(providers)}"
            )
        if provider not in resolved:
            resolved.append(provider)
    return resolved


@dataclass(frozen=True)
class TensorInfo:
    """Metadata for one model input/output tensor."""

    name: str
    shape: tuple[int | str | None, ...]
    type: str

    @property
    def dtype(self) -> Any:
        return _DTYPE_MAP.get(self.type)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": [dim if isinstance(dim, int) else (dim if dim is not None else None) for dim in self.shape],
            "type": self.type,
        }


class OnnxModel:
    """A loaded ONNX Runtime session with basic metadata helpers."""

    def __init__(
        self,
        path: str | Path,
        providers: Iterable[str] | None = None,
        *,
        session_options: Any = None,
    ) -> None:
        rt = _require_ort()
        self.path = Path(path).expanduser()
        if not self.path.is_file():
            raise ModelLoadError(f"ONNX model not found: {self.path}")
        self.path = self.path.resolve()
        self.size_bytes = self.path.stat().st_size
        self._check_external_data()

        available = available_providers()
        explicit = providers is not None and not (
            isinstance(providers, (list, tuple)) and len(providers) == 0
        )
        requested = resolve_providers(providers)
        attempts: list[tuple[str, list[str]]] = [("requested", requested)]
        if not explicit and requested != ["CPUExecutionProvider"]:
            attempts.append(("CPU fallback", ["CPUExecutionProvider"]))

        session = None
        last_error: Exception | None = None
        for label, candidate in attempts:
            try:
                session = rt.InferenceSession(
                    str(self.path),
                    sess_options=session_options,
                    providers=candidate,
                )
                if label == "CPU fallback":
                    log.warning(
                        "Model '%s' could not start on %s; using CPUExecutionProvider instead.",
                        self.path.name,
                        requested,
                    )
                break
            except Exception as exc:  # noqa: BLE001 - ORT raises varied error types
                last_error = exc
                log.debug("Provider attempt %s failed for %s: %s", candidate, self.path, exc)
        if session is None:
            raise ModelLoadError(
                f"Failed to load ONNX model '{self.path}': {last_error}"
            ) from last_error

        self.session = session
        self.providers = list(session.get_providers())
        self.available_providers = available
        self.inputs = [
            TensorInfo(item.name, tuple(item.shape), item.type) for item in session.get_inputs()
        ]
        self.outputs = [
            TensorInfo(item.name, tuple(item.shape), item.type) for item in session.get_outputs()
        ]
        self.input_names = [item.name for item in self.inputs]
        self.output_names = [item.name for item in self.outputs]
        try:
            meta = session.get_modelmeta()
            self.metadata = dict(getattr(meta, "custom_metadata_map", {}) or {})
            self.graph_name = getattr(meta, "graph_name", "") or ""
            self.description = getattr(meta, "description", "") or ""
            self.producer_name = getattr(meta, "producer_name", "") or ""
        except Exception:  # pragma: no cover - metadata is best-effort
            self.metadata = {}
            self.graph_name = ""
            self.description = ""
            self.producer_name = ""

    def _check_external_data(self) -> None:
        try:
            import onnx
        except ImportError:
            return
        try:
            proto = onnx.load(str(self.path), load_external_data=False)
        except Exception as exc:
            raise ModelLoadError(f"Unable to parse ONNX file '{self.path}': {exc}") from exc
        tensors = list(proto.graph.initializer)
        for node in proto.graph.node:
            for attribute in node.attribute:
                if attribute.type == onnx.AttributeProto.TENSOR:
                    tensors.append(attribute.t)
                elif attribute.type == onnx.AttributeProto.TENSORS:
                    tensors.extend(attribute.tensors)
        missing: list[str] = []
        for tensor in tensors:
            if getattr(tensor, "data_location", 0) != onnx.TensorProto.EXTERNAL:
                continue
            for entry in tensor.external_data:
                if entry.key == "location":
                    location = self.path.parent / entry.value
                    if not location.exists():
                        missing.append(entry.value)
        if missing:
            raise ModelLoadError(
                "Model references external weight file(s) that were not found next to it: "
                + ", ".join(sorted(set(missing)))
                + ". Copy the .onnx and its sidecar .data file(s) together."
            )

    def run(self, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        try:
            raw = self.session.run(None, feeds)
        except Exception as exc:
            raise InferenceError(f"ONNX Runtime inference failed: {exc}") from exc
        return {name: value for name, value in zip(self.output_names, raw)}

    def describe(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "size_bytes": self.size_bytes,
            "providers": list(self.providers),
            "available_providers": list(self.available_providers),
            "inputs": [item.to_dict() for item in self.inputs],
            "outputs": [item.to_dict() for item in self.outputs],
            "metadata": dict(self.metadata),
        }

    def onnx_info(self) -> dict[str, Any]:
        try:
            import onnx
        except ImportError:
            return {
                "available": False,
                "error": "Install the optional onnx package to inspect opset and graph metadata: pip install 'onnx-vision-kit[onnx]'",
            }
        try:
            proto = onnx.load(str(self.path), load_external_data=False)
            return {
                "available": True,
                "ir_version": proto.ir_version,
                "producer_name": proto.producer_name,
                "producer_version": proto.producer_version,
                "graph_name": proto.graph.name,
                "node_count": len(proto.graph.node),
                "opsets": [
                    {"domain": item.domain or "ai.onnx", "version": item.version}
                    for item in proto.opset_import
                ],
            }
        except Exception as exc:
            return {"available": False, "error": str(exc)}

    def inspect(self) -> dict[str, Any]:
        data = self.describe()
        data["onnx"] = self.onnx_info()
        return data
