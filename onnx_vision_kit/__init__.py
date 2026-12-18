"""ONNX Vision Kit: a small, hackable foundation for ONNX vision apps."""

from __future__ import annotations

from ._version import __version__
from .base import Adapter, Renderer, pick_output
from .errors import (
    AdapterError,
    InferenceError,
    InputError,
    ManifestError,
    ModelLoadError,
    OVKError,
    PluginError,
    ProviderError,
    RenderError,
)
from .imaging import image_to_data_url, load_image, save_image
from .manifest import InputSpec, ModelSpec, find_sidecar_manifest
from .output import write_result_files
from .pipeline import VisionPipeline, VisionResult, inspect_model, run_image
from .registry import (
    adapters,
    discover_plugins,
    load_plugins,
    register_adapter,
    register_renderer,
    renderers,
)
from .results import (
    ClassificationResult,
    DepthResult,
    Detection,
    DetectionResult,
    ImageInfo,
    Prediction,
    RawOutputInfo,
    RawResult,
    SegmentClass,
    SegmentationResult,
)
from .session import OnnxModel, TensorInfo, available_providers

__all__ = [
    "__version__",
    "Adapter",
    "Renderer",
    "VisionPipeline",
    "VisionResult",
    "ModelSpec",
    "InputSpec",
    "OnnxModel",
    "TensorInfo",
    "available_providers",
    "inspect_model",
    "run_image",
    "load_image",
    "save_image",
    "image_to_data_url",
    "write_result_files",
    "register_adapter",
    "register_renderer",
    "load_plugins",
    "discover_plugins",
    "adapters",
    "renderers",
    "find_sidecar_manifest",
    "pick_output",
    "OVKError",
    "ModelLoadError",
    "ProviderError",
    "ManifestError",
    "PluginError",
    "InputError",
    "AdapterError",
    "InferenceError",
    "RenderError",
    "Detection",
    "DetectionResult",
    "Prediction",
    "ClassificationResult",
    "DepthResult",
    "SegmentationResult",
    "SegmentClass",
    "RawResult",
    "RawOutputInfo",
    "ImageInfo",
]
