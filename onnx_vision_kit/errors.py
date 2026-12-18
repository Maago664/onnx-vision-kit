"""Exception hierarchy for ONNX Vision Kit."""

from __future__ import annotations


class OVKError(Exception):
    """Base class for all errors raised by ONNX Vision Kit."""


class ModelLoadError(OVKError):
    """The ONNX model could not be loaded or initialized."""


class ProviderError(OVKError):
    """A requested ONNX Runtime execution provider is unavailable or invalid."""


class ManifestError(OVKError):
    """A model manifest is malformed or inconsistent."""


class PluginError(OVKError):
    """A third-party adapter/renderer plugin could not be registered."""


class InputError(OVKError):
    """The input image or an inference option is invalid."""


class AdapterError(OVKError):
    """An adapter cannot process the model's inputs or outputs."""


class InferenceError(OVKError):
    """ONNX Runtime failed while executing the model."""


class RenderError(OVKError):
    """A renderer failed to visualize a result."""
