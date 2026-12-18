"""Base classes and helpers for adapters and renderers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from PIL import Image

from .errors import AdapterError

if TYPE_CHECKING:  # pragma: no cover
    from .manifest import ModelSpec
    from .preprocessing import PreparedInput
    from .session import OnnxModel


class Adapter(ABC):
    """Turns an image into model feeds and model outputs into a result.

    Subclass this to support a new model family or task, then register the
    class with ``@register_adapter("my-task")``. The class is intentionally
    stateless between calls so one instance can be reused across requests.
    """

    name: ClassVar[str] = ""
    renderer: ClassVar[str | None] = None
    default_resize: ClassVar[str] = "stretch"
    default_params: ClassVar[dict[str, Any]] = {}

    def __init__(self, spec: "ModelSpec") -> None:
        self.spec = spec
        self.params = {**self.default_params, **spec.params}

    def preprocess(self, image: Image.Image, model: "OnnxModel") -> "PreparedInput":
        from .preprocessing import prepare_input

        return prepare_input(image, model, self.spec, default_resize=self.default_resize)

    @abstractmethod
    def postprocess(
        self,
        outputs: dict[str, np.ndarray],
        prepared: "PreparedInput",
        model: "OnnxModel",
    ) -> tuple[Any, dict[str, np.ndarray]]:
        """Return ``(result, arrays)`` for one inference call.

        ``result`` must provide ``to_dict()``. ``arrays`` may contain extra
        numpy artifacts (for example a depth map or raw outputs) that are saved
        separately and never embedded in the JSON report.
        """


class Renderer(ABC):
    """Draws a task result onto an image."""

    name: ClassVar[str] = ""

    @abstractmethod
    def render(
        self,
        image: Image.Image,
        result: Any,
        arrays: dict[str, np.ndarray],
        spec: "ModelSpec",
        prepared: "PreparedInput",
        adapter: Adapter,
    ) -> Image.Image:
        raise NotImplementedError


def pick_output(
    outputs: dict[str, np.ndarray],
    params: dict[str, Any],
    *,
    index_default: int = 0,
) -> tuple[str, np.ndarray]:
    """Select an output by ``output_name`` or ``output_index`` parameter."""

    name = params.get("output_name")
    if name:
        if name not in outputs:
            raise AdapterError(
                f"Output '{name}' not found. Available outputs: {', '.join(outputs)}"
            )
        return str(name), np.asarray(outputs[name])
    index = params.get("output_index", index_default)
    names = list(outputs)
    if not isinstance(index, int) or isinstance(index, bool) or index < 0 or index >= len(names):
        raise AdapterError(
            f"output_index={index!r} is out of range for {len(names)} output(s): {', '.join(names)}"
        )
    return names[index], np.asarray(outputs[names[index]])
