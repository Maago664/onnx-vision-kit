"""Example adapter discovered through the ``onnx_vision_kit.adapters`` entry point."""

from __future__ import annotations

from typing import Any

import numpy as np

from onnx_vision_kit import Adapter, register_adapter
from onnx_vision_kit.base import pick_output


class EmbeddingResult:
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension

    def to_dict(self) -> dict[str, Any]:
        return {"dimension": self.dimension}


@register_adapter("embedding")
class EmbeddingAdapter(Adapter):
    """Example downstream adapter that turns the output into a flat vector."""

    renderer = None
    default_resize = "stretch"
    default_params = {"l2_normalize": True}

    def postprocess(
        self,
        outputs: dict[str, np.ndarray],
        prepared: Any,
        model: Any,
    ) -> tuple[Any, dict[str, np.ndarray]]:
        _name, raw = pick_output(outputs, self.params)
        vector = np.asarray(raw, dtype=np.float32).reshape(-1)
        if vector.size == 0:
            raise ValueError("Cannot build an embedding from an empty output.")
        if self.params.get("l2_normalize", True):
            vector = vector / max(float(np.linalg.norm(vector)), 1e-12)
        return EmbeddingResult(int(vector.size)), {"embedding": vector}
