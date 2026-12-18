"""Raw adapter: run the model and summarize every output tensor."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ..base import Adapter
from ..registry import register_adapter
from ..results import RawOutputInfo, RawResult

if TYPE_CHECKING:  # pragma: no cover
    from ..preprocessing import PreparedInput
    from ..session import OnnxModel


def _stats(array: np.ndarray) -> tuple[float | None, float | None, float | None]:
    if array.size == 0 or not np.issubdtype(array.dtype, np.number):
        return None, None, None
    try:
        values = array.astype(np.float64, copy=False)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return None, None, None
        return float(finite.min()), float(finite.max()), float(finite.mean())
    except (TypeError, ValueError):
        return None, None, None


@register_adapter("raw")
class RawAdapter(Adapter):
    """Useful for inspecting unfamiliar models and as a base for extensions."""

    name = "raw"
    renderer = "raw"
    default_resize = "stretch"
    default_params = {"max_listed_outputs": 8}

    def postprocess(
        self,
        outputs: dict[str, np.ndarray],
        prepared: "PreparedInput",
        model: "OnnxModel",
    ) -> tuple[Any, dict[str, np.ndarray]]:
        arrays = {name: np.asarray(value) for name, value in outputs.items()}
        limit = int(self.params.get("max_listed_outputs", 8))
        infos: list[RawOutputInfo] = []
        for name, arr in list(arrays.items())[: max(1, limit)]:
            minimum, maximum, mean = _stats(arr)
            infos.append(
                RawOutputInfo(
                    name=name,
                    shape=[int(dim) for dim in arr.shape],
                    dtype=str(arr.dtype),
                    minimum=minimum,
                    maximum=maximum,
                    mean=mean,
                )
            )
        return RawResult(outputs=infos), arrays
