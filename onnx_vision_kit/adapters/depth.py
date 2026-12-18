"""Depth-map adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ..base import Adapter, pick_output
from ..errors import AdapterError
from ..registry import register_adapter
from ..results import DepthResult

if TYPE_CHECKING:  # pragma: no cover
    from ..preprocessing import PreparedInput
    from ..session import OnnxModel


@register_adapter("depth")
class DepthAdapter(Adapter):
    """Turn a single-channel depth map into normalized depth data."""

    name = "depth"
    renderer = "depth"
    default_resize = "stretch"
    default_params = {"normalize": "minmax", "colormap": "viridis"}

    def postprocess(
        self,
        outputs: dict[str, np.ndarray],
        prepared: "PreparedInput",
        model: "OnnxModel",
    ) -> tuple[Any, dict[str, np.ndarray]]:
        name, raw = pick_output(outputs, self.params)
        arr = np.asarray(raw, dtype=np.float32)
        while arr.ndim > 2 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2:
            raise AdapterError(
                f"Depth expects a single-channel spatial map; got shape {list(raw.shape)} "
                f"from output '{name}'."
            )
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            raise AdapterError(f"Depth output '{name}' contains no finite values.")
        minimum = float(finite.min())
        maximum = float(finite.max())
        mean = float(finite.mean())
        normalize = str(self.params.get("normalize", "minmax")).lower()
        if normalize == "minmax":
            span = maximum - minimum
            if span <= 1e-12:
                depth = np.zeros_like(arr, dtype=np.float32)
            else:
                depth = (arr - minimum) / span
            depth = np.clip(np.nan_to_num(depth, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        elif normalize == "none":
            depth = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
        else:
            raise AdapterError("depth normalize must be 'minmax' or 'none'.")
        colormap_name = str(self.params.get("colormap", "viridis"))
        result = DepthResult(
            width=int(arr.shape[1]),
            height=int(arr.shape[0]),
            minimum=minimum,
            maximum=maximum,
            mean=mean,
            normalize=normalize,
            colormap=colormap_name,
        )
        return result, {"depth": depth}
