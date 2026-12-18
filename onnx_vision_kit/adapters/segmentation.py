"""Semantic segmentation adapter (multi-class or binary mask)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ..base import Adapter, pick_output
from ..errors import AdapterError
from ..registry import register_adapter
from ..results import SegmentationResult, SegmentClass
from ._math import sigmoid

if TYPE_CHECKING:  # pragma: no cover
    from ..preprocessing import PreparedInput
    from ..session import OnnxModel


@register_adapter("segmentation")
class SegmentationAdapter(Adapter):
    """Segment pixels into classes or a binary foreground mask."""

    name = "segmentation"
    renderer = "segmentation"
    default_resize = "stretch"
    default_params = {
        "mode": "auto",  # auto | multiclass | binary
        "threshold": 0.5,
        "activation": "auto",  # binary only: auto | sigmoid | none
        "output_layout": "auto",  # auto | chw | hwc
        "overlay_alpha": 0.45,
    }

    def postprocess(
        self,
        outputs: dict[str, np.ndarray],
        prepared: "PreparedInput",
        model: "OnnxModel",
    ) -> tuple[Any, dict[str, np.ndarray]]:
        name, raw = pick_output(outputs, self.params)
        arr = np.asarray(raw)
        while arr.ndim > 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        mode_param = str(self.params.get("mode", "auto")).lower()
        if mode_param not in ("auto", "multiclass", "binary"):
            raise AdapterError("segmentation mode must be 'auto', 'multiclass' or 'binary'.")

        channels: int | None = None
        if arr.ndim == 2:
            if mode_param == "multiclass":
                raise AdapterError(
                    "segmentation mode='multiclass' needs a class-channel map (C, H, W) or (H, W, C)."
                )
            mode = "binary"
            spatial = arr
            height, width = spatial.shape
        elif arr.ndim == 3:
            layout = str(self.params.get("output_layout", "auto")).lower()
            if layout not in ("auto", "chw", "hwc"):
                raise AdapterError("segmentation output_layout must be 'auto', 'chw' or 'hwc'.")
            if layout == "auto":
                first, last = arr.shape[0], arr.shape[-1]
                if first <= 512 and (first < last or first <= 4):
                    layout = "chw"
                elif last <= 512 and last < first:
                    layout = "hwc"
                else:
                    layout = "chw"
            if layout == "hwc":
                height, width, channels = arr.shape
                spatial = np.transpose(arr.astype(np.float32), (2, 0, 1))
            else:
                channels, height, width = arr.shape
                spatial = arr.astype(np.float32)
            if channels == 1 and mode_param in ("auto", "binary"):
                mode = "binary"
                spatial = spatial[0]
            else:
                mode = "multiclass" if mode_param != "binary" else "binary"
                if mode == "binary":
                    raise AdapterError("Binary segmentation expects a single channel.")
        else:
            raise AdapterError(
                f"Segmentation expects a 2D mask or 3D class map; got shape {list(raw.shape)} "
                f"from output '{name}'."
            )

        labels = self.spec.labels
        if mode == "multiclass":
            if channels is None:
                raise AdapterError("Could not determine the class channel count.")
            if labels is not None and len(labels) != channels:
                raise AdapterError(
                    f"Manifest has {len(labels)} labels but segmentation output has {channels} classes."
                )
            class_map = np.argmax(spatial, axis=0)
            dtype = np.uint8 if channels <= 255 else np.int32
            class_map = class_map.astype(dtype)
            class_labels = labels if labels is not None else [str(i) for i in range(channels)]
        else:
            threshold = float(self.params.get("threshold", 0.5))
            activation = str(self.params.get("activation", "auto")).lower()
            if activation == "auto":
                finite_probs = spatial[np.isfinite(spatial)]
                if finite_probs.size == spatial.size and finite_probs.size > 0:
                    activation = (
                        "none"
                        if finite_probs.min() >= -1e-6 and finite_probs.max() <= 1.0 + 1e-6
                        else "sigmoid"
                    )
                else:
                    activation = "none"
            if activation == "sigmoid":
                probabilities = sigmoid(spatial)
            elif activation == "none":
                probabilities = spatial
            else:
                raise AdapterError("segmentation activation must be 'auto', 'sigmoid' or 'none'.")
            class_map = (probabilities >= threshold).astype(np.uint8)
            if labels:
                background = labels[0] if len(labels) >= 2 else "background"
                foreground = labels[1] if len(labels) >= 2 else labels[0]
            else:
                background, foreground = "background", "foreground"
            class_labels = [background, foreground]

        total = int(class_map.size)
        counts = np.bincount(class_map.reshape(-1))
        classes_with_pixels = []
        for class_id in np.nonzero(counts)[0]:
            class_id_int = int(class_id)
            label = (
                class_labels[class_id_int]
                if 0 <= class_id_int < len(class_labels)
                else str(class_id_int)
            )
            pixel_count = int(counts[class_id_int])
            classes_with_pixels.append(
                SegmentClass(
                    class_id=class_id_int,
                    label=label,
                    pixel_count=pixel_count,
                    area_fraction=pixel_count / total if total else 0.0,
                )
            )
        classes_with_pixels.sort(key=lambda item: (-item.pixel_count, item.class_id))
        result = SegmentationResult(
            mode=mode,
            width=int(width),
            height=int(height),
            classes=classes_with_pixels,
        )
        return result, {"class_map": class_map}
