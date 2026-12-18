"""Classification adapter for image-to-vector models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ..base import Adapter, pick_output
from ..errors import AdapterError
from ..registry import register_adapter
from ..results import ClassificationResult, Prediction
from ._math import sigmoid, softmax

if TYPE_CHECKING:  # pragma: no cover
    from ..preprocessing import PreparedInput
    from ..session import OnnxModel


@register_adapter("classification")
class ClassificationAdapter(Adapter):
    """Classify an image into a vector of class scores."""

    name = "classification"
    renderer = "classification"
    default_resize = "center_crop"
    default_params = {
        "top_k": 5,
        "activation": "auto",  # auto | softmax | sigmoid | none
        "threshold": 0.0,
    }

    def postprocess(
        self,
        outputs: dict[str, np.ndarray],
        prepared: "PreparedInput",
        model: "OnnxModel",
    ) -> tuple[Any, dict[str, np.ndarray]]:
        name, arr = pick_output(outputs, self.params)
        arr = np.asarray(arr)
        while arr.ndim > 1 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 1 or arr.size == 0:
            raise AdapterError(
                f"Classification expects a 1D class vector after batch removal; "
                f"got shape {list(arr.shape)} from output '{name}'."
            )
        logits = arr.astype(np.float64)
        total = int(logits.size)
        activation = str(self.params.get("activation", "auto")).lower()
        if activation == "auto":
            finite = logits[np.isfinite(logits)]
            looks_like_probabilities = (
                finite.size == logits.size
                and finite.size > 0
                and float(finite.min()) >= -1e-6
                and float(finite.max()) <= 1.0 + 1e-6
                and abs(float(finite.sum()) - 1.0) <= 1e-2
            )
            if looks_like_probabilities:
                probabilities = logits
                used = "none"
            else:
                probabilities = softmax(logits)
                used = "softmax"
        elif activation == "softmax":
            probabilities = softmax(logits)
            used = "softmax"
        elif activation == "sigmoid":
            probabilities = sigmoid(logits)
            used = "sigmoid"
        elif activation == "none":
            probabilities = logits
            used = "none"
        else:
            raise AdapterError(
                "classification activation must be one of: auto, softmax, sigmoid, none."
            )

        labels = self.spec.labels
        if labels is not None and len(labels) != total:
            raise AdapterError(
                f"Manifest has {len(labels)} labels but the model produced {total} classes."
            )
        try:
            top_k = max(1, min(total, int(self.params.get("top_k", 5))))
            threshold = float(self.params.get("threshold", 0.0))
        except (TypeError, ValueError) as exc:
            raise AdapterError("classification top_k/threshold must be numbers.") from exc

        order = np.argsort(-probabilities, kind="stable")
        eligible = [int(i) for i in order if float(probabilities[i]) >= threshold][:top_k]
        predictions = [
            Prediction(
                class_id=index,
                label=labels[index] if labels is not None else str(index),
                score=float(probabilities[index]),
            )
            for index in eligible
        ]
        return ClassificationResult(predictions, total, used), {}
