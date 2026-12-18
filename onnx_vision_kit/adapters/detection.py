"""Detection adapter for YOLO-style and end-to-end box models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ..base import Adapter, pick_output
from ..errors import AdapterError
from ..registry import register_adapter
from ..results import Detection, DetectionResult

if TYPE_CHECKING:  # pragma: no cover
    from ..preprocessing import PreparedInput
    from ..session import OnnxModel

_FORMAT_ALIASES = {
    "auto": "auto",
    "yolov5": "yolov5",
    "v5": "yolov5",
    "yolo5": "yolov5",
    "yolov8": "yolov8",
    "v8": "yolov8",
    "yolo8": "yolov8",
    "yolo11": "yolov8",
    "v11": "yolov8",
    "yolo26": "yolov8",
    "yolov10": "end2end",
    "end2end": "end2end",
    "end-to-end": "end2end",
    "e2e": "end2end",
}


def _xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    out = np.empty_like(boxes, dtype=np.float32)
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    return out


def _box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    xx1 = np.maximum(box[0], boxes[:, 0])
    yy1 = np.maximum(box[1], boxes[:, 1])
    xx2 = np.minimum(box[2], boxes[:, 2])
    yy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    area_box = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    area_boxes = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        0.0, boxes[:, 3] - boxes[:, 1]
    )
    union = area_box + area_boxes - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float,
    *,
    agnostic: bool = False,
) -> list[int]:
    """Greedy non-maximum suppression, class-aware by default."""

    if boxes.shape[0] == 0:
        return []
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while order.size > 0:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        iou = _box_iou(boxes[current], boxes[rest])
        if agnostic:
            suppress = iou > iou_threshold
        else:
            suppress = (iou > iou_threshold) & (class_ids[rest] == class_ids[current])
        order = rest[~suppress]
    return keep


def _looks_like_end2end(arr: np.ndarray) -> bool:
    """Heuristic: (N, 6) with an integer-looking class column."""

    if arr.ndim != 2 or arr.shape[1] < 6 or arr.shape[0] == 0:
        return False
    cls = arr[:, 5]
    if not np.all(np.isfinite(cls)):
        return False
    if not np.all(np.abs(cls - np.round(cls)) <= 1e-3):
        return False
    scores = arr[:, 4]
    if not np.all(np.isfinite(scores)):
        return False
    return bool(np.any((scores >= 0) & (scores <= 1)))


def _parse_rows(rows: np.ndarray, fmt: str, nc: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    channels = rows.shape[1]
    if fmt == "yolov8":
        if nc is not None and channels != 4 + nc:
            raise AdapterError(
                f"YOLOv8 output has {channels} channel(s), expected 4 + {nc} classes = {4 + nc}."
            )
        if channels < 5:
            raise AdapterError(f"YOLOv8 output needs at least 5 channels, got {channels}.")
        boxes = _xywh_to_xyxy(rows[:, :4])
        class_scores = rows[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(class_scores.shape[0]), class_ids]
    elif fmt == "yolov5":
        if nc is not None and channels != 5 + nc:
            raise AdapterError(
                f"YOLOv5 output has {channels} channel(s), expected 5 + {nc} classes = {5 + nc}."
            )
        if channels < 6:
            raise AdapterError(f"YOLOv5 output needs at least 6 channels, got {channels}.")
        boxes = _xywh_to_xyxy(rows[:, :4])
        objectness = rows[:, 4]
        class_scores = rows[:, 5:]
        class_ids = np.argmax(class_scores, axis=1)
        scores = objectness * class_scores[np.arange(class_scores.shape[0]), class_ids]
    else:  # pragma: no cover - guarded by caller
        raise AdapterError(f"Unsupported detection format '{fmt}'.")
    return boxes.astype(np.float32), scores.astype(np.float32), class_ids.astype(np.int64)


def _end2end_rows(arr: np.ndarray, transpose: bool | None) -> np.ndarray:
    if transpose is True:
        rows = arr.T
    elif transpose is False:
        rows = arr
    elif arr.shape[0] == 6 and arr.shape[1] != 6:
        rows = arr.T
    else:
        rows = arr
    if rows.ndim != 2 or rows.shape[1] < 6:
        raise AdapterError(
            "end2end detection expects (N, 6): x1, y1, x2, y2, score, class_id."
        )
    return rows


def _infer_format(
    arr: np.ndarray,
    requested: str,
    nc: int | None,
    transpose: bool | None,
    path_hint: str,
) -> tuple[str, np.ndarray]:
    a, b = arr.shape
    if requested == "end2end":
        return "end2end", _end2end_rows(arr, transpose)
    if requested in ("yolov8", "yolov5"):
        expected = (4 + nc if requested == "yolov8" else 5 + nc) if nc is not None else None
        if transpose is True:
            rows = arr.T
        elif transpose is False:
            rows = arr
        elif expected is not None:
            if a == expected and b == expected:
                raise AdapterError(
                    "Detection output is square and ambiguous; set params.transpose explicitly."
                )
            rows = arr.T if a == expected else arr
        else:
            rows = arr.T if (a <= 1024 and b > a) else arr
        if expected is not None and rows.shape[1] != expected:
            raise AdapterError(
                f"Output shape {list(arr.shape)} does not match {requested} with {nc} classes "
                f"({expected} channels)."
            )
        return requested, rows

    # auto
    if b == 6 and a != 6 and _looks_like_end2end(arr):
        return "end2end", arr
    if a == 6 and b != 6 and _looks_like_end2end(arr.T):
        return "end2end", arr.T

    if nc is not None:
        c8, c5 = 4 + nc, 5 + nc
        matches: list[tuple[str, np.ndarray]] = []
        if a == c8 and b != a:
            matches.append(("yolov8", arr.T))
        if b == c8:
            matches.append(("yolov8", arr))
        if b == c5:
            matches.append(("yolov5", arr))
        if a == c5 and b != a:
            matches.append(("yolov5", arr.T))
        if a == c8 and b == c8:
            raise AdapterError(
                "Detection output is square and ambiguous; set params.format or params.transpose."
            )
        unique: dict[tuple[str, tuple[int, ...]], tuple[str, np.ndarray]] = {}
        for fmt, rows in matches:
            unique[(fmt, rows.shape)] = (fmt, rows)
        if len(unique) == 1:
            return next(iter(unique.values()))
        if len(unique) > 1:
            # Both YOLOv5 and YOLOv8 layouts fit (e.g. nc=1): prefer the explicit
            # hint when available, otherwise ask for clarity.
            if "v5" in path_hint:
                for fmt, rows in unique.values():
                    if fmt == "yolov5":
                        return fmt, rows
            raise AdapterError(
                "Detection output is ambiguous for the given labels. "
                "Set params.format to 'yolov8', 'yolov5' or 'end2end'."
            )
        raise AdapterError(
            f"Output shape {list(arr.shape)} does not match YOLOv5/YOLOv8 for {nc} labels "
            f"(expected {c8} or {c5} channels)."
        )

    # No labels: common channel-first YOLOv8 export (1, 4+nc, anchors).
    if a <= 1024 and b > a:
        return "yolov8", arr.T
    if "v5" in path_hint:
        rows = arr.T if a <= 1024 and b > a else arr
        return "yolov5", rows
    if b <= 1024 and a > b:
        if transpose is not None:
            return "yolov8", arr if transpose else arr.T
        raise AdapterError(
            f"Output shape {list(arr.shape)} is ambiguous without labels. "
            "Add labels to the manifest or set params.format to 'yolov5'/'yolov8'/'end2end'."
        )
    raise AdapterError(
        f"Cannot determine the detection output layout from shape {list(arr.shape)}. "
        "Add labels to the manifest or set params.format."
    )


@register_adapter("detection")
class DetectionAdapter(Adapter):
    """Detect bounding boxes from YOLO-style or end-to-end outputs."""

    name = "detection"
    renderer = "detection"
    default_resize = "letterbox"
    default_params = {
        "format": "auto",
        "confidence": 0.25,
        "iou": 0.45,
        "max_detections": 300,
        "agnostic_nms": False,
        "normalized_boxes": "auto",
        "transpose": None,
    }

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
        if arr.ndim != 2 or arr.size == 0:
            raise AdapterError(
                f"Detection expects a 2D (N, attributes) output after batch removal; "
                f"got shape {list(raw.shape)} from output '{name}'."
            )
        try:
            fmt_request = _FORMAT_ALIASES[str(self.params.get("format", "auto")).lower()]
            confidence = float(self.params.get("confidence", 0.25))
            iou_threshold = float(self.params.get("iou", 0.45))
            max_detections = int(self.params.get("max_detections", 300))
            agnostic = bool(self.params.get("agnostic_nms", False))
        except (KeyError, TypeError, ValueError) as exc:
            raise AdapterError(f"Invalid detection parameter: {exc}") from exc
        if not 0.0 <= confidence <= 1.0:
            raise AdapterError("detection confidence must be between 0 and 1.")
        if not 0.0 <= iou_threshold <= 1.0:
            raise AdapterError("detection iou must be between 0 and 1.")
        if max_detections < 1:
            raise AdapterError("detection max_detections must be at least 1.")

        transpose = self.params.get("transpose")
        if transpose is not None and not isinstance(transpose, bool):
            raise AdapterError("detection transpose must be true, false or null.")
        nc = len(self.spec.labels) if self.spec.labels is not None else None
        path_hint = model.path.name.lower()
        fmt, rows = _infer_format(arr, fmt_request, nc, transpose, path_hint)

        if fmt in ("yolov8", "yolov5"):
            boxes, scores, class_ids = _parse_rows(rows, fmt, nc)
        else:
            rows_e2e = _end2end_rows(rows, None) if rows.ndim == 2 else rows
            if rows_e2e.shape[1] < 6:
                raise AdapterError(
                    "end2end detection expects x1, y1, x2, y2, score, class_id columns."
                )
            boxes = rows_e2e[:, :4].astype(np.float32)
            scores = rows_e2e[:, 4].astype(np.float32)
            class_ids = np.rint(rows_e2e[:, 5]).astype(np.int64)

        boxes = boxes.reshape(-1, 4)
        scores = scores.reshape(-1)
        class_ids = class_ids.reshape(-1)
        finite = (
            np.all(np.isfinite(boxes), axis=1)
            & np.isfinite(scores)
            & (scores >= confidence)
            & (boxes[:, 2] > boxes[:, 0])
            & (boxes[:, 3] > boxes[:, 1])
        )
        boxes, scores, class_ids = boxes[finite], scores[finite], class_ids[finite]
        if nc is not None:
            invalid_classes = (class_ids < 0) | (class_ids >= nc)
            if np.any(invalid_classes):
                raise AdapterError(
                    f"Model predicted class id {int(class_ids[invalid_classes][0])}, "
                    f"but the manifest defines {nc} labels."
                )

        normalized_param = self.params.get("normalized_boxes", "auto")
        if normalized_param == "auto":
            normalized = bool(boxes.size and float(np.nanmax(np.abs(boxes))) <= 1.001)
        elif isinstance(normalized_param, bool):
            normalized = normalized_param
        else:
            raise AdapterError("detection normalized_boxes must be 'auto', true or false.")
        if normalized and boxes.size:
            boxes = boxes.copy()
            boxes[:, [0, 2]] *= prepared.input_size[0]
            boxes[:, [1, 3]] *= prepared.input_size[1]

        keep = nms(boxes, scores, class_ids, iou_threshold, agnostic=agnostic)
        keep = keep[:max_detections]
        if keep:
            boxes = boxes[keep]
            scores = scores[keep]
            class_ids = class_ids[keep]
        else:
            boxes = boxes[:0]
            scores = scores[:0]
            class_ids = class_ids[:0]
        boxes = prepared.to_original_boxes(boxes)
        if boxes.size:
            valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            boxes, scores, class_ids = boxes[valid], scores[valid], class_ids[valid]

        labels = self.spec.labels
        detections = []
        for box, score, class_id in zip(boxes, scores, class_ids):
            class_id_int = int(class_id)
            label = (
                labels[class_id_int]
                if labels is not None and 0 <= class_id_int < len(labels)
                else str(class_id_int)
            )
            detections.append(
                Detection(
                    class_id=class_id_int,
                    label=label,
                    score=float(score),
                    box=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                )
            )
        return DetectionResult(detections=detections), {}
