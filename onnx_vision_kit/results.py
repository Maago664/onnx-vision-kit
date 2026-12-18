"""Typed task results and their JSON-friendly representations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def _round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


@dataclass(frozen=True)
class ImageInfo:
    width: int
    height: int

    def to_dict(self) -> dict[str, int]:
        return {"width": int(self.width), "height": int(self.height)}


@dataclass(frozen=True)
class Detection:
    class_id: int
    label: str
    score: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in original pixels

    def to_dict(self) -> dict[str, Any]:
        x1, y1, x2, y2 = self.box
        return {
            "class_id": int(self.class_id),
            "label": self.label,
            "score": _round(self.score),
            "box": {
                "x1": _round(x1, 2),
                "y1": _round(y1, 2),
                "x2": _round(x2, 2),
                "y2": _round(y2, 2),
            },
        }


@dataclass
class DetectionResult:
    detections: list[Detection] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": len(self.detections),
            "detections": [item.to_dict() for item in self.detections],
        }


@dataclass(frozen=True)
class Prediction:
    class_id: int
    label: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": int(self.class_id),
            "label": self.label,
            "score": _round(self.score),
        }


@dataclass
class ClassificationResult:
    predictions: list[Prediction] = field(default_factory=list)
    classes_total: int = 0
    activation: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        return {
            "classes": int(self.classes_total),
            "activation": self.activation,
            "predictions": [item.to_dict() for item in self.predictions],
        }


@dataclass
class DepthResult:
    width: int
    height: int
    minimum: float
    maximum: float
    mean: float
    normalize: str
    colormap: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": int(self.width),
            "height": int(self.height),
            "minimum": _round(self.minimum),
            "maximum": _round(self.maximum),
            "mean": _round(self.mean),
            "normalize": self.normalize,
            "colormap": self.colormap,
        }


@dataclass(frozen=True)
class SegmentClass:
    class_id: int
    label: str
    pixel_count: int
    area_fraction: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": int(self.class_id),
            "label": self.label,
            "pixel_count": int(self.pixel_count),
            "area_fraction": _round(self.area_fraction, 5),
        }


@dataclass
class SegmentationResult:
    mode: str
    width: int
    height: int
    classes: list[SegmentClass] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "width": int(self.width),
            "height": int(self.height),
            "classes": [item.to_dict() for item in self.classes],
        }


@dataclass(frozen=True)
class RawOutputInfo:
    name: str
    shape: list[int]
    dtype: str
    minimum: float | None
    maximum: float | None
    mean: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "minimum": _round(self.minimum) if self.minimum is not None else None,
            "maximum": _round(self.maximum) if self.maximum is not None else None,
            "mean": _round(self.mean) if self.mean is not None else None,
        }


@dataclass
class RawResult:
    outputs: list[RawOutputInfo] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"outputs": [item.to_dict() for item in self.outputs]}
