"""Conservative task guessing for models without an explicit manifest task."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from ..manifest import ModelSpec
    from ..session import OnnxModel


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _guess_from_name(model: "OnnxModel") -> str:
    name = model.path.name.lower()
    if any(token in name for token in ("yolo", "detr", "detect", "rf-detr")):
        return "detection"
    if any(token in name for token in ("depth", "disparity")):
        return "depth"
    if any(token in name for token in ("seg", "unet", "mask2former", "sam")):
        return "segmentation"
    if any(token in name for token in ("cls", "class", "resnet", "vit", "mobilenet")):
        return "classification"
    return "raw"


def guess_task(model: "OnnxModel", spec: "ModelSpec | None" = None) -> str:
    """Infer a built-in adapter name from metadata, output shape or filename.

    Auto-detection is a convenience for common layouts. Anything ambiguous
    falls back to ``raw`` so the tool never silently invents semantics.
    """

    if spec is not None and spec.task and spec.task != "auto":
        return spec.task
    metadata_task = (getattr(model, "metadata", {}) or {}).get("ovk.task")
    if metadata_task:
        return str(metadata_task).strip() or "raw"
    if not model.outputs:
        return "raw"
    dims = list(model.outputs[0].shape)
    if not dims:
        return "raw"
    rank = len(dims)
    if rank == 2:
        if all(_is_int(dim) for dim in dims):
            first, second = int(dims[0]), int(dims[1])
            if first == 1 and second > 1:
                return "classification"
            if second == 6 and first != 6:
                return "detection"
            if first == 6 and second != 6:
                return "detection"
            return "classification" if first < second else "raw"
        return "classification"
    if rank == 3:
        if _is_int(dims[0]) and int(dims[0]) == 1:
            first, second = dims[1], dims[2]
            if _is_int(first) and _is_int(second):
                a, b = int(first), int(second)
                if a <= 512 and b > a * 2:
                    return "detection"
                if b <= 512 and a > b * 2:
                    return "detection"
                if min(a, b) >= 64 and max(a, b) >= 128:
                    return "depth"
                if a > 1024 and b > 1024:
                    return "depth"
        return _guess_from_name(model)
    if rank == 4:
        if _is_int(dims[0]) and int(dims[0]) == 1:
            first, last = dims[1], dims[3]
            if _is_int(first) and int(first) == 1:
                return "depth"
            if _is_int(last) and int(last) == 1:
                return "depth"
            if _is_int(first) and int(first) > 1:
                return "segmentation"
            if _is_int(last) and int(last) > 1:
                return "segmentation"
        return _guess_from_name(model)
    return "raw"
