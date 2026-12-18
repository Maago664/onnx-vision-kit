"""Image preprocessing shared by the built-in adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image, ImageOps

from .errors import InputError, ManifestError
from .manifest import ModelSpec

if TYPE_CHECKING:  # pragma: no cover
    from .session import OnnxModel


@dataclass
class PreparedInput:
    """A model-ready tensor plus everything needed to map results back."""

    input_name: str
    tensor: np.ndarray
    original_size: tuple[int, int]  # width, height
    input_size: tuple[int, int]  # width, height
    layout: str
    color: str
    channels: int
    resize: str
    scale_x: float
    scale_y: float
    pad_left: int
    pad_top: int
    pad_right: int
    pad_bottom: int
    crop_left: int
    crop_top: int
    mean: tuple[float, ...]
    std: tuple[float, ...]
    scale: float
    dtype: str
    crop_ratio: float = 1.0
    extra_feeds: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    def to_metadata(self) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "input_name": self.input_name,
            "original_size": [self.original_size[0], self.original_size[1]],
            "input_size": [self.input_size[0], self.input_size[1]],
            "layout": self.layout,
            "color": self.color,
            "channels": self.channels,
            "resize": self.resize,
            "scale_x": round(self.scale_x, 6),
            "scale_y": round(self.scale_y, 6),
            "normalization": {
                "scale": self.scale,
                "mean": list(self.mean),
                "std": list(self.std),
                "dtype": self.dtype,
            },
        }
        if self.resize == "letterbox":
            meta["padding"] = {
                "left": self.pad_left,
                "top": self.pad_top,
                "right": self.pad_right,
                "bottom": self.pad_bottom,
            }
        if self.resize == "center_crop":
            meta["crop"] = {"left": self.crop_left, "top": self.crop_top, "ratio": self.crop_ratio}
        return meta

    def to_original_boxes(self, boxes_xyxy: np.ndarray) -> np.ndarray:
        """Map boxes from model-input coordinates back to original pixels.

        Boxes must be in ``x1, y1, x2, y2`` order.
        """

        arr = np.asarray(boxes_xyxy, dtype=np.float32).copy()
        if arr.size == 0:
            return arr.reshape(0, 4)
        arr[..., [0, 2]] = (arr[..., [0, 2]] - self.pad_left + self.crop_left) / self.scale_x
        arr[..., [1, 3]] = (arr[..., [1, 3]] - self.pad_top + self.crop_top) / self.scale_y
        arr[..., [0, 2]] = np.clip(arr[..., [0, 2]], 0.0, float(self.original_size[0]))
        arr[..., [1, 3]] = np.clip(arr[..., [1, 3]], 0.0, float(self.original_size[1]))
        return arr


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _resample(name: str) -> Any:
    key = name.upper()
    try:
        return getattr(Image.Resampling, key)
    except AttributeError:  # Pillow < 9.1 fallback
        return getattr(Image, key)


def _resolve_mean_std(
    spec: ModelSpec, channels: int
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    mean_in = spec.input.mean
    std_in = spec.input.std
    if mean_in is None:
        mean = (0.0,) * channels
    elif len(mean_in) == 1:
        mean = tuple(float(mean_in[0]) for _ in range(channels))
    elif len(mean_in) == channels:
        mean = tuple(float(v) for v in mean_in)
    else:
        raise ManifestError(
            f"input.mean has {len(mean_in)} value(s) but the model input has {channels} channel(s)."
        )
    if std_in is None:
        std = (1.0,) * channels
    elif len(std_in) == 1:
        std = tuple(float(std_in[0]) for _ in range(channels))
    elif len(std_in) == channels:
        std = tuple(float(v) for v in std_in)
    else:
        raise ManifestError(
            f"input.std has {len(std_in)} value(s) but the model input has {channels} channel(s)."
        )
    if any(v <= 0 for v in std):
        raise ManifestError("input.std values must be greater than zero.")
    return mean, std


def prepare_input(
    image: Image.Image,
    model: "OnnxModel",
    spec: ModelSpec,
    *,
    default_resize: str = "stretch",
    allow_extra_inputs: bool = False,
) -> PreparedInput:
    """Resize, pad/crop and normalize an RGB image into a model tensor."""

    if not model.inputs:
        raise InputError("The model has no inputs.")
    if len(model.inputs) != 1 and not allow_extra_inputs:
        names = ", ".join(item.name for item in model.inputs)
        raise InputError(
            "Built-in image adapters require a model with exactly one input; "
            f"this model has {len(model.inputs)} inputs ({names}). "
            "Write a custom adapter when a model needs several feeds "
            "(call prepare_input(..., allow_extra_inputs=True) and fill extra_feeds)."
        )
    if spec.input.name is not None:
        info = next((item for item in model.inputs if item.name == spec.input.name), None)
        if info is None:
            names = ", ".join(item.name for item in model.inputs)
            raise InputError(
                f"Manifest input.name='{spec.input.name}' does not match any model input ({names})."
            )
    elif allow_extra_inputs and len(model.inputs) > 1:
        info = next((item for item in model.inputs if len(item.shape) == 4), model.inputs[0])
    else:
        info = model.inputs[0]
    shape = list(info.shape)
    rank = len(shape)
    if rank not in (3, 4):
        raise InputError(
            f"Unsupported image input rank {rank} for '{info.name}'. "
            "Expected 4D NCHW/NHWC (or 3D CHW/HWC)."
        )

    layout = spec.input.layout
    if rank == 4:
        if layout == "auto":
            first = shape[1]
            last = shape[3]
            if _is_int(first) and first in (1, 3, 4):
                layout = "nchw"
            elif _is_int(last) and last in (1, 3, 4):
                layout = "nhwc"
            else:
                layout = "nchw"
        batch_dim = shape[0]
        if _is_int(batch_dim) and batch_dim != 1:
            raise InputError(
                f"Model input '{info.name}' has static batch size {batch_dim}; only batch size 1 is supported."
            )
        if layout == "nchw":
            ch_dim, h_dim, w_dim = shape[1], shape[2], shape[3]
        else:
            h_dim, w_dim, ch_dim = shape[1], shape[2], shape[3]
        has_batch = True
    else:
        if layout == "auto":
            first = shape[0]
            last = shape[2]
            layout = "nchw" if (_is_int(first) and first in (1, 3, 4)) else (
                "nhwc" if (_is_int(last) and last in (1, 3, 4)) else "nchw"
            )
        if layout == "nchw":
            ch_dim, h_dim, w_dim = shape[0], shape[1], shape[2]
        else:
            h_dim, w_dim, ch_dim = shape[0], shape[1], shape[2]
        has_batch = False

    if _is_int(ch_dim):
        if ch_dim not in (1, 3, 4):
            raise InputError(
                f"Unsupported channel count {ch_dim} for image input '{info.name}'. "
                "Image inputs must have 1, 3 or 4 channels."
            )
        channels = int(ch_dim)
    else:
        if spec.input.mean is not None:
            channels = len(spec.input.mean)
        else:
            channels = 3
        if channels not in (1, 3, 4):
            raise InputError("Cannot infer image channel count; set input.mean or use a 1/3/4-channel model.")

    static_h = int(h_dim) if _is_int(h_dim) and h_dim > 0 else None
    static_w = int(w_dim) if _is_int(w_dim) and w_dim > 0 else None
    if spec.input.size is not None:
        if (static_w is not None and static_w != spec.input.size[0]) or (
            static_h is not None and static_h != spec.input.size[1]
        ):
            raise ManifestError(
                f"input.size={list(spec.input.size)} does not match model input "
                f"size {(static_w, static_h)}. Remove input.size or set it to the export size."
            )
        target_w, target_h = spec.input.size
    elif static_w is not None and static_h is not None:
        target_w, target_h = static_w, static_h
    else:
        raise ManifestError(
            "The model has dynamic spatial input dimensions; set input.size = [width, height] in the manifest."
        )

    resize = spec.input.resize if spec.input.resize != "auto" else default_resize
    if resize not in ("stretch", "letterbox", "center_crop"):
        raise ManifestError(f"Unsupported resize mode '{resize}'.")
    mean, std = _resolve_mean_std(spec, channels)
    if channels == 1:
        color = "gray"
        work = image.convert("L")
    elif channels == 4:
        if spec.input.color == "gray":
            raise InputError("input.color='gray' requires a 1-channel model input.")
        if spec.input.color == "bgr":
            raise InputError("input.color='bgr' supports 3-channel inputs only.")
        color = "rgba"
        work = image.convert("RGBA")
    else:
        if spec.input.color == "gray":
            raise InputError("input.color='gray' requires a 1-channel model input.")
        color = spec.input.color
        work = image.convert("RGB")

    original_w, original_h = image.size
    resample = _resample(spec.input.interpolation)
    pad_left = pad_top = pad_right = pad_bottom = 0
    crop_left = crop_top = 0
    if resize == "stretch":
        work = work.resize((target_w, target_h), resample)
        scale_x = target_w / original_w
        scale_y = target_h / original_h
    elif resize == "letterbox":
        ratio = min(target_w / original_w, target_h / original_h)
        new_w = max(1, min(target_w, int(round(original_w * ratio))))
        new_h = max(1, min(target_h, int(round(original_h * ratio))))
        resized = work.resize((new_w, new_h), resample)
        pad_left = (target_w - new_w) // 2
        pad_top = (target_h - new_h) // 2
        pad_right = target_w - new_w - pad_left
        pad_bottom = target_h - new_h - pad_top
        if channels == 1:
            fill: Any = spec.input.pad_value
        elif channels == 4:
            fill = (spec.input.pad_value, spec.input.pad_value, spec.input.pad_value, 255)
        else:
            fill = (spec.input.pad_value,) * 3
        work = ImageOps.expand(
            resized, border=(pad_left, pad_top, pad_right, pad_bottom), fill=fill
        )
        scale_x = new_w / original_w
        scale_y = new_h / original_h
    else:  # center_crop
        ratio = max(target_w / original_w, target_h / original_h) * spec.input.crop_ratio
        new_w = max(target_w, int(round(original_w * ratio)))
        new_h = max(target_h, int(round(original_h * ratio)))
        resized = work.resize((new_w, new_h), resample)
        crop_left = (new_w - target_w) // 2
        crop_top = (new_h - target_h) // 2
        work = resized.crop((crop_left, crop_top, crop_left + target_w, crop_top + target_h))
        scale_x = new_w / original_w
        scale_y = new_h / original_h

    if work.size != (target_w, target_h):
        raise InputError(
            f"Internal preprocessing error: expected resized image {(target_w, target_h)}, got {work.size}."
        )

    arr = np.asarray(work)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if color == "bgr":
        arr = arr[:, :, [2, 1, 0]]
    arr = arr.astype(np.float32)
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, channels)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, channels)
    normalized = (arr * np.float32(spec.input.scale) - mean_arr) / std_arr
    dtype = np.float16 if spec.input.dtype == "float16" else np.float32
    normalized = normalized.astype(dtype, copy=False)
    if layout == "nchw":
        tensor = np.transpose(normalized, (2, 0, 1))
    else:
        tensor = normalized
    if has_batch:
        tensor = np.expand_dims(tensor, axis=0)
    tensor = np.ascontiguousarray(tensor)

    if len(info.shape) != tensor.ndim:
        raise InputError(
            f"Prepared tensor rank {tensor.ndim} does not match model input rank {len(info.shape)}."
        )
    for index, (expected, actual) in enumerate(zip(info.shape, tensor.shape)):
        if _is_int(expected) and expected > 0 and expected != actual:
            raise InputError(
                f"Prepared tensor shape {list(tensor.shape)} does not match model input "
                f"shape {list(info.shape)} at dimension {index}; check input.layout/resize/size."
            )

    return PreparedInput(
        input_name=info.name,
        tensor=tensor,
        original_size=(original_w, original_h),
        input_size=(target_w, target_h),
        layout=layout,
        color=color,
        channels=channels,
        resize=resize,
        scale_x=scale_x,
        scale_y=scale_y,
        pad_left=pad_left,
        pad_top=pad_top,
        pad_right=pad_right,
        pad_bottom=pad_bottom,
        crop_left=crop_left,
        crop_top=crop_top,
        mean=mean,
        std=std,
        scale=float(spec.input.scale),
        dtype=spec.input.dtype,
        crop_ratio=float(spec.input.crop_ratio),
    )
