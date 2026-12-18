"""Image loading, saving and small drawing helpers."""

from __future__ import annotations

import base64
import colorsys
import io
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

from .errors import InputError, RenderError

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".gif")

_PALETTE = [
    (255, 93, 93),
    (255, 176, 32),
    (250, 224, 77),
    (126, 231, 135),
    (45, 212, 191),
    (56, 189, 248),
    (139, 92, 246),
    (244, 114, 182),
    (249, 115, 22),
    (163, 230, 53),
    (34, 211, 238),
    (232, 121, 249),
]


def load_image(source: str | Path | Image.Image | np.ndarray) -> Image.Image:
    """Coerce a path, PIL image or numpy array into an RGB PIL image."""

    if isinstance(source, Image.Image):
        image = source
    elif isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 2:
            arr = arr[:, :, None]
        if arr.ndim != 3 or arr.shape[2] not in (1, 3, 4):
            raise InputError(
                f"Unsupported numpy image shape {tuple(source.shape)}; expected HxW, HxWx3 or HxWx4."
            )
        if np.issubdtype(arr.dtype, np.floating):
            if np.nanmax(arr) <= 1.0:
                arr = arr * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.shape[2] == 1:
            image = Image.fromarray(arr[:, :, 0], mode="L")
        elif arr.shape[2] == 4:
            image = Image.fromarray(arr, mode="RGBA")
        else:
            image = Image.fromarray(arr, mode="RGB")
    elif isinstance(source, (str, Path)):
        path = Path(source).expanduser()
        if not path.is_file():
            raise InputError(f"Image not found: {path}")
        try:
            with Image.open(path) as handle:
                handle.load()
                image = ImageOps.exif_transpose(handle)
                image = image.copy()
        except (UnidentifiedImageError, OSError) as exc:
            raise InputError(f"Cannot read image '{path}': {exc}") from exc
    else:
        raise InputError(
            f"Unsupported image source {type(source).__name__}; use a path, PIL image or numpy array."
        )
    try:
        return image.convert("RGB")
    except Exception as exc:  # pragma: no cover - defensive
        raise InputError(f"Unable to convert image to RGB: {exc}") from exc


def save_image(image: Image.Image, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target)
    return target


def image_to_png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def image_to_data_url(image: Image.Image, fmt: str = "PNG") -> str:
    buffer = io.BytesIO()
    if fmt.upper() == "JPEG":
        image.convert("RGB").save(buffer, format="JPEG", quality=92)
        mime = "image/jpeg"
    else:
        image.save(buffer, format="PNG")
        mime = "image/png"
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


_FONT_CANDIDATES = {
    False: [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ],
    True: [
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ],
}


@lru_cache(maxsize=64)
def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    size = max(8, int(size))
    for candidate in _FONT_CANDIDATES[bold]:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:  # pragma: no cover - older Pillow
        return ImageFont.load_default()


def text_bbox(draw: ImageDraw.ImageDraw, text: str, text_font: ImageFont.ImageFont) -> tuple[int, int, int, int]:
    return draw.textbbox((0, 0), text, font=text_font)


def class_color(class_id: int) -> tuple[int, int, int]:
    if class_id < len(_PALETTE):
        return _PALETTE[class_id]
    hue = (class_id * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.62, 0.98)
    return int(r * 255), int(g * 255), int(b * 255)


def draw_panel(
    image: Image.Image,
    xy: tuple[int, int, int, int],
    *,
    radius: int = 10,
    fill: tuple[int, int, int, int] = (11, 17, 27, 214),
    outline: tuple[int, int, int, int] | None = (255, 255, 255, 36),
) -> Image.Image:
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=1)
    return Image.alpha_composite(base, overlay).convert("RGB")


_COLORMAPS: dict[str, list[tuple[int, int, int]]] = {
    "viridis": [
        (68, 1, 84),
        (59, 82, 139),
        (33, 145, 140),
        (94, 201, 98),
        (253, 231, 37),
    ],
    "magma": [
        (0, 0, 4),
        (28, 16, 68),
        (79, 18, 123),
        (129, 37, 129),
        (181, 54, 122),
        (229, 80, 100),
        (251, 135, 97),
        (254, 194, 135),
        (252, 253, 191),
    ],
    "plasma": [
        (13, 8, 135),
        (75, 3, 161),
        (125, 3, 168),
        (168, 34, 150),
        (203, 70, 121),
        (229, 107, 93),
        (248, 148, 65),
        (253, 195, 40),
        (240, 249, 33),
    ],
    "gray": [(0, 0, 0), (255, 255, 255)],
}


def colormap(values: np.ndarray, name: str = "viridis") -> np.ndarray:
    """Apply a named colormap to values in [0, 1]."""

    key = (name or "viridis").lower()
    if key not in _COLORMAPS:
        raise RenderError(
            f"Unknown colormap '{name}'. Supported: {', '.join(sorted(_COLORMAPS))}"
        )
    t = np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    t = np.clip(t, 0.0, 1.0)
    anchors = np.asarray(_COLORMAPS[key], dtype=np.float32)
    positions = np.linspace(0.0, 1.0, len(anchors), dtype=np.float32)
    out = np.empty((*t.shape, 3), dtype=np.float32)
    for channel in range(3):
        out[..., channel] = np.interp(t, positions, anchors[:, channel])
    return np.clip(out, 0, 255).astype(np.uint8)
