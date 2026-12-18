"""Built-in renderers that turn typed results into annotated images."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .base import Adapter, Renderer
from .errors import RenderError
from .imaging import class_color, colormap, draw_panel, font
from .registry import register_renderer

if TYPE_CHECKING:  # pragma: no cover
    from .manifest import ModelSpec
    from .preprocessing import PreparedInput

_TEXT = (241, 245, 249)
_MUTED = (203, 213, 225)
_TRACK = (51, 65, 85)


def _line_height(draw: ImageDraw.ImageDraw, text_font: ImageFont.ImageFont) -> int:
    bbox = draw.textbbox((0, 0), "Ag", font=text_font)
    return max(1, bbox[3] - bbox[1])


def _text_width(draw: ImageDraw.ImageDraw, text: str, text_font: ImageFont.ImageFont) -> int:
    bbox = draw.textbbox((0, 0), text, font=text_font)
    return bbox[2] - bbox[0]


def _draw_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    text_font: ImageFont.ImageFont,
    fill: tuple[int, int, int],
) -> None:
    bbox = draw.textbbox((0, 0), text, font=text_font)
    draw.text((xy[0] - bbox[0], xy[1] - bbox[1]), text, font=text_font, fill=fill)


def _truncate(draw: ImageDraw.ImageDraw, text: str, text_font: ImageFont.ImageFont, max_width: int) -> str:
    if max_width <= 0 or _text_width(draw, text, text_font) <= max_width:
        return text
    shortened = text
    while shortened and _text_width(draw, shortened + "...", text_font) > max_width:
        shortened = shortened[:-1]
    return shortened + "..." if shortened else ""


def _contrast_text(color: tuple[int, int, int]) -> tuple[int, int, int]:
    luminance = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
    return (11, 17, 27) if luminance > 150 else (255, 255, 255)


def _single_line_panel(
    image: Image.Image,
    text: str,
    *,
    font_size: int,
    title: bool = False,
) -> Image.Image:
    canvas = image.copy()
    text_font = font(font_size, title)
    scratch = ImageDraw.Draw(canvas)
    height = _line_height(scratch, text_font)
    pad_x, pad_y = 10, 8
    width = min(max(1, canvas.width - 20), _text_width(scratch, text, text_font))
    display = _truncate(scratch, text, text_font, width)
    panel_w = _text_width(scratch, display, text_font) + pad_x * 2
    panel_h = height + pad_y * 2
    canvas = draw_panel(canvas, (10, 10, 10 + panel_w, 10 + panel_h), radius=6)
    draw = ImageDraw.Draw(canvas)
    _draw_text(draw, (10 + pad_x, 10 + pad_y), display, text_font, _TEXT)
    return canvas


@register_renderer("detection")
class DetectionRenderer(Renderer):
    name = "detection"

    def render(
        self,
        image: Image.Image,
        result: Any,
        arrays: dict[str, np.ndarray],
        spec: "ModelSpec",
        prepared: "PreparedInput",
        adapter: Adapter,
    ) -> Image.Image:
        canvas = image.convert("RGB").copy()
        detections = list(getattr(result, "detections", []))
        base = max(canvas.size)
        if not detections:
            return _single_line_panel(canvas, "No detections", font_size=max(12, min(22, base // 45)), title=True)
        label_size = max(12, min(30, base // 42))
        label_font = font(label_size, True)
        line_width = max(1, int(round(base / 480)))
        radius = max(0, int(round(min(canvas.size) / 120)))
        width, height = canvas.size
        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay)
        boxes: list[tuple[int, int, int, int, Any]] = []
        for det in detections:
            x1, y1, x2, y2 = det.box
            left = int(round(min(max(0.0, x1), float(width))))
            top = int(round(min(max(0.0, y1), float(height))))
            right = int(round(min(max(0.0, x2), float(width))))
            bottom = int(round(min(max(0.0, y2), float(height))))
            if right <= left or bottom <= top:
                continue
            color = class_color(int(det.class_id))
            overlay_draw.rounded_rectangle(
                (left, top, right, bottom),
                radius=radius,
                fill=(*color, 26),
                outline=(*color, 255),
                width=line_width,
            )
            boxes.append((left, top, right, bottom, det))
        canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
        draw = ImageDraw.Draw(canvas)
        scratch = ImageDraw.Draw(canvas)
        for left, top, right, bottom, det in boxes:
            color = class_color(int(det.class_id))
            text = f"{det.label} {det.score:.2f}"
            text = _truncate(scratch, text, label_font, max(30, width - 20))
            bbox = scratch.textbbox((0, 0), text, font=label_font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]
            chip_w = text_w + 12
            chip_h = text_h + 8
            chip_x = min(max(2, left), max(2, width - chip_w - 2))
            chip_y = top - chip_h - 4
            if chip_y < 2:
                chip_y = min(height - chip_h - 2, top + 4)
            draw.rounded_rectangle(
                (chip_x, chip_y, chip_x + chip_w, chip_y + chip_h),
                radius=4,
                fill=color,
            )
            _draw_text(
                draw,
                (chip_x + 6, chip_y + 4),
                text,
                label_font,
                _contrast_text(color),
            )
        return canvas


@register_renderer("classification")
class ClassificationRenderer(Renderer):
    name = "classification"

    def render(
        self,
        image: Image.Image,
        result: Any,
        arrays: dict[str, np.ndarray],
        spec: "ModelSpec",
        prepared: "PreparedInput",
        adapter: Adapter,
    ) -> Image.Image:
        canvas = image.convert("RGB").copy()
        base = max(canvas.size)
        title_size = max(14, min(26, base // 42))
        row_size = max(12, min(22, base // 55))
        predictions = list(getattr(result, "predictions", []))[:5]
        if not predictions:
            return _single_line_panel(canvas, "No predictions passed threshold", font_size=title_size, title=True)
        title_font = font(title_size, True)
        row_font = font(row_size, False)
        scratch = ImageDraw.Draw(canvas)
        title = "Top predictions"
        labels = [f"{item.label}" for item in predictions]
        scores = [f"{item.score:.3f}" for item in predictions]
        title_w = _text_width(scratch, title, title_font)
        label_w = max(_text_width(scratch, text, row_font) for text in labels)
        score_w = max(_text_width(scratch, text, row_font) for text in scores)
        content_w = max(label_w, title_w)
        bar_w = max(60, min(180, canvas.width // 6))
        gap, score_gap, pad = 12, 8, 14
        title_h = _line_height(scratch, title_font)
        row_h = _line_height(scratch, row_font)
        row_gap = 8
        panel_w = pad * 2 + content_w + gap + bar_w + score_gap + score_w
        panel_h = pad * 2 + title_h + 10 + len(predictions) * (row_h + row_gap) - row_gap
        x0, y0 = 12, 12
        panel_w = min(panel_w, max(40, canvas.width - x0 * 2))
        canvas = draw_panel(canvas, (x0, y0, x0 + panel_w, y0 + panel_h), radius=12)
        draw = ImageDraw.Draw(canvas)
        _draw_text(draw, (x0 + pad, y0 + pad), title, title_font, _TEXT)
        y = y0 + pad + title_h + 10
        label_x = x0 + pad
        bar_x = label_x + content_w + gap
        score_x = bar_x + bar_w + score_gap
        bar_h = max(6, min(10, row_size - 4))
        for item, label_text, score_text in zip(predictions, labels, scores):
            color = class_color(int(item.class_id))
            label_display = _truncate(scratch, label_text, row_font, max(20, content_w))
            _draw_text(draw, (label_x, y), label_display, row_font, _TEXT)
            bar_y = y + (row_h - bar_h) // 2
            draw.rounded_rectangle(
                (bar_x, bar_y, bar_x + bar_w, bar_y + bar_h),
                radius=max(1, bar_h // 2),
                fill=_TRACK,
            )
            fraction = max(0.0, min(1.0, float(item.score)))
            fill_w = int(round(bar_w * fraction))
            if fill_w > 0:
                draw.rounded_rectangle(
                    (bar_x, bar_y, bar_x + max(1, fill_w), bar_y + bar_h),
                    radius=max(1, bar_h // 2),
                    fill=color,
                )
            _draw_text(draw, (score_x, y), _truncate(scratch, score_text, row_font, max(24, score_w)), row_font, _MUTED)
            y += row_h + row_gap
        return canvas


@register_renderer("depth")
class DepthRenderer(Renderer):
    name = "depth"

    def render(
        self,
        image: Image.Image,
        result: Any,
        arrays: dict[str, np.ndarray],
        spec: "ModelSpec",
        prepared: "PreparedInput",
        adapter: Adapter,
    ) -> Image.Image:
        depth = arrays.get("depth")
        if depth is None:
            raise RenderError("Depth renderer requires the 'depth' array.")
        arr = np.asarray(depth, dtype=np.float32)
        if arr.ndim != 2:
            raise RenderError(f"Depth renderer expects a 2D array, got shape {list(arr.shape)}.")
        colored = colormap(arr, getattr(result, "colormap", "viridis"))
        depth_image = Image.fromarray(colored, mode="RGB").resize(image.size, Image.Resampling.BILINEAR)
        canvas = image.convert("RGB").copy()
        header = max(26, min(48, canvas.height // 14))
        gap = max(2, canvas.width // 240)
        header_font = font(max(12, min(22, header - 12)), True)
        combined = Image.new(
            "RGB",
            (canvas.width * 2 + gap, canvas.height + header),
            (9, 13, 21),
        )
        combined.paste(canvas, (0, header))
        combined.paste(depth_image, (canvas.width + gap, header))
        draw = ImageDraw.Draw(combined)
        pad = 12
        _draw_text(draw, (pad, max(4, (header - _line_height(draw, header_font)) // 2)), "Input", header_font, _TEXT)
        depth_title = f"Depth  {getattr(result, 'minimum', 0):.3f} .. {getattr(result, 'maximum', 0):.3f}"
        _draw_text(
            draw,
            (canvas.width + gap + pad, max(4, (header - _line_height(draw, header_font)) // 2)),
            depth_title,
            header_font,
            _TEXT,
        )
        return combined


@register_renderer("segmentation")
class SegmentationRenderer(Renderer):
    name = "segmentation"

    def render(
        self,
        image: Image.Image,
        result: Any,
        arrays: dict[str, np.ndarray],
        spec: "ModelSpec",
        prepared: "PreparedInput",
        adapter: Adapter,
    ) -> Image.Image:
        class_map = arrays.get("class_map")
        if class_map is None:
            raise RenderError("Segmentation renderer requires the 'class_map' array.")
        arr = np.asarray(class_map)
        if arr.ndim != 2:
            raise RenderError(f"Segmentation renderer expects a 2D class map, got {list(arr.shape)}.")
        if arr.dtype not in (np.uint8, np.uint16, np.int32):
            arr = arr.astype(np.int32)
        try:
            mask_image = Image.fromarray(arr)
        except Exception as exc:
            raise RenderError(f"Cannot convert segmentation class map to an image: {exc}") from exc
        resized = np.asarray(mask_image.resize(image.size, Image.Resampling.NEAREST))
        original = image.convert("RGB").copy()
        base = np.asarray(original, dtype=np.float32)
        overlay = base.copy()
        present = [item for item in getattr(result, "classes", [])]
        for item in present:
            mask = resized == int(item.class_id)
            if np.any(mask):
                overlay[mask] = np.asarray(class_color(int(item.class_id)), dtype=np.float32)
        try:
            alpha = float(adapter.params.get("overlay_alpha", 0.45))
        except (TypeError, ValueError):
            alpha = 0.45
        alpha = max(0.0, min(1.0, alpha))
        blended = np.clip(base * (1.0 - alpha) + overlay * alpha, 0, 255).astype(np.uint8)
        canvas = Image.fromarray(blended, mode="RGB")
        legend = present[:6]
        if legend:
            image_base = max(canvas.size)
            title_size = max(13, min(22, image_base // 48))
            row_size = max(12, min(19, image_base // 62))
            title_font = font(title_size, True)
            row_font = font(row_size, False)
            scratch = ImageDraw.Draw(canvas)
            title = "Segments"
            rows = [(item, f"{item.label}", f"{item.area_fraction * 100:.1f}%") for item in legend]
            title_w = _text_width(scratch, title, title_font)
            label_w = max(_text_width(scratch, label, row_font) for _, label, _ in rows)
            value_w = max(_text_width(scratch, value, row_font) for _, _, value in rows)
            swatch = 12
            gap, pad = 10, 12
            title_h = _line_height(scratch, title_font)
            row_h = _line_height(scratch, row_font)
            row_gap = 7
            panel_w = pad * 2 + swatch + 8 + max(label_w, title_w) + gap + value_w
            panel_w = min(panel_w, max(40, canvas.width - 24))
            panel_h = pad * 2 + title_h + 9 + len(rows) * (row_h + row_gap) - row_gap
            x0, y0 = 12, 12
            canvas = draw_panel(canvas, (x0, y0, x0 + panel_w, y0 + panel_h), radius=12)
            draw = ImageDraw.Draw(canvas)
            _draw_text(draw, (x0 + pad, y0 + pad), title, title_font, _TEXT)
            y = y0 + pad + title_h + 9
            content_w = max(label_w, title_w)
            value_x = x0 + pad + swatch + 8 + content_w + gap
            for item, label, value in rows:
                draw.rounded_rectangle(
                    (x0 + pad, y + max(0, (row_h - swatch) // 2),
                     x0 + pad + swatch, y + max(0, (row_h - swatch) // 2) + swatch),
                    radius=3,
                    fill=class_color(int(item.class_id)),
                )
                _draw_text(
                    draw,
                    (x0 + pad + swatch + 8, y),
                    _truncate(scratch, label, row_font, max(20, content_w)),
                    row_font,
                    _TEXT,
                )
                _draw_text(draw, (value_x, y), value, row_font, _MUTED)
                y += row_h + row_gap
        return canvas


@register_renderer("raw")
class RawRenderer(Renderer):
    name = "raw"

    def render(
        self,
        image: Image.Image,
        result: Any,
        arrays: dict[str, np.ndarray],
        spec: "ModelSpec",
        prepared: "PreparedInput",
        adapter: Adapter,
    ) -> Image.Image:
        canvas = image.convert("RGB").copy()
        outputs = list(getattr(result, "outputs", []))
        if not outputs:
            return _single_line_panel(canvas, "Raw model output", font_size=14, title=True)
        base = max(canvas.size)
        title_size = max(13, min(22, base // 48))
        row_size = max(12, min(18, base // 62))
        title_font = font(title_size, True)
        row_font = font(row_size, False)
        scratch = ImageDraw.Draw(canvas)
        title = "Raw outputs"
        rows = []
        for info in outputs[:8]:
            shape = ", ".join(str(dim) for dim in info.shape)
            rows.append(f"{info.name}: [{shape}] {info.dtype}")
        max_row_width = max(20, canvas.width - 44 - 160)
        rows = [_truncate(scratch, text, row_font, max_row_width) for text in rows]
        title_w = _text_width(scratch, title, title_font)
        row_w = max(_text_width(scratch, text, row_font) for text in rows)
        pad = 12
        title_h = _line_height(scratch, title_font)
        row_h = _line_height(scratch, row_font)
        row_gap = 6
        panel_w = pad * 2 + max(title_w, row_w)
        panel_h = pad * 2 + title_h + 8 + len(rows) * (row_h + row_gap) - row_gap
        x0, y0 = 12, 12
        canvas = draw_panel(canvas, (x0, y0, x0 + panel_w, y0 + panel_h), radius=12)
        draw = ImageDraw.Draw(canvas)
        _draw_text(draw, (x0 + pad, y0 + pad), title, title_font, _TEXT)
        y = y0 + pad + title_h + 8
        for text in rows:
            _draw_text(draw, (x0 + pad, y), text, row_font, _MUTED)
            y += row_h + row_gap
        return canvas
