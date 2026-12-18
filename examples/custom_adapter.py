"""Register a custom embedding adapter/renderer and use it through the library.

This example does not modify the core package. It shows the three things a
downstream vision project usually adds:

1. a result object with ``to_dict()``
2. an Adapter subclass (preprocessing is inherited)
3. a Renderer subclass (optional)

Run it against any model with a single image input, for example the bundled demo:

    python examples/custom_adapter.py demo_models/ovk_classifier.onnx demo_models/sample_scene.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from onnx_vision_kit import (
    Adapter,
    ModelSpec,
    Renderer,
    VisionPipeline,
    register_adapter,
    register_renderer,
)
from onnx_vision_kit.base import pick_output
from onnx_vision_kit.imaging import draw_panel, font


class EmbeddingResult:
    def __init__(self, dimension: int, l2_norm: float, preview: list[float]) -> None:
        self.dimension = dimension
        self.l2_norm = l2_norm
        self.preview = preview

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "l2_norm": round(self.l2_norm, 4),
            "preview": [round(float(value), 4) for value in self.preview],
        }


@register_adapter("embedding")
class EmbeddingAdapter(Adapter):
    """Turn a model output vector into an L2-normalized embedding."""

    renderer = "embedding"
    default_resize = "stretch"
    default_params = {"l2_normalize": True, "preview": 8}

    def postprocess(
        self,
        outputs: dict[str, np.ndarray],
        prepared: Any,
        model: Any,
    ) -> tuple[Any, dict[str, np.ndarray]]:
        name, raw = pick_output(outputs, self.params)
        vector = np.asarray(raw, dtype=np.float32).reshape(-1)
        if vector.size == 0:
            raise ValueError(f"Output '{name}' is empty; cannot build an embedding.")
        norm = float(np.linalg.norm(vector))
        if self.params.get("l2_normalize", True):
            vector = vector / max(norm, 1e-12)
        preview_count = max(1, int(self.params.get("preview", 8)))
        result = EmbeddingResult(
            dimension=int(vector.size),
            l2_norm=norm,
            preview=[float(value) for value in vector[:preview_count]],
        )
        return result, {"embedding": vector}


def _line_height(draw: ImageDraw.ImageDraw, text_font: Any) -> int:
    box = draw.textbbox((0, 0), "Ag", font=text_font)
    return max(1, box[3] - box[1])


def _draw_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, text_font: Any, fill: tuple[int, int, int]) -> None:
    box = draw.textbbox((0, 0), text, font=text_font)
    draw.text((xy[0] - box[0], xy[1] - box[1]), text, font=text_font, fill=fill)


@register_renderer("embedding")
class EmbeddingRenderer(Renderer):
    """Draw a small summary panel with dimension and first values."""

    def render(
        self,
        image: Image.Image,
        result: EmbeddingResult,
        arrays: dict[str, np.ndarray],
        spec: ModelSpec,
        prepared: Any,
        adapter: Adapter,
    ) -> Image.Image:
        canvas = image.convert("RGB").copy()
        base = max(canvas.size)
        title_font = font(max(13, min(22, base // 48)), True)
        row_font = font(max(12, min(18, base // 62)), False)
        scratch = ImageDraw.Draw(canvas)
        title = "Embedding"
        rows = [
            f"dimension: {result.dimension}",
            f"L2 norm: {result.l2_norm:.4f}",
            "preview: " + " ".join(f"{value:.3f}" for value in result.preview),
        ]
        pad = 12
        title_h = _line_height(scratch, title_font)
        row_h = _line_height(scratch, row_font)
        title_w = scratch.textbbox((0, 0), title, font=title_font)[2]
        row_widths = [scratch.textbbox((0, 0), row, font=row_font)[2] for row in rows]
        panel_w = pad * 2 + max([title_w, *row_widths])
        row_gap = 6
        panel_h = pad * 2 + title_h + 8 + len(rows) * (row_h + row_gap) - row_gap
        canvas = draw_panel(canvas, (12, 12, 12 + panel_w, 12 + panel_h), radius=12)
        draw = ImageDraw.Draw(canvas)
        _draw_text(draw, (12 + pad, 12 + pad), title, title_font, (241, 245, 249))
        y = 12 + pad + title_h + 8
        for row in rows:
            _draw_text(draw, (12 + pad, y), row, row_font, (203, 213, 225))
            y += row_h + row_gap
        return canvas


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Path to an ONNX model with one image input.")
    parser.add_argument("image", help="Path to an image.")
    parser.add_argument("-o", "--output", default="embedding_demo.png", help="Where to write the annotated image.")
    parser.add_argument("--size", help="Optional WxH override for models with dynamic spatial dimensions.")
    args = parser.parse_args()

    spec_data: dict[str, Any] = {
        "schema": "ovk.manifest.v1",
        "name": "embedding-example",
        "task": "embedding",
        "description": "Custom adapter registered by examples/custom_adapter.py.",
    }
    if args.size:
        width, height = (int(part) for part in args.size.lower().split("x", 1))
        spec_data["input"] = {"size": [width, height]}
    pipeline = VisionPipeline.from_model(
        args.model,
        spec=ModelSpec.from_dict(spec_data),
        auto_sidecar=False,
    )
    result = pipeline.run(args.image)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    if result.annotated is not None:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        result.annotated.save(target)
        print(f"Saved {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
