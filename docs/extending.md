# Extending ONNX Vision Kit

OVK is meant to be the starting point of your project, not the end product.
This guide covers the three extension levels and the contracts behind them.

## 1. Manifest-only (no code)

If your model maps to a built-in adapter (`raw`, `classification`,
`detection`, `depth`, `segmentation`), write a manifest and run it from the
CLI, web UI or API. See [manifests.md](manifests.md) and
[adapters.md](adapters.md).

## 2. Add adapters/renderers (small amount of code)

### A custom adapter

Subclass `Adapter` and implement `postprocess`. The default `preprocess`
delegates to `preprocessing.prepare_input` using the adapter's
`default_resize`.

```python
from dataclasses import dataclass, field
from typing import Any
import numpy as np
from onnx_vision_kit import Adapter, register_adapter

@dataclass
class BoxCountResult:
    count: int
    scores: list[float] = field(default_factory=list)
    def to_dict(self) -> dict[str, Any]:
        return {"count": self.count, "scores": self.scores}

@register_adapter("box-count")
class BoxCountAdapter(Adapter):
    """Example custom task."""
    renderer = None
    default_resize = "letterbox"
    default_params = {"threshold": 0.5}

    def postprocess(self, outputs, prepared, model):
        arr = np.asarray(next(iter(outputs.values())))
        score = float(arr.max())
        return BoxCountResult(1 if score >= self.params["threshold"] else 0, [score]), {}
```

Notes:

- `postprocess` returns `(result, arrays)`. The result object needs
  `to_dict()`; arrays are saved as `.npz` (and returned in
  `VisionResult.arrays`).
- `self.spec` is the resolved `ModelSpec` (labels, input config, params).
- `prepared` is a `PreparedInput`; use `prepared.to_original_boxes(...)` for
  pixel-accurate mapping.
- `params` are merged from `default_params` and `spec.params`.

### Using the module

Put the code in a module inside your project and reference it from a manifest:

```json
{
  "task": "box-count",
  "plugins": ["my_project.adapters"],
  "params": { "threshold": 0.6 }
}
```

or from the CLI:

```bash
ovk run model.onnx image.jpg --plugin my_project.adapters --task box-count
```

or via environment variable:

```bash
OVK_PLUGINS=my_project.adapters ovk run model.onnx image.jpg --task box-count
```

### Publishing a plugin package (entry points)

This is the clean way for downstream projects. In your package's
`pyproject.toml`:

```toml
[project]
name = "my-vision-plugin"
dependencies = ["onnx-vision-kit"]

[project.entry-points."onnx_vision_kit.adapters"]
my-task = "my_vision_plugin.adapters"

[project.entry-points."onnx_vision_kit.renderers"]
my-renderer = "my_vision_plugin.renderers"
```

The entry-point value must point at a **module** (importing it executes the
registration decorators) or a zero-argument callable. Installed packages are
discovered automatically whenever a pipeline is created.
See [`examples/downstream_project/`](../examples/downstream_project/) for a
complete minimal package. It can be installed with:

```bash
pip install -e .
pip install -e examples/downstream_project --no-deps
ovk run demo_models/ovk_classifier.onnx demo_models/sample_scene.png \
  --no-sidecar --task embedding -o embedding_output
```

### Custom preprocessing and extra model inputs

Override `preprocess(self, image, model)`. For models with auxiliary inputs
(scales, masks, token ids, …), call the shared image preprocessing with
`allow_extra_inputs=True` and fill `prepared.extra_feeds`:

```python
from onnx_vision_kit.preprocessing import prepare_input

class TwoInputAdapter(Adapter):
    renderer = None

    def preprocess(self, image, model):
        prepared = prepare_input(
            image, model, self.spec,
            default_resize=self.default_resize,
            allow_extra_inputs=True,
        )
        prepared.extra_feeds["scale"] = np.array([[2.0]], dtype=np.float32)
        return prepared

    def postprocess(self, outputs, prepared, model):
        ...
```

Set `input.name` in the manifest to the image input tensor name. For fully
custom feed construction, build and return your own `PreparedInput` (all fields
are plain Python/numpy values) or copy one and replace `tensor`/`extra_feeds`.

### Custom renderers

Register a renderer and set `renderer = "name"` on your adapter:

```python
from onnx_vision_kit import Renderer, register_renderer

@register_renderer("box-count")
class BoxCountRenderer(Renderer):
    def render(self, image, result, arrays, spec, prepared, adapter):
        # image: PIL RGB; return a new PIL image
        ...
```

Renderers can read `spec.params` / `adapter.params` for style options. Return
`image.copy()` for a no-op. Set `renderer = None` to skip rendering entirely;
`VisionPipeline.run(render=False)` also skips it.

## 3. Embed or fork for your own application

### Embed as a library

Use `VisionPipeline` as the engine and build your own UI/CLI/service:

```python
from onnx_vision_kit import VisionPipeline

pipeline = VisionPipeline.from_model("models/detector.onnx")
for frame_path in frame_paths:
    result = pipeline.run(frame_path, render=False)
    detections = result.result.to_dict()["detections"]
    ...
```

For video/camera/screen input, open the source with your preferred library
(OpenCV, `mss`, a capture SDK…), convert each frame to a PIL RGB image or a
uint8 HxWx3 numpy array, and call `pipeline.run(frame)`. No core change is
needed. To add batching, run several frames in your own loop or add a batch
adapter; the shared ONNX session is thread-safe for `run()` in ONNX Runtime.

### Fork the repository

Typical forks:

- **New UI/product**: replace `onnx_vision_kit/ui/static/` and/or `ui/server.py`.
- **Different input sources**: keep `VisionPipeline`, wrap it in a worker or
  capture application; remove CLI commands you do not need.
- **Domain-specific task catalog**: add your adapters to `adapters/`, manifests
  to `examples/`, and tests to `tests/`.
- **Different runtime**: `OnnxModel` isolates ONNX Runtime; replace or wrap it
  with a C#/Rust/other backend as long as the pipeline contract holds.

Keep `LICENSE` (MIT) and note modifications; you do not need permission.

### Recommended downstream layout

```text
my-vision-app/
├── pyproject.toml            # depends on onnx-vision-kit
├── my_vision_app/
│   ├── adapters.py           # @register_adapter classes
│   ├── renderers.py
│   ├── pipeline.py           # your orchestration around VisionPipeline
│   └── ui/                   # your frontend or wrappers
├── models/                   # your manifests + model files (not committed)
├── tests/
└── README.md
```

If you publish your own package and want users to install `ovk` separately,
declare the entry points; if OVK should be invisible to your users, depend on
it and expose your own CLI/GUI.

## Testing your extension

Build a tiny ONNX model in your tests (see `tests/helpers.py` for patterns:
`Constant` nodes are enough to test postprocessing; a compute graph avoids
mocking ONNX Runtime entirely). Run with the CPU provider:

```python
pipeline = VisionPipeline.from_model(
    model_path, spec=spec, providers=["CPUExecutionProvider"], auto_sidecar=False
)
result = pipeline.run(image_tensor)
```

Check both `result.result.to_dict()` and `result.arrays`.

## Extension contracts at a glance

| Contract | Must provide |
|---|---|
| Result object | `to_dict() -> dict` (JSON-serializable) |
| `Adapter` | `postprocess(outputs, prepared, model) -> (result, arrays)` |
| `Adapter.preprocess` | optional; default uses `prepare_input` |
| `Renderer` | `render(image, result, arrays, spec, prepared, adapter) -> PIL.Image` |
| Plugin module | side-effect registration via decorators, or a zero-arg callable entry point |
| Manifest `task` | matches the registered adapter name |
