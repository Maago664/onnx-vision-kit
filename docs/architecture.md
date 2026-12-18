# Architecture

ONNX Vision Kit is deliberately small. The library does the inference and
formatting; the CLI and local web UI are thin clients of the same API.

## Data flow

```text
image path / PIL / numpy
        │  imaging.load_image
        ▼
RGB PIL image ──► Adapter.preprocess ──► PreparedInput(tensor, transform)
                                              │
                                              ▼
                                    OnnxModel.run(feeds)
                                              │
                                              ▼
                                    outputs: dict[str, ndarray]
                                              │
                                              ▼
                              Adapter.postprocess ──► (result, arrays)
                                              │
                         ┌────────────────────┴────────────────────┐
                         ▼                                         ▼
             VisionResult.to_dict()                     Renderer.render()
             (JSON-ready report)                        (annotated PIL image)
```

`PreparedInput` carries the tensor plus the geometry needed to map results
back: original size, input size, layout, resize mode, per-axis scales, padding
and crop offsets. `extra_feeds` lets custom adapters add auxiliary inputs.

## Modules

| Module | Responsibility |
|---|---|
| `onnx_vision_kit/base.py` | `Adapter` / `Renderer` abstract base classes, `pick_output` helper |
| `registry.py` | adapter and renderer registries, decorators, plugin/entry-point discovery |
| `manifest.py` | `InputSpec`, `ModelSpec`, validation, labels loading, sidecar discovery |
| `session.py` | ONNX Runtime wrapper, provider selection/fallback, `TensorInfo`, external-data check |
| `preprocessing.py` | shared image-to-tensor preprocessing and result geometry |
| `adapters/` | built-in raw, classification, detection, depth, segmentation + task heuristic |
| `renderers.py` | built-in annotated-image renderers |
| `imaging.py` | image loading/saving, fonts, colors, panels, colormaps, data URLs |
| `results.py` | typed result dataclasses with JSON-friendly `to_dict()` |
| `pipeline.py` | `VisionPipeline`, `VisionResult`, `inspect_model`, `run_image` |
| `output.py` | writing `.json`, `.annotated.png`, `.npz` artifacts |
| `cli.py` | argparse CLI; batch discovery; output naming; summaries |
| `ui/server.py` + `ui/static/` | stdlib local HTTP server and single-page reference UI |

## Loading sequence

`VisionPipeline.from_model()` does:

1. Resolve the manifest: explicit path → sidecar discovery → default spec.
2. Load plugins: manifest `plugins`, explicit `plugins`, `OVK_PLUGINS`, then
   installed entry points in `onnx_vision_kit.adapters` and
   `onnx_vision_kit.renderers`.
3. Create `OnnxModel`: validate path, check external data files (if `onnx` is
   installed), resolve execution providers, start ONNX Runtime (CPU fallback
   when providers were not pinned).
4. Resolve the task: explicit `spec.task`, else `ovk.task` model metadata, else
   a shape/filename heuristic, else `raw`.
5. Instantiate the adapter class from the registry and the renderer named by
   `Adapter.renderer` (if any).

`VisionPipeline.with_overrides(task=..., params=...)` deep-copies the spec,
re-resolves adapter and renderer, and **shares the loaded ONNX session**. This
is how the web UI and CLI switch tasks/params cheaply.

Plugin registration is module-import side-effect based: a plugin module (or
entry point target) calls `@register_adapter` / `@register_renderer` at import
time. Registering an existing name raises `PluginError` unless
`replace=True` is passed explicitly.

## Results and artifacts

`VisionResult.to_dict()` returns:

```json
{
  "schema": "ovk.result.v1",
  "adapter": "detection",
  "image": { "width": 480, "height": 320 },
  "model": { "name": "...", "path": "...", "providers": ["CPUExecutionProvider"],
             "inputs": [...], "outputs": [...], "metadata": {} },
  "preprocessing": { "input_size": [64, 64], "resize": "letterbox", "...": "..." },
  "result": { "...adapter specific..." },
  "timings_ms": { "preprocess": 1.2, "inference": 4.3, "postprocess": 0.5,
                  "render": 0.8, "total": 7.1 },
  "artifacts": { "json": "...", "annotated": "...", "arrays": "..." }
}
```

`arrays` (numpy) are never embedded in JSON. `output.write_result_files()`
writes `<base>.json`, optionally `<base>.annotated.png` and `<base>.npz`, and
populates `artifacts` relative to the output root.

## CLI and web UI

The CLI constructs one `VisionPipeline`, discovers inputs, runs images in a
loop and writes outputs. Per-image `OVKError`s are collected and reported; the
process exits 1 if any image failed and 2 for configuration/model errors.

The web server wraps the library:

- `ModelStore` restricts access to `.onnx` files inside `--models`.
- Loaded pipelines are cached by model path, mtime, size and sidecar mtime.
- POST `/api/inspect` returns `pipeline.inspect()`.
- POST `/api/run` decodes a base64 data-URL image, optionally applies task,
  params and a restricted manifest override, runs the pipeline and returns the
  annotated image as a data URL plus the JSON report.
- The static frontend is plain HTML/CSS/JS with no external dependencies.

## Design choices

- **Numpy + Pillow + onnxruntime only** at runtime; `onnx` is optional. UI uses
  the standard library. This keeps the core easy to audit and vendor.
- **PIL-first preprocessing** is simple and portable. For very high-throughput
  pipelines, a custom adapter can bypass `prepare_input` and use OpenCV/CUDA
  preprocessing while still returning a `PreparedInput`-like object.
- **No hidden global state** except the registries and the one-time plugin
  discovery. The default registry is process-wide by design; names are
  explicit and duplicate registration fails loudly.
- **MIT license** with a small dependency surface so downstream projects can
  fork or vendor freely.

## Forking checklist

1. Keep `LICENSE` and state modifications if you redistribute.
2. Rename the distribution in `pyproject.toml`, the `ovk` script if desired,
   and the brand strings in `ui/static/`.
3. Add your model adapters under a new package and register them via entry
   points, or replace `adapters/`.
4. Replace `ui/static/` with your own frontend; keep the Python API contract.
5. Decide which input sources to support (image only here; add video/camera in
   your own loop or adapter).
6. Keep tests green as you change task semantics.
