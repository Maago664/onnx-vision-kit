# ONNX Vision Kit

**A small, hackable foundation for building ONNX vision applications.**

[中文说明](README.zh-CN.md) · [扩展指南](docs/extending.md) · [架构](docs/architecture.md) · [Manifest 参考](docs/manifests.md) · [适配器参考](docs/adapters.md) · [模型接入指南](docs/models.md)

ONNX Vision Kit (OVK) is not a locked-down app. It is a compact Python codebase
that gives you a working ONNX Runtime vision pipeline, then gets out of the way
when you want to build your own thing.

Bring a model, choose an adapter, get structured JSON and annotated images from
the CLI, a local web UI or the Python API. When your task does not fit, register
an adapter/renderer, install a plugin package, or fork the repository and make
it yours.

## Why this project exists

- **Fork-friendly by design.** Small modules, explicit contracts, no hidden
  service layer. The CLI and web UI are just clients of the same pipeline API.
- **Model-agnostic, not magic.** ONNX describes a computation graph, not image
  semantics. OVK pairs a generic runner with clear task adapters and manifests.
- **Local-first and offline by default.** The web UI uses only the Python
  standard library, has no CDN dependencies and serves only models inside the
  configured directory.
- **Built for extension.** Adapters, renderers and manifests are registries, not
  hard-coded branches. See [docs/extending.md](docs/extending.md).

## Features

- Inspect ONNX inputs/outputs, opset/IR metadata, external-data files and
  runtime execution providers.
- Run image inference with automatic provider selection (CUDA, ROCm, DirectML,
  CoreML, CPU) and a safe CPU fallback.
- Built-in adapters: `raw`, `classification`, `detection`, `depth`,
  `segmentation`.
- Manifest sidecars for labels, preprocessing, task hints and adapter params.
- Structured JSON reports plus optional `.npz` arrays and annotated PNGs.
- CLI (`ovk inspect`, `run`, `adapters`, `manifest`, `ui`) and a local browser
  workbench.
- Plugin system: decorators, manifest `plugins`, `OVK_PLUGINS`, or Python
  entry points.
- 50+ automated tests covering preprocessing, adapters, ONNX Runtime integration,
  CLI and web API, driven by tiny synthetic models.

## Install

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -e .          # runtime
pip install -e ".[dev]"   # runtime + pytest + onnx (for metadata/graph checks)
```

The default runtime dependency is `onnxruntime` (CPU). For accelerated
execution install a matching build of `onnxruntime-gpu` (NVIDIA) or
`onnxruntime-directml` (Windows) instead. `ovk adapters` and
`ovk inspect model.onnx` show which providers are actually available.

`onnx` is optional at runtime. Install it for opset/producer details in
`ovk inspect` and for regenerating the demo models:

```bash
pip install -e ".[onnx]"
```

## Quickstart

| Demo input | Classifier output |
| --- | --- |
| ![Red sample](demo_models/sample_red.png) | ![The demo classifier ranks red first with a score of 0.850](docs/assets/ui-result.png) |

The repository ships with tiny synthetic demo models and images:

```bash
ovk inspect demo_models/ovk_classifier.onnx
ovk run demo_models/ovk_classifier.onnx demo_models/sample_red.png
ovk run demo_models/ovk_detector.onnx demo_models/sample_scene.png
ovk ui --models demo_models --open
```

Default outputs go to `ovk_output/`: a `.json` report, an `.annotated.png`,
optional `.npz` arrays, and `run.json` summarizing the batch.

Python API:

```python
from onnx_vision_kit import VisionPipeline, run_image

# Auto-loads a sidecar manifest (yolov8n.ovk.json or yolov8n.json next to the model)
pipeline = VisionPipeline.from_model("models/yolov8n.onnx")

result = pipeline.run("photo.jpg")
print(result.result.to_dict())

report = result.to_dict()          # JSON-ready; arrays are excluded
result.annotated.save("out.png")   # annotated PIL image

# Reuse the same ONNX session with different task/params
as_raw = pipeline.with_overrides(task="raw")

# One-liner for a single image
result = run_image("models/yolov8n.onnx", "photo.jpg")
```

## Bring your own model

1. Inspect the graph:

   ```bash
   ovk inspect path/to/model.onnx
   ```

2. Pick an adapter. Without a manifest, OVK uses the task in metadata
   (`ovk.task`), then a conservative output-shape heuristic, then `raw`.
   For anything non-trivial, be explicit.

3. Write a manifest. Generate a starter and edit it:

   ```bash
   ovk manifest detection -o models/my-yolo.json
   ```

   Or copy one from [examples/manifests](examples/manifests/). Rename it to
   match the model (`my-yolo.onnx` ↔ `my-yolo.ovk.json`, or `my-yolo.json`) and
   it loads automatically; otherwise pass `--manifest`.

4. Run:

   ```bash
   ovk run models/my-yolo.onnx image.jpg
   ```

Exact field semantics live in [docs/manifests.md](docs/manifests.md); common
export recipes and output layouts live in [docs/models.md](docs/models.md).

## Built-in adapters

| Adapter | Default resize | Result | Renderer |
|---|---|---|---|
| `raw` | stretch | Every output: name, shape, dtype, min/max/mean + arrays | `raw` |
| `classification` | center crop | Top-k class ids, labels, scores | `classification` |
| `detection` | letterbox | Boxes, scores, class ids/labels, NMS | `detection` |
| `depth` | stretch | Normalized depth map, min/max/mean stats | `depth` |
| `segmentation` | stretch | Class map (multi-class) or binary mask | `segmentation` |

Detection supports common YOLOv8/YOLO11-style `(1, 4+nc, N)` / `(N, 4+nc)`
outputs, YOLOv5-style `(1, N, 5+nc)` outputs, and NMS-free end-to-end
`(N, 6)` rows (`x1, y1, x2, y2, score, class_id`). Full parameter tables and
shape handling are in [docs/adapters.md](docs/adapters.md).

## Use it as the base for your own project

There are three increasingly capable ways to build on OVK:

| Level | What you change | No code? | Where to start |
|---|---|---|---|
| 1. Manifest only | Task, input preprocessing, labels, params | Yes | [docs/manifests.md](docs/manifests.md) |
| 2. Plugin package | Add adapters/renderers, depend on `onnx-vision-kit` | A little Python | [examples/downstream_project](examples/downstream_project) |
| 3. Fork / embed | Replace UI, CLI, input sources, packaging, domain logic | Yes, it is your codebase | [docs/extending.md](docs/extending.md) |

Extension points:

- **Adapters** (`Adapter`): preprocessing + postprocessing for a model family.
  Register with `@register_adapter("name")`.
- **Renderers** (`Renderer`): draw results onto PIL images. Register with
  `@register_renderer("name")`.
- **Plugins**: modules listed in a manifest's `plugins`, the `OVK_PLUGINS`
  environment variable, `--plugin`, or Python entry points in
  `onnx_vision_kit.adapters` / `onnx_vision_kit.renderers`.
- **Pipeline**: `VisionPipeline.run()` / `with_overrides()` are the public
  library surface that the CLI and web UI use internally.

See [examples/custom_adapter.py](examples/custom_adapter.py) for a complete
embedding adapter/renderer example, and [docs/extending.md](docs/extending.md)
for how to turn the foundation into a camera app, a video scanner, a batch
service or a packaged desktop tool.

## CLI reference

```text
ovk inspect MODEL [--json] [--provider NAME]... [--no-onnx]
ovk run MODEL INPUT... [-o DIR] [--manifest FILE] [--task NAME]
        [--param KEY=VALUE]... [--conf F] [--iou F] [--top-k N]
        [--labels FILE] [--plugin MODULE]... [--provider NAME]...
        [--no-render] [--no-arrays] [--json]
ovk adapters [--json]
ovk manifest TASK [-o FILE] [--name NAME]
ovk ui [--models DIR] [--host HOST] [--port PORT] [--open]
```

Notes:

- `--provider` accepts aliases (`cpu`, `cuda`, `dml`, `directml`, `coreml`,
  `tensorrt`, `rocm`) or full ONNX Runtime provider names.
- For directory inputs OVK preserves the directory structure under the output
  directory. Multiple input arguments are prefixed with an index to avoid stem
  collisions.
- Per-image errors do not stop a batch; the exit code is `1` if any input failed.

## Web UI notes

`ovk ui --models DIR` starts a local server (default `http://127.0.0.1:7860`).
It lists `.onnx` files under `DIR`, inspects the selected model, and accepts
uploaded images. The UI is a reference client: copy it, restyle it or replace
it with your own frontend against the Python API.

Security posture: local paths are restricted to `--models`, request size is
limited, the UI refuses `labels_file` and `plugins` inside browser-submitted
manifest overrides, and the default bind address is loopback. Install plugins
as normal Python packages (entry points) before starting the server. Do not
bind to `0.0.0.0` on an untrusted network.

## Design limits (by choice, not bugs)

- OVK is model-agnostic, not literally compatible with every ONNX graph.
  Unsupported ops or custom operators are limited by your ONNX Runtime build.
- Built-in image adapters expect **one image input** and batch size 1. Models
  with auxiliary inputs (tokens, sizes, text) need a custom adapter.
- Built-in task auto-detection is heuristic; set `task` in a manifest when the
  answer matters.
- Preprocessing must match how the model was trained/exported. OVK does not
  guess normalization from the graph.
- External weight files (`.onnx.data` / external data) must stay next to the
  `.onnx` file.
- Model weights carry their own licenses. The MIT license of this codebase
  does not grant rights to redistribute third-party models.

## Development

```bash
pip install -e ".[dev]"
pytest
python scripts/make_demo_models.py --out demo_models   # needs onnx + Pillow
```

The test suite builds tiny ONNX models on the fly and runs the real CPU
execution provider, so it does not require model downloads. See
[CONTRIBUTING.md](CONTRIBUTING.md) for conventions and the adapter checklist.

## Roadmap

- [ ] Video, camera and webcam input sources (likely as optional extras / examples)
- [ ] More adapters: OBB, keypoints/pose, embeddings, OCR-style pipelines
- [ ] Batch inference and model warm-up options
- [ ] Optional ONNX graph preprocessing / metadata capture helper
- [ ] Packaged desktop builds and a PyPI release
- [ ] More example downstream projects (service, CLI tool, plugin package)

## License

MIT. See [LICENSE](LICENSE). You can fork it, rename it, embed it, ship it and
adapt it to your own vision project; keeping the license notice is enough.
