# Changelog

All notable changes to this project will be documented here.

## 0.1.0

Initial public foundation release.

### Added

- Declarative model manifests with validation, labels files, sidecar discovery
  and JSON schema.
- ONNX Runtime wrapper with provider auto-selection, CPU fallback, model
  inspection and external-data checks.
- Shared preprocessing: stretch/letterbox/center-crop, `crop_ratio`, NCHW/NHWC,
  RGB/BGR/grayscale, normalization, float16, rank-3/4 image inputs.
- Built-in adapters: `raw`, `classification`, `detection` (YOLOv8/YOLOv5-style
  + end-to-end), `depth`, `segmentation`.
- Built-in renderers producing annotated images for each task.
- Adapter/renderer registries, plugin module loading, `OVK_PLUGINS` and Python
  entry points.
- `VisionPipeline` library API with `with_overrides` for session reuse.
- CLI: `inspect`, `run`, `adapters`, `manifest`, `ui`.
- Local stdlib-only web workbench with model inspection and image runs.
- Output writer for JSON reports, annotated PNG and `.npz` arrays.
- Synthetic demo models and samples (`demo_models/` + generator script).
- Example manifests, custom adapter/renderer script and downstream plugin
  template.
- Automated tests across preprocessing, adapters, ONNX Runtime integration,
  plugins, CLI and web API.
