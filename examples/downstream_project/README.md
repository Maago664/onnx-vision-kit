# Downstream project template

This is a minimal example of using ONNX Vision Kit as a dependency instead of
forking it. It adds an `embedding` adapter through a Python entry point, so the
core package does not need to be modified.

From the repository root (after installing the base package in editable mode):

```bash
pip install -e .
pip install -e examples/downstream_project --no-deps
ovk run demo_models/ovk_classifier.onnx demo_models/sample_scene.png \
  --no-sidecar --task embedding -o embedding_output
ovk adapters
```

`ovk adapters` should list `embedding`. Output arrays are stored in
`embedding_output/*.npz` under the key `embedding`.

To turn this into your own project:

1. Rename the distribution/package (`ovk-embedding-example`, `demo_plugin`).
2. Implement your own `Adapter.postprocess` (and optionally a `Renderer`).
3. Point the `onnx_vision_kit.adapters` entry point at your module.
4. Add your own manifest files, CLI commands or UI around `VisionPipeline`.

The entry point value points at a **module**; importing it runs the
`@register_adapter` decorator. See `docs/extending.md` for the complete guide.
