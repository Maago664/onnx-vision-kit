# Contributing to ONNX Vision Kit

Thanks for considering a contribution! OVK is a general-purpose ONNX vision
toolkit and a foundation for downstream projects. Bug fixes, new adapters,
renderers, documentation, examples and tests are all welcome.

## Scope

OVK is intentionally a general vision toolkit. Contributions that add game
automation, aim assistance, input-injection hardware/SDK integration or
anti-cheat evasion are **out of scope** and will not be merged.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

Useful checks:

```bash
pytest -q
python -m compileall -q onnx_vision_kit
```

The test suite creates tiny ONNX models on the fly; do not commit large model
weights. If you add tests for a new adapter, add a small synthetic model helper
or a `Constant` node model to `tests/helpers.py` instead of downloading files.
Optional `onnx` is included in the dev extra.

## Adding a built-in adapter

1. Add `onnx_vision_kit/adapters/<name>.py` with `@register_adapter("<name>")`
   and a class docstring (the first line is shown by `ovk adapters`).
2. Implement `postprocess` returning `(result, arrays)`. Put dataclasses with
   `to_dict()` in `onnx_vision_kit/results.py` if the result is broadly useful.
3. Set `default_resize`, `renderer` and `default_params`.
4. Add a renderer in `renderers.py` (or set `renderer = None`).
5. Import the module from `adapters/__init__.py`.
6. Update `adapters/heuristics.py` only for clear, low-risk shapes.
7. Document params in `docs/adapters.md`; add tests in `tests/test_adapters.py`
   and an end-to-end test in `tests/test_pipeline.py`.
8. Update `ovk manifest <name>` template defaults in `cli.py` if helpful.

Adapter/renderer APIs are the public extension surface: avoid breaking
signatures (`postprocess(outputs, prepared, model)`,
`render(image, result, arrays, spec, prepared, adapter)`). Add new behavior via
params or new base-class methods.

## Adding a plugin

Downstream plugins do not need to change the core. See
[docs/extending.md](docs/extending.md) and
[`examples/downstream_project`](examples/downstream_project). For ecosystem
plugins, prefer the `onnx_vision_kit.adapters` / `onnx_vision_kit.renderers`
entry points and register with unique names.

## Documentation

- Keep README examples runnable with the bundled demo models.
- Update both `README.md` and `README.zh-CN.md` when user-facing commands
  change.
- Keep `docs/manifest.schema.json` in sync with `manifest.py` when adding input
  fields.
- Be explicit about limits; "model-agnostic" does not mean "supports every
  graph out of the box".

## Pull requests

- Include a short description, what changed and how you tested it.
- Keep changes focused; one feature/fix per PR.
- Run `pytest` before opening a PR.
- New features should include tests and docs.
- No secrets, private model weights, or model files you do not have rights to
  distribute.

## Code style

- Python 3.10+, `from __future__ import annotations`, type hints on public
  APIs, dataclasses for results and specs.
- Standard library + declared dependencies only in the core. Keep the web UI
  dependency-free (stdlib HTTP server, plain HTML/CSS/JS).
- Raise `OVKError` subclasses from `onnx_vision_kit.errors` for user-facing
  failures with actionable messages.
- Prefer small functions and explicit error messages over silent fallbacks.

## Reporting bugs

Please include:

- OVK version (`ovk --version` / `python -c "import onnx_vision_kit; print(onnx_vision_kit.__version__)"`)
- Python, OS and ONNX Runtime versions
- output of `ovk adapters` and `ovk inspect MODEL --json` (redact local paths if
  you like)
- minimal manifest and command/API call
- the error message or unexpected JSON report

Never attach private or access-restricted model files to a public issue.
