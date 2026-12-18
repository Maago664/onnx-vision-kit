"""Command line interface for ONNX Vision Kit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from ._version import __version__
from .errors import InputError, ManifestError, OVKError
from .imaging import IMAGE_EXTENSIONS
from .manifest import InputSpec, ModelSpec, find_sidecar_manifest
from .output import write_result_files
from .pipeline import VisionPipeline, inspect_model
from .registry import adapters, discover_plugins, ensure_builtins, renderers
from .session import available_providers


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{size} B"


def _format_shape(shape: Sequence[Any]) -> str:
    return "[" + ", ".join(str(dim) for dim in shape) + "]"


def _read_labels(path: str | Path) -> list[str]:
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        raise InputError(f"Labels file not found: {file_path}")
    try:
        lines = file_path.read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        raise InputError(f"Cannot read labels file {file_path}: {exc}") from exc
    labels = [line.strip() for line in lines if line.strip()]
    if not labels:
        raise InputError(f"Labels file is empty: {file_path}")
    return labels


def _parse_param(text: str) -> tuple[str, Any]:
    if "=" not in text:
        raise InputError(f"--param expects KEY=VALUE, got '{text}'.")
    key, raw = text.split("=", 1)
    key = key.strip()
    if not key:
        raise InputError(f"--param has an empty key: '{text}'.")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    return key, value


def _collect_jobs(inputs: Sequence[str]) -> list[tuple[Path, Path]]:
    """Return (image_path, output-relative-base-key) pairs."""

    jobs: list[tuple[Path, Path]] = []
    multiple = len(inputs) > 1
    for index, raw in enumerate(inputs):
        path = Path(raw).expanduser()
        if not path.exists():
            raise InputError(f"Input not found: {path}")
        prefix = Path(f"{index + 1:02d}_{path.stem if path.is_file() else path.name}") if multiple else None
        if path.is_dir():
            files = sorted(
                item
                for item in path.rglob("*")
                if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not files:
                raise InputError(f"No supported images found in directory: {path}")
            for item in files:
                rel = item.relative_to(path).with_suffix("")
                key = prefix / rel if prefix is not None else rel
                jobs.append((item, key))
        else:
            key = prefix if prefix is not None else Path(path.stem)
            jobs.append((path, key))
    return jobs


def _resolve_run_spec(args: argparse.Namespace) -> ModelSpec:
    if args.manifest:
        spec = ModelSpec.from_file(args.manifest)
    elif not args.no_sidecar:
        sidecar = find_sidecar_manifest(args.model)
        spec = ModelSpec.from_file(sidecar) if sidecar is not None else ModelSpec()
    else:
        spec = ModelSpec()
    if args.task:
        spec.task = args.task
    for item in args.param or []:
        key, value = _parse_param(item)
        spec.params[key] = value
    if args.labels:
        spec.labels = _read_labels(args.labels)
        spec.labels_file = None
    if args.conf is not None:
        spec.params["confidence"] = args.conf
    if args.iou is not None:
        spec.params["iou"] = args.iou
    if args.top_k is not None:
        spec.params["top_k"] = args.top_k
    return spec


def _summarize_result(result: Any) -> str:
    data = result.to_dict()
    if "detections" in data:
        return f"{data.get('count', len(data['detections']))} detection(s)"
    if "predictions" in data:
        predictions = data["predictions"]
        if not predictions:
            return "no predictions"
        top = predictions[0]
        return f"{top['label']} ({top['score']:.3f})"
    if "minimum" in data and "maximum" in data:
        return f"range {data['minimum']:.3f} .. {data['maximum']:.3f}"
    if "classes" in data and isinstance(data.get("classes"), list):
        return f"{len(data['classes'])} class(es) present"
    if "outputs" in data:
        return f"{len(data['outputs'])} raw output(s)"
    return "done"


def _cmd_inspect(args: argparse.Namespace) -> int:
    data = inspect_model(
        args.model,
        providers=args.provider,
        include_onnx=not args.no_onnx,
    )
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    print(f"Model:      {data['path']} ({_format_bytes(data['size_bytes'])})")
    print(f"Providers:  {', '.join(data['providers'])}")
    available = ", ".join(data["available_providers"])
    print(f"Available:  {available}")
    print(f"Auto task:  {data['auto_task']}")
    print("Inputs:")
    for item in data["inputs"]:
        print(f"  - {item['name']}: {_format_shape(item['shape'])} {item['type']}")
    print("Outputs:")
    for item in data["outputs"]:
        print(f"  - {item['name']}: {_format_shape(item['shape'])} {item['type']}")
    if data.get("metadata"):
        print("Metadata:")
        for key, value in data["metadata"].items():
            print(f"  - {key}: {value}")
    onnx_info = data.get("onnx")
    if onnx_info:
        if onnx_info.get("available"):
            opsets = ", ".join(
                f"{item['domain']} {item['version']}" for item in onnx_info.get("opsets", [])
            )
            print(
                f"ONNX:       IR {onnx_info.get('ir_version')}, opset {opsets or 'unknown'}, "
                f"{onnx_info.get('node_count')} node(s), producer {onnx_info.get('producer_name') or 'unknown'}"
            )
        else:
            print(f"ONNX info:  unavailable ({onnx_info.get('error')})")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    jobs = _collect_jobs(args.inputs)
    spec = _resolve_run_spec(args)
    pipeline = VisionPipeline.from_model(
        args.model,
        spec=spec,
        providers=args.provider,
        plugins=args.plugin,
        auto_sidecar=False,
    )
    output_dir = Path(args.output).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    summary_rows: list[dict[str, Any]] = []
    for image_path, key in jobs:
        try:
            result = pipeline.run(image_path, render=not args.no_render)
            artifacts = write_result_files(
                result,
                output_dir / key,
                output_root=output_dir,
                save_arrays=not args.no_arrays,
                save_annotated=not args.no_render,
            )
        except OVKError as exc:
            message = str(exc)
            errors.append({"input": str(image_path), "error": message})
            summary_rows.append({"input": str(image_path), "ok": False, "error": message})
            print(f"error: {image_path}: {message}", file=sys.stderr)
            continue
        report = result.to_dict()
        reports.append(report)
        summary_rows.append({"input": str(image_path), "ok": True, "artifacts": artifacts})
        if not args.json:
            ms = report.get("timings_ms", {}).get("total", 0.0)
            print(
                f"ok  {image_path}  {result.adapter}: {_summarize_result(result.result)}  "
                f"({ms:.1f} ms) -> {artifacts.get('json', '')}"
            )
    summary = {
        "schema": "ovk.run.v1",
        "model": str(Path(args.model).resolve()),
        "results": summary_rows,
        "errors": errors,
    }
    (output_dir / "run.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if args.json:
        print(json.dumps(reports, ensure_ascii=False, indent=2))
    elif len(jobs) > 1:
        print(
            f"Done: {len(reports)} ok, {len(errors)} failed. Output: {output_dir}"
        )
    return 1 if errors else 0


def _cmd_adapters(args: argparse.Namespace) -> int:
    discover_plugins([])
    data = {
        "adapters": [
            {
                "name": name,
                "renderer": getattr(cls, "renderer", None),
                "default_resize": getattr(cls, "default_resize", None),
                "default_params": dict(getattr(cls, "default_params", {}) or {}),
                "description": (cls.__doc__ or "").strip().splitlines()[0] if (cls.__doc__ or "").strip() else "",
            }
            for name, cls in adapters.items()
        ],
        "renderers": renderers.names(),
        "available_providers": available_providers(),
    }
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    print("Adapters:")
    for item in data["adapters"]:
        print(f"  {item['name']:<15} renderer={item['renderer']}  resize={item['default_resize']}")
        if item["description"]:
            print(f"    {item['description']}")
        print(f"    params: {json.dumps(item['default_params'], ensure_ascii=False)}")
    print(f"Renderers: {', '.join(data['renderers'])}")
    print(f"Available ONNX Runtime providers: {', '.join(data['available_providers']) or '(none)'}")
    return 0


_TEMPLATE_DEFAULTS: dict[str, dict[str, Any]] = {
    "detection": {
        "description": "YOLO-style detector. Update input.size, labels/labels_file and params for your export.",
        "input": {"size": [640, 640], "resize": "letterbox", "layout": "nchw", "color": "rgb", "scale": 1 / 255},
    },
    "classification": {
        "description": "Image classifier. Adjust normalization/size to match training preprocessing and add labels.",
        "input": {
            "size": [224, 224],
            "resize": "center_crop",
            "interpolation": "bicubic",
            "crop_ratio": 256 / 224,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
    },
    "depth": {
        "description": "Monocular depth model. Adjust normalization/size to match training preprocessing.",
        "input": {
            "size": [518, 518],
            "resize": "stretch",
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
    },
    "segmentation": {
        "description": "Semantic segmentation model. Set labels to match class channels; binary uses one channel.",
        "input": {"size": [512, 512], "resize": "stretch"},
    },
    "raw": {
        "description": "Run any image-in/model-out ONNX graph and inspect its raw outputs.",
        "input": {"size": [224, 224], "resize": "stretch"},
    },
}


def _cmd_manifest(args: argparse.Namespace) -> int:
    discover_plugins([])
    adapter_cls = adapters.get(args.task)
    defaults = _TEMPLATE_DEFAULTS.get(args.task, {"description": "Manifest template.", "input": {}})
    input_data = {"layout": "nchw", "color": "rgb", "scale": 1 / 255}
    input_data.update(defaults.get("input", {}))
    data: dict[str, Any] = {
        "schema": "ovk.manifest.v1",
        "name": args.name or "my-model",
        "description": defaults.get("description", ""),
        "task": args.task,
        "input": input_data,
        "params": dict(getattr(adapter_cls, "default_params", {}) or {}),
    }
    # Validate through the same path users will use.
    spec = ModelSpec.from_dict(data)
    text = json.dumps(spec.to_dict(), ensure_ascii=False, indent=2) + "\n"
    if args.output:
        output = Path(args.output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        print(f"Wrote {output}")
    else:
        print(text, end="")
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    from .ui.server import run_ui

    try:
        run_ui(args.models, host=args.host, port=args.port, open_browser=args.open)
    except OSError as exc:
        raise InputError(f"Cannot start the web UI on {args.host}:{args.port}: {exc}") from exc
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ovk",
        description="ONNX Vision Kit: model-agnostic ONNX vision inference and a hackable app foundation.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="Inspect an ONNX model's inputs/outputs.")
    inspect_parser.add_argument("model", help="Path to a .onnx model.")
    inspect_parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    inspect_parser.add_argument("--provider", action="append", default=None, help="Execution provider (repeatable).")
    inspect_parser.add_argument("--no-onnx", action="store_true", help="Skip optional onnx graph metadata.")
    inspect_parser.set_defaults(func=_cmd_inspect)

    run_parser = subparsers.add_parser("run", help="Run inference on images or directories.")
    run_parser.add_argument("model", help="Path to a .onnx model.")
    run_parser.add_argument("inputs", nargs="+", help="Image files or directories.")
    run_parser.add_argument("-o", "--output", default="ovk_output", help="Output directory (default: ovk_output).")
    run_parser.add_argument("--manifest", help="Manifest JSON (default: auto-detect a sidecar).")
    run_parser.add_argument("--no-sidecar", action="store_true", help="Do not auto-load a sidecar manifest.")
    run_parser.add_argument("--task", help="Override the adapter/task name (e.g. detection, raw).")
    run_parser.add_argument("--labels", help="Labels file overriding manifest labels.")
    run_parser.add_argument("--param", action="append", default=[], metavar="KEY=VALUE", help="Override an adapter param (JSON value).")
    run_parser.add_argument("--conf", type=float, help="Detection confidence threshold (same as --param confidence=...).")
    run_parser.add_argument("--iou", type=float, help="Detection NMS IoU threshold.")
    run_parser.add_argument("--top-k", type=int, help="Classification top-k.")
    run_parser.add_argument("--plugin", action="append", default=[], help="Plugin module to import before resolving the adapter.")
    run_parser.add_argument("--provider", action="append", default=None, help="Execution provider (repeatable).")
    run_parser.add_argument("--no-render", action="store_true", help="Skip annotated image rendering.")
    run_parser.add_argument("--no-arrays", action="store_true", help="Do not save .npz arrays.")
    run_parser.add_argument("--json", action="store_true", help="Print result reports as JSON to stdout.")
    run_parser.set_defaults(func=_cmd_run)

    adapters_parser = subparsers.add_parser("adapters", help="List built-in adapters, renderers and providers.")
    adapters_parser.add_argument("--json", action="store_true")
    adapters_parser.set_defaults(func=_cmd_adapters)

    manifest_parser = subparsers.add_parser("manifest", help="Generate a starter manifest for a task.")
    manifest_parser.add_argument("task", help="Adapter name (detection, classification, depth, segmentation, raw).")
    manifest_parser.add_argument("-o", "--output", help="Write to a file instead of stdout.")
    manifest_parser.add_argument("--name", help="Model name to put in the manifest.")
    manifest_parser.set_defaults(func=_cmd_manifest)

    ui_parser = subparsers.add_parser("ui", help="Launch the local web UI.")
    ui_parser.add_argument("--models", default="models", help="Directory containing .onnx models (default: models).")
    ui_parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    ui_parser.add_argument("--port", type=int, default=7860, help="Port (default: 7860).")
    ui_parser.add_argument("--open", action="store_true", help="Open the UI in the default browser.")
    ui_parser.set_defaults(func=_cmd_ui)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    ensure_builtins()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except OVKError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
