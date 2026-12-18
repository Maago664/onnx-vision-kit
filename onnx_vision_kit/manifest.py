"""Declarative model manifests.

An optional JSON sidecar file tells ONNX Vision Kit how to talk to a model:
task, labels, input preprocessing and adapter parameters. Everything has
usable defaults, so a manifest is only required when a model needs hints.
"""

from __future__ import annotations

import difflib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .errors import ManifestError

MANIFEST_SCHEMA = "ovk.manifest.v1"

_TOP_LEVEL_KEYS = {
    "schema",
    "name",
    "description",
    "version",
    "task",
    "labels",
    "labels_file",
    "plugins",
    "input",
    "params",
}
_INPUT_KEYS = {
    "name",
    "size",
    "layout",
    "color",
    "resize",
    "scale",
    "mean",
    "std",
    "dtype",
    "interpolation",
    "pad_value",
    "crop_ratio",
}
_LAYOUTS = {"auto", "nchw", "nhwc"}
_COLORS = {"rgb", "bgr", "gray"}
_RESIZES = {"auto", "stretch", "letterbox", "center_crop"}
_DTYPES = {"float32", "float16"}
_INTERPOLATIONS = {"nearest", "bilinear", "bicubic", "lanczos"}


def _reject_unknown_keys(data: Mapping[str, Any], allowed: set[str], where: str) -> None:
    for key in data:
        if key not in allowed:
            hint = difflib.get_close_matches(str(key), sorted(allowed), n=1)
            suffix = f" (did you mean '{hint[0]}'?)" if hint else ""
            raise ManifestError(
                f"Unknown key '{key}' in {where}{suffix}. Allowed keys: {', '.join(sorted(allowed))}"
            )


def _as_number_list(value: Any, key: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ManifestError(f"'{key}' must be a non-empty list of numbers.")
    try:
        numbers = tuple(float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ManifestError(f"'{key}' must contain only numbers.") from exc
    if len(numbers) not in (1, 3, 4):
        raise ManifestError(f"'{key}' must contain 1, 3 or 4 values (one per image channel).")
    return numbers


@dataclass
class InputSpec:
    """How to turn an RGB image into a model input tensor.

    ``size`` is ``(width, height)``. When omitted, static dimensions from the
    ONNX input shape are used.
    """

    name: str | None = None
    size: tuple[int, int] | None = None
    layout: str = "auto"
    color: str = "rgb"
    resize: str = "auto"
    scale: float = 1.0 / 255.0
    mean: tuple[float, ...] | None = None
    std: tuple[float, ...] | None = None
    dtype: str = "float32"
    interpolation: str = "bilinear"
    pad_value: int = 114
    crop_ratio: float = 1.0

    def __post_init__(self) -> None:
        if self.name is not None and (not isinstance(self.name, str) or not self.name):
            raise ManifestError("input.name must be a non-empty string or null.")
        if self.size is not None:
            if (
                not isinstance(self.size, (tuple, list))
                or len(self.size) != 2
                or not all(isinstance(v, int) and v > 0 for v in self.size)
            ):
                raise ManifestError("input.size must be [width, height] with two positive integers.")
            self.size = (int(self.size[0]), int(self.size[1]))
        if self.layout not in _LAYOUTS:
            raise ManifestError(f"input.layout must be one of {sorted(_LAYOUTS)}.")
        if self.color not in _COLORS:
            raise ManifestError(f"input.color must be one of {sorted(_COLORS)}.")
        if self.resize not in _RESIZES:
            raise ManifestError(f"input.resize must be one of {sorted(_RESIZES)}.")
        try:
            scale = float(self.scale)
        except (TypeError, ValueError) as exc:
            raise ManifestError("input.scale must be a number.") from exc
        if scale != scale or scale in (float("inf"), float("-inf")):
            raise ManifestError("input.scale must be finite.")
        self.scale = scale
        if self.mean is not None:
            self.mean = _as_number_list(self.mean, "input.mean")
        if self.std is not None:
            self.std = _as_number_list(self.std, "input.std")
            if any(v <= 0 for v in self.std):
                raise ManifestError("input.std values must be greater than zero.")
        if self.dtype not in _DTYPES:
            raise ManifestError(f"input.dtype must be one of {sorted(_DTYPES)}.")
        if self.interpolation not in _INTERPOLATIONS:
            raise ManifestError(f"input.interpolation must be one of {sorted(_INTERPOLATIONS)}.")
        if not isinstance(self.pad_value, int) or not 0 <= self.pad_value <= 255:
            raise ManifestError("input.pad_value must be an integer between 0 and 255.")
        try:
            crop_ratio = float(self.crop_ratio)
        except (TypeError, ValueError) as exc:
            raise ManifestError("input.crop_ratio must be a number.") from exc
        if crop_ratio != crop_ratio or crop_ratio in (float("inf"), float("-inf")) or crop_ratio < 1.0:
            raise ManifestError("input.crop_ratio must be a finite number greater than or equal to 1.0.")
        self.crop_ratio = crop_ratio

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "InputSpec":
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise ManifestError("'input' must be a JSON object.")
        _reject_unknown_keys(data, _INPUT_KEYS, "input")
        return cls(**dict(data))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "size": list(self.size) if self.size is not None else None,
            "layout": self.layout,
            "color": self.color,
            "resize": self.resize,
            "scale": self.scale,
            "mean": list(self.mean) if self.mean is not None else None,
            "std": list(self.std) if self.std is not None else None,
            "dtype": self.dtype,
            "interpolation": self.interpolation,
            "pad_value": self.pad_value,
            "crop_ratio": self.crop_ratio,
        }


@dataclass
class ModelSpec:
    """Model-level configuration loaded from a manifest."""

    schema: str = MANIFEST_SCHEMA
    name: str | None = None
    description: str = ""
    version: str = "1"
    task: str = "auto"
    labels: list[str] | None = None
    labels_file: str | None = None
    plugins: list[str] = field(default_factory=list)
    input: InputSpec = field(default_factory=InputSpec)
    params: dict[str, Any] = field(default_factory=dict)
    source_path: Path | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.schema, str) or not self.schema.startswith("ovk.manifest"):
            raise ManifestError(
                f"Unsupported manifest schema '{self.schema}'. Expected '{MANIFEST_SCHEMA}'."
            )
        if self.name is not None and not isinstance(self.name, str):
            raise ManifestError("name must be a string or null.")
        if not isinstance(self.task, str) or not self.task:
            raise ManifestError("task must be a non-empty string.")
        if self.labels is not None:
            if not isinstance(self.labels, list) or not all(isinstance(v, str) for v in self.labels):
                raise ManifestError("labels must be a list of strings.")
            self.labels = list(self.labels)
        if self.labels_file is not None and not isinstance(self.labels_file, str):
            raise ManifestError("labels_file must be a string path.")
        if not isinstance(self.plugins, list) or not all(isinstance(v, str) for v in self.plugins):
            raise ManifestError("plugins must be a list of module names.")
        if not isinstance(self.params, dict):
            raise ManifestError("params must be a JSON object.")
        if self.source_path is not None:
            self.source_path = Path(self.source_path)
        if self.version is not None and not isinstance(self.version, str):
            self.version = str(self.version)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        source_path: str | Path | None = None,
        resolve_labels: bool = True,
    ) -> "ModelSpec":
        if not isinstance(data, Mapping):
            raise ManifestError("A manifest must be a JSON object.")
        _reject_unknown_keys(data, _TOP_LEVEL_KEYS, "manifest")
        schema = data.get("schema", MANIFEST_SCHEMA)
        if not isinstance(schema, str) or not schema.startswith("ovk.manifest"):
            raise ManifestError(
                f"Unsupported manifest schema '{schema}'. Expected '{MANIFEST_SCHEMA}'."
            )
        labels = data.get("labels")
        labels_file = data.get("labels_file")
        if labels is not None and labels_file:
            raise ManifestError("Use either 'labels' or 'labels_file', not both.")
        plugins_raw = data.get("plugins")
        if plugins_raw is None:
            plugins: list[str] = []
        elif isinstance(plugins_raw, list) and all(isinstance(item, str) for item in plugins_raw):
            plugins = list(plugins_raw)
        else:
            raise ManifestError("plugins must be a list of module names.")
        params_raw = data.get("params")
        if params_raw is None:
            params: dict[str, Any] = {}
        elif isinstance(params_raw, dict):
            params = dict(params_raw)
        else:
            raise ManifestError("params must be a JSON object.")
        source = Path(source_path) if source_path is not None else None
        if labels_file and resolve_labels:
            if source is None:
                raise ManifestError(
                    "labels_file can only be resolved relative to a manifest file; "
                    "pass source_path or inline the labels."
                )
            labels = _load_labels_file(source.parent / labels_file)
            labels_file = None
        spec = cls(
            schema=schema,
            name=data.get("name"),
            description=data.get("description", "") or "",
            version=data.get("version", "1"),
            task=data.get("task", "auto"),
            labels=labels,
            labels_file=labels_file,
            plugins=plugins,
            input=InputSpec.from_dict(data.get("input")),
            params=params,
            source_path=source,
        )
        if not isinstance(spec.description, str):
            raise ManifestError("description must be a string.")
        return spec

    @classmethod
    def from_file(cls, path: str | Path) -> "ModelSpec":
        manifest_path = Path(path).expanduser()
        if not manifest_path.is_file():
            raise ManifestError(f"Manifest not found: {manifest_path}")
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise ManifestError(
                f"Invalid JSON in manifest {manifest_path}: {exc.msg} (line {exc.lineno}, column {exc.colno})"
            ) from exc
        except OSError as exc:
            raise ManifestError(f"Cannot read manifest {manifest_path}: {exc}") from exc
        return cls.from_dict(raw, source_path=manifest_path.resolve())

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"schema": self.schema or MANIFEST_SCHEMA}
        if self.name is not None:
            data["name"] = self.name
        if self.description:
            data["description"] = self.description
        data["version"] = self.version
        data["task"] = self.task
        if self.labels is not None:
            data["labels"] = list(self.labels)
        if self.labels_file:
            data["labels_file"] = self.labels_file
        if self.plugins:
            data["plugins"] = list(self.plugins)
        data["input"] = self.input.to_dict()
        data["params"] = dict(self.params)
        return data


def _load_labels_file(path: Path) -> list[str]:
    if not path.is_file():
        raise ManifestError(f"labels_file not found: {path}")
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        raise ManifestError(f"Cannot read labels_file {path}: {exc}") from exc
    labels = [line.strip() for line in lines if line.strip()]
    if not labels:
        raise ManifestError(f"labels_file is empty: {path}")
    return labels


def find_sidecar_manifest(model_path: str | Path) -> Path | None:
    """Return the manifest that should be auto-loaded next to a model.

    ``<model>.ovk.json`` always wins. A plain ``<model>.json`` is accepted only
    when it looks like a manifest, so unrelated JSON files are ignored.
    """

    model_path = Path(model_path)
    preferred = model_path.with_suffix(".ovk.json")
    if preferred.is_file():
        return preferred
    sibling = model_path.with_suffix(".json")
    if not sibling.is_file():
        return None
    try:
        data = json.loads(sibling.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(data, dict) and (
        "task" in data or str(data.get("schema", "")).startswith("ovk.manifest")
    ):
        return sibling
    return None
