"""High-level pipeline: model + manifest + adapter + renderer."""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from .adapters.heuristics import guess_task
from .base import Adapter, Renderer
from .errors import AdapterError, InputError, OVKError, RenderError
from .imaging import load_image
from .manifest import ModelSpec, find_sidecar_manifest
from .registry import adapters, discover_plugins, renderers
from .results import ImageInfo
from .session import OnnxModel

log = logging.getLogger(__name__)


@dataclass
class VisionResult:
    """One inference result with JSON report, arrays and optional rendering."""

    adapter: str
    result: Any
    image: ImageInfo
    annotated: Image.Image | None = None
    arrays: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    preprocessing: dict[str, Any] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)
    model: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)

    def to_dict(self, *, include_artifacts: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "schema": "ovk.result.v1",
            "adapter": self.adapter,
            "image": self.image.to_dict(),
            "model": self.model,
            "preprocessing": self.preprocessing,
            "result": self.result.to_dict(),
            "timings_ms": {key: round(float(value), 3) for key, value in self.timings_ms.items()},
        }
        if include_artifacts:
            data["artifacts"] = dict(self.artifacts)
        return data


class VisionPipeline:
    """Reusable inference pipeline for a single model."""

    def __init__(
        self,
        model: OnnxModel,
        spec: ModelSpec,
        adapter: Adapter,
        renderer: Renderer | None = None,
        *,
        manifest_path: Path | None = None,
    ) -> None:
        self.model = model
        self.spec = spec
        self.adapter = adapter
        self.renderer = renderer
        self.manifest_path = manifest_path

    @classmethod
    def from_model(
        cls,
        model_path: str | Path,
        spec: ModelSpec | None = None,
        *,
        manifest_path: str | Path | None = None,
        providers: Iterable[str] | None = None,
        plugins: Iterable[str] | None = None,
        auto_sidecar: bool = True,
        session_options: Any = None,
    ) -> "VisionPipeline":
        if spec is not None and manifest_path is not None:
            raise InputError("Pass either spec or manifest_path, not both.")
        path = Path(model_path).expanduser()
        resolved_manifest: Path | None = None
        if spec is None and manifest_path is not None:
            resolved_manifest = Path(manifest_path).expanduser().resolve()
            spec = ModelSpec.from_file(resolved_manifest)
        elif spec is None and auto_sidecar:
            sidecar = find_sidecar_manifest(path)
            if sidecar is not None:
                resolved_manifest = sidecar.resolve()
                spec = ModelSpec.from_file(resolved_manifest)
                log.debug("Loaded sidecar manifest %s", resolved_manifest)
        if spec is None:
            spec = ModelSpec()
        extra_plugins = list(spec.plugins)
        if plugins:
            extra_plugins.extend(plugins)
        discover_plugins(extra_plugins)
        model = OnnxModel(path, providers, session_options=session_options)
        return cls._build(model, spec, manifest_path=resolved_manifest)

    @classmethod
    def _build(
        cls,
        model: OnnxModel,
        spec: ModelSpec,
        *,
        manifest_path: Path | None = None,
    ) -> "VisionPipeline":
        task = spec.task if spec.task != "auto" else guess_task(model, spec)
        adapter_cls = adapters.get(task)
        try:
            adapter = adapter_cls(spec)
        except OVKError:
            raise
        except Exception as exc:
            raise AdapterError(f"Adapter '{task}' could not be initialized: {exc}") from exc
        if not isinstance(adapter, Adapter):
            raise AdapterError(
                f"Registered adapter '{task}' is not an Adapter subclass (got {adapter!r})."
            )
        renderer_name = getattr(adapter, "renderer", None)
        renderer = None
        if renderer_name:
            renderer_cls = renderers.get(renderer_name)
            try:
                renderer = renderer_cls()
            except Exception as exc:
                raise RenderError(f"Renderer '{renderer_name}' could not be initialized: {exc}") from exc
            if not isinstance(renderer, Renderer):
                raise RenderError(
                    f"Registered renderer '{renderer_name}' is not a Renderer subclass."
                )
        return cls(model, spec, adapter, renderer, manifest_path=manifest_path)

    @property
    def adapter_name(self) -> str:
        return self.adapter.name or self.spec.task

    def with_overrides(
        self,
        *,
        task: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> "VisionPipeline":
        """Return a pipeline that shares this ONNX session but changes adapter/params."""

        if task in (None, "", "auto"):
            task = None
        if params is None:
            params = {}
        if task is None and not params:
            return self
        spec = copy.deepcopy(self.spec)
        if task is not None:
            spec.task = task
        else:
            if spec.task == "auto":
                spec.task = self.adapter.name
        if params:
            spec.params = {**spec.params, **params}
        return VisionPipeline._build(self.model, spec, manifest_path=self.manifest_path)

    def inspect(self) -> dict[str, Any]:
        data = self.model.inspect()
        data["manifest_path"] = str(self.manifest_path) if self.manifest_path else None
        data["spec"] = self.spec.to_dict()
        data["adapter"] = self.adapter.name
        data["adapter_params"] = dict(self.adapter.params)
        data["renderer"] = self.adapter.renderer
        data["auto_task"] = guess_task(self.model)
        data["task_source"] = "manifest" if self.spec.task != "auto" else "auto"
        return data

    def run(self, image: str | Path | Image.Image | np.ndarray, *, render: bool = True) -> VisionResult:
        total_start = time.perf_counter()
        pil_image = load_image(image)
        t0 = time.perf_counter()
        prepared = self.adapter.preprocess(pil_image, self.model)
        t1 = time.perf_counter()
        feeds = {prepared.input_name: prepared.tensor}
        if prepared.extra_feeds:
            feeds.update(prepared.extra_feeds)
        outputs = self.model.run(feeds)
        t2 = time.perf_counter()
        try:
            result, arrays = self.adapter.postprocess(outputs, prepared, self.model)
        except OVKError:
            raise
        except Exception as exc:
            raise AdapterError(f"Adapter '{self.adapter.name}' failed to decode outputs: {exc}") from exc
        t3 = time.perf_counter()
        annotated = None
        t_render = 0.0
        if render and self.renderer is not None:
            try:
                annotated = self.renderer.render(
                    pil_image, result, arrays, self.spec, prepared, self.adapter
                )
            except OVKError:
                raise
            except Exception as exc:
                raise RenderError(
                    f"Renderer '{self.adapter.renderer}' failed: {exc}"
                ) from exc
            t_render = time.perf_counter() - t3
        total_end = time.perf_counter()
        model_info = self.model.describe()
        model_info["name"] = self.spec.name or self.model.path.stem
        model_info.pop("available_providers", None)
        timings = {
            "preprocess": (t1 - t0) * 1000.0,
            "inference": (t2 - t1) * 1000.0,
            "postprocess": (t3 - t2) * 1000.0,
            "render": t_render * 1000.0,
            "total": (total_end - total_start) * 1000.0,
        }
        return VisionResult(
            adapter=self.adapter_name,
            result=result,
            image=ImageInfo(width=pil_image.width, height=pil_image.height),
            annotated=annotated,
            arrays=dict(arrays),
            preprocessing=prepared.to_metadata(),
            timings_ms=timings,
            model=model_info,
        )


def inspect_model(
    model_path: str | Path,
    *,
    providers: Iterable[str] | None = None,
    include_onnx: bool = True,
) -> dict[str, Any]:
    """Inspect a model without needing a manifest."""

    from .registry import ensure_builtins

    ensure_builtins()
    model = OnnxModel(model_path, providers)
    data = model.inspect()
    data["auto_task"] = guess_task(model)
    if not include_onnx:
        data.pop("onnx", None)
    return data


def run_image(
    model_path: str | Path,
    image: str | Path | Image.Image | np.ndarray,
    *,
    manifest: str | Path | None = None,
    spec: ModelSpec | None = None,
    providers: Iterable[str] | None = None,
    plugins: Iterable[str] | None = None,
    task: str | None = None,
    params: dict[str, Any] | None = None,
    render: bool = True,
    auto_sidecar: bool = True,
) -> VisionResult:
    """Convenience API for one-off image inference."""

    pipeline = VisionPipeline.from_model(
        model_path,
        spec=spec,
        manifest_path=manifest,
        providers=providers,
        plugins=plugins,
        auto_sidecar=auto_sidecar,
    )
    if task or params:
        pipeline = pipeline.with_overrides(task=task, params=params)
    return pipeline.run(image, render=render)
