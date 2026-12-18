"""Adapter and renderer registries plus lightweight plugin discovery.

Third-party code can register extensions in three ways:

* call ``register_adapter`` / ``register_renderer`` after importing this package
* list modules in a manifest's ``plugins`` field
* publish an entry point in ``onnx_vision_kit.adapters`` or
  ``onnx_vision_kit.renderers``
"""

from __future__ import annotations

import importlib
import importlib.metadata
import logging
import os
from typing import Any, Iterable

from .errors import PluginError

log = logging.getLogger(__name__)


class Registry:
    """Small ordered name -> object registry used for extension points."""

    def __init__(self, kind: str, entry_point_group: str) -> None:
        self.kind = kind
        self.entry_point_group = entry_point_group
        self._items: dict[str, Any] = {}

    def register(self, key: str, obj: Any, *, replace: bool = False) -> Any:
        if not key:
            raise PluginError(f"{self.kind} registration requires a non-empty name.")
        if key in self._items and not replace:
            raise PluginError(
                f"{self.kind.capitalize()} '{key}' is already registered. "
                "Pass replace=True only when intentionally overriding it."
            )
        self._items[key] = obj
        return obj

    def get(self, key: str) -> Any:
        try:
            return self._items[key]
        except KeyError as exc:
            known = ", ".join(sorted(self._items)) or "(none)"
            raise PluginError(
                f"Unknown {self.kind} '{key}'. Registered {self.kind}s: {known}"
            ) from exc

    def names(self) -> list[str]:
        return list(self._items)

    def items(self) -> list[tuple[str, Any]]:
        return list(self._items.items())

    def __contains__(self, key: str) -> bool:
        return key in self._items

    def __iter__(self):
        return iter(self._items)


adapters: Registry = Registry("adapter", "onnx_vision_kit.adapters")
renderers: Registry = Registry("renderer", "onnx_vision_kit.renderers")


def _registration_decorator(
    registry: Registry, name: str | None, replace: bool
):
    def decorator(obj: Any) -> Any:
        key = name or getattr(obj, "name", None) or getattr(obj, "__name__", None)
        if not key:
            raise PluginError(f"Cannot determine a {registry.kind} name for {obj!r}.")
        registry.register(str(key), obj, replace=replace)
        if isinstance(obj, type):
            try:
                obj.name = str(key)
            except Exception:  # pragma: no cover - exotic extension types
                pass
        return obj

    return decorator


def register_adapter(name: str | None = None, *, replace: bool = False):
    """Decorator/function to register an :class:`Adapter` subclass."""

    return _registration_decorator(adapters, name, replace)


def register_renderer(name: str | None = None, *, replace: bool = False):
    """Decorator/function to register a :class:`Renderer` subclass."""

    return _registration_decorator(renderers, name, replace)


_state = {"builtins": False, "entry_points": False}


def ensure_builtins() -> None:
    """Import built-in adapters and renderers exactly once."""

    if _state["builtins"]:
        return
    _state["builtins"] = True
    try:
        importlib.import_module("onnx_vision_kit.adapters")
        importlib.import_module("onnx_vision_kit.renderers")
    except Exception:
        _state["builtins"] = False
        raise


def _run_plugin_object(obj: Any) -> None:
    # Entry points normally point at a module (importing it registers classes)
    # or at a zero-argument callable that performs registrations.
    if callable(obj) and not isinstance(obj, type) and not hasattr(obj, "__path__"):
        obj()


def load_plugins(modules: Iterable[str] = ()) -> list[str]:
    """Import plugin modules so their registration side effects run."""

    ensure_builtins()
    loaded: list[str] = []
    for module_name in modules:
        try:
            importlib.import_module(module_name)
        except Exception as exc:
            raise PluginError(f"Failed to import plugin module '{module_name}': {exc}") from exc
        loaded.append(module_name)
    return loaded


def load_entry_points() -> list[str]:
    """Discover installed third-party plugins via Python entry points."""

    ensure_builtins()
    if _state["entry_points"]:
        return []
    _state["entry_points"] = True
    loaded: list[str] = []
    try:
        eps = importlib.metadata.entry_points()
        for group in (adapters.entry_point_group, renderers.entry_point_group):
            group_eps = eps.select(group=group) if hasattr(eps, "select") else eps.get(group, [])  # type: ignore[attr-defined]
            for ep in group_eps:
                try:
                    obj = ep.load()
                    _run_plugin_object(obj)
                except Exception as exc:
                    raise PluginError(
                        f"Failed to load entry point '{ep.name}' in group '{group}': {exc}"
                    ) from exc
                loaded.append(f"{group}:{ep.name}")
    except PluginError:
        raise
    except Exception as exc:  # pragma: no cover - defensive, depends on environment
        log.debug("Entry point discovery unavailable: %s", exc)
    return loaded


def discover_plugins(extra_modules: Iterable[str] = ()) -> list[str]:
    """Load built-ins, entry-point plugins and explicitly requested modules."""

    ensure_builtins()
    modules: list[str] = []
    env = os.environ.get("OVK_PLUGINS", "")
    if env:
        modules.extend(part.strip() for part in env.replace(";", ",").split(",") if part.strip())
    seen: set[str] = set()
    unique: list[str] = []
    for module_name in [*modules, *extra_modules]:
        if module_name and module_name not in seen:
            seen.add(module_name)
            unique.append(module_name)
    loaded = load_plugins(unique)
    load_entry_points()
    return loaded
