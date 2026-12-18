from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

from helpers import channel_classifier, constant_model, solid_image
from onnx_vision_kit import Adapter, VisionPipeline, register_adapter, register_renderer
from onnx_vision_kit import registry as registry_module
from onnx_vision_kit.errors import PluginError
from onnx_vision_kit.manifest import ModelSpec
from onnx_vision_kit.registry import adapters, discover_plugins, load_plugins, renderers
from onnx_vision_kit.results import RawOutputInfo, RawResult


def test_registry_duplicate_and_replace() -> None:
    register_adapter("unit-plugin-adapter", replace=True)(
        type(
            "UnitAdapter",
            (Adapter,),
            {
                "renderer": None,
                "postprocess": lambda self, outputs, prepared, model: (RawResult([]), {}),
            },
        )
    )
    assert "unit-plugin-adapter" in adapters
    with pytest.raises(PluginError, match="already registered"):
        register_adapter("unit-plugin-adapter")(
            type(
                "OtherAdapter",
                (Adapter,),
                {"postprocess": lambda self, outputs, prepared, model: (RawResult([]), {})},
            )
        )
    register_adapter("unit-plugin-adapter", replace=True)(
        type(
            "SecondAdapter",
            (Adapter,),
            {"postprocess": lambda self, outputs, prepared, model: (RawResult([]), {})},
        )
    )
    assert adapters.get("unit-plugin-adapter").__name__ == "SecondAdapter"


def test_renderer_registration() -> None:
    from onnx_vision_kit import Renderer

    @register_renderer("unit-plugin-renderer", replace=True)
    class DummyRenderer(Renderer):
        def render(self, image, result, arrays, spec, prepared, adapter):
            return image

    assert renderers.get("unit-plugin-renderer") is DummyRenderer


def test_load_plugin_module_from_manifest(tmp_path, monkeypatch) -> None:
    module_name = "ovk_unit_plugin_module"
    plugin_file = tmp_path / f"{module_name}.py"
    plugin_file.write_text(
        "import numpy as np\n"
        "from onnx_vision_kit import Adapter, register_adapter\n"
        "from onnx_vision_kit.results import RawOutputInfo, RawResult\n"
        "class PluginResult:\n"
        "    def to_dict(self):\n"
        "        return {'sum': self.value}\n"
        "class PluginResultHolder:\n"
        "    pass\n"
        "@register_adapter('unit-plugin-task')\n"
        "class PluginAdapter(Adapter):\n"
        "    def postprocess(self, outputs, prepared, model):\n"
        "        value = float(np.asarray(next(iter(outputs.values()))).sum())\n"
        "        result = PluginResult()\n"
        "        result.value = value\n"
        "        return result, {}\n",
        encoding="utf-8",
    )
    sys.path.insert(0, str(tmp_path))
    try:
        register_adapter("unit-plugin-task", replace=True)(  # placeholder so replacement stays explicit
            type(
                "Placeholder",
                (Adapter,),
                {"postprocess": lambda self, outputs, prepared, model: (RawResult([]), {})},
            )
        )
        # Make the module's registration replace the placeholder.
        plugin_file.write_text(
            plugin_file.read_text(encoding="utf-8").replace(
                "@register_adapter('unit-plugin-task')", "@register_adapter('unit-plugin-task', replace=True)"
            ),
            encoding="utf-8",
        )
        model = constant_model(
            tmp_path / "m.onnx",
            [1, 3, 8, 8],
            {"logits": np.array([[1.0, 2.0, 3.0]], dtype=np.float32)},
        )
        spec = ModelSpec.from_dict(
            {
                "task": "unit-plugin-task",
                "plugins": [module_name],
                "input": {"size": [8, 8]},
            }
        )
        pipeline = VisionPipeline.from_model(
            model, spec=spec, providers=["CPUExecutionProvider"], auto_sidecar=False
        )
        result = pipeline.run(solid_image((1, 2, 3)))
        assert result.adapter == "unit-plugin-task"
        assert result.to_dict()["result"] == {"sum": 6.0}
        assert result.annotated is None
        assert module_name in sys.modules
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop(module_name, None)


def test_bad_plugin_module() -> None:
    with pytest.raises(PluginError, match="Failed to import plugin module"):
        load_plugins(["definitely_not_a_real_module_for_ovk"])


def test_entry_point_loading(monkeypatch) -> None:
    class DummyEntryPoint:
        name = "unit-entrypoint"
        group = "onnx_vision_kit.adapters"

        def load(self):
            from onnx_vision_kit import Adapter, RawResult, register_adapter

            @register_adapter("unit-entrypoint-task", replace=True)
            class EntryAdapter(Adapter):
                renderer = None

                def postprocess(self, outputs, prepared, model):
                    return RawResult([RawOutputInfo("x", [], "none", None, None, None)]), {}

            return None

    class DummyEntryPoints(list):
        def select(self, group):
            return [item for item in self if item.group == group]

    monkeypatch.setattr(
        registry_module.importlib.metadata,
        "entry_points",
        lambda: DummyEntryPoints([DummyEntryPoint()]),
    )
    monkeypatch.setitem(registry_module._state, "entry_points", False)
    registry_module.load_entry_points()
    assert "unit-entrypoint-task" in adapters
