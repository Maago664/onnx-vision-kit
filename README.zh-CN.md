# ONNX Vision Kit

**一个小巧、可改造的 ONNX 视觉应用基础设施。**

[English](README.md) · [扩展指南](docs/extending.md) · [架构](docs/architecture.md) · [Manifest 参考](docs/manifests.md) · [适配器参考](docs/adapters.md) · [模型接入指南](docs/models.md)

ONNX Vision Kit（OVK）不是一个封闭的成品软件，而是一套可以拿来就改的
Python 工程骨架：它提供已经跑通的 ONNX Runtime 视觉推理管线，然后把扩展权
交给你。

放入模型、选择适配器，就可以通过 CLI、本地网页工作台或 Python API 得到结构化
JSON 与标注图。任务不合适时，你可以注册自定义适配器/渲染器，把扩展打成插件包，
或者直接 fork 整个仓库改成自己的产品。

## 为什么做这个项目

- **为二次开发而生**：模块小、接口明确，没有隐藏的服务层。CLI 和网页 UI 都只是
  同一套管线 API 的客户端。
- **模型无关，但不假装万能**：ONNX 只描述计算图，不描述图像语义。OVK 用通用
  执行器配合清晰的任务适配器与 manifest。
- **本地优先、默认离线**：网页 UI 只用 Python 标准库，不引用任何 CDN，并且只
  允许访问 `--models` 目录里的模型。
- **扩展点是注册表而不是硬编码分支**：适配器、渲染器、manifest、插件模块都可以
  在核心包之外添加。详见 [docs/extending.md](docs/extending.md)。

## 功能

- 检查 ONNX 输入/输出、opset/IR 信息、外部权重文件和运行时执行提供者。
- 图片推理，自动选择执行提供者（CUDA、ROCm、DirectML、CoreML、CPU），GPU 启动
  失败时自动回退 CPU。
- 内置适配器：`raw`、`classification`、`detection`、`depth`、`segmentation`。
- Manifest 侧车文件：标签、预处理、任务提示、适配器参数。
- 结构化 JSON 报告、可选 `.npz` 数组和标注 PNG。
- CLI（`ovk inspect` / `run` / `adapters` / `manifest` / `ui`）和本地浏览器工作台。
- 插件机制：装饰器注册、manifest `plugins`、`OVK_PLUGINS` 环境变量、Python
  entry points。
- 50 多个自动化测试，覆盖预处理、适配器、真实 ONNX Runtime 推理、CLI 和网页
  API，全部使用临时生成的小模型，不需要下载大模型。

## 安装

需要 Python 3.10+。

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -e .          # 运行时
pip install -e ".[dev]"   # 运行时 + pytest + onnx（inspect 元数据和测试需要）
```

默认运行时依赖是 CPU 版 `onnxruntime`。需要 GPU 时，请换成匹配的
`onnxruntime-gpu`（NVIDIA）或 `onnxruntime-directml`（Windows）。可以用
`ovk adapters` 或 `ovk inspect model.onnx` 查看实际可用的 provider。

`onnx` 是可选依赖，用于 `ovk inspect` 的 opset/producer 等图和检查演示模型
生成脚本：

```bash
pip install -e ".[onnx]"
```

## 快速上手

| 输入示例 | 分类结果 |
| --- | --- |
| ![红色示例图](demo_models/sample_red.png) | ![演示模型将红色排在第一位，得分为 0.850](docs/assets/ui-result.png) |

仓库自带几个合成的玩具模型和示例图片：

```bash
ovk inspect demo_models/ovk_classifier.onnx
ovk run demo_models/ovk_classifier.onnx demo_models/sample_red.png
ovk run demo_models/ovk_detector.onnx demo_models/sample_scene.png
ovk ui --models demo_models --open
```

默认输出到 `ovk_output/`：`.json` 报告、`.annotated.png` 标注图、可选的 `.npz`
数组，以及汇总本次批处理的 `run.json`。

Python API：

```python
from onnx_vision_kit import VisionPipeline, run_image

# 自动加载模型旁边的侧车 manifest（yolov8n.ovk.json 或 yolov8n.json）
pipeline = VisionPipeline.from_model("models/yolov8n.onnx")

result = pipeline.run("photo.jpg")
print(result.result.to_dict())

report = result.to_dict()          # 可 JSON 序列化，不含数组
result.annotated.save("out.png")   # 标注后的 PIL 图片

# 复用同一个 ONNX 会话，切换任务/参数
as_raw = pipeline.with_overrides(task="raw")

result = run_image("models/yolov8n.onnx", "photo.jpg")
```

## 接入自己的模型

1. 先看模型结构：

   ```bash
   ovk inspect path/to/model.onnx
   ```

2. 选择适配器。没有 manifest 时，OVK 依次参考模型元数据里的 `ovk.task`、
   输出形状启发式和 `raw`。复杂情况建议显式指定。

3. 写 manifest。可以先生成模板再改：

   ```bash
   ovk manifest detection -o models/my-yolo.json
   ```

   也可以复制 [examples/manifests](examples/manifests/) 里的示例，并让文件名
   与模型对应（`my-yolo.onnx` 对应 `my-yolo.ovk.json` 或 `my-yolo.json`），
   OVK 会自动加载；也可以用 `--manifest` 显式传入。

4. 运行：

   ```bash
   ovk run models/my-yolo.onnx image.jpg
   ```

字段语义见 [docs/manifests.md](docs/manifests.md)，常见模型的导出方式和输出
布局见 [docs/models.md](docs/models.md)。

## 内置适配器

| 适配器 | 默认 resize | 结果 | 渲染器 |
|---|---|---|---|
| `raw` | stretch | 每个输出的名称、形状、dtype、min/max/mean + 数组 | `raw` |
| `classification` | center crop | Top-k 类别 id、标签、分数 | `classification` |
| `detection` | letterbox | 框、分数、类别 id/标签、NMS | `detection` |
| `depth` | stretch | 归一化深度图、min/max/mean 统计 | `depth` |
| `segmentation` | stretch | 类别图（多分类）或二值掩码 | `segmentation` |

检测适配器支持常见的 YOLOv8/YOLO11 风格 `(1, 4+nc, N)` / `(N, 4+nc)`、
YOLOv5 风格 `(1, N, 5+nc)`，以及无 NMS 的端到端 `(N, 6)`
（`x1, y1, x2, y2, score, class_id`）。完整参数表与形状处理见
[docs/adapters.md](docs/adapters.md)。

## 把它当成自己项目的基础

有三种由浅入深的用法：

| 层级 | 需要改什么 | 是否写代码 | 入门 |
|---|---|---|---|
| 1. 只写 manifest | 任务、预处理、标签、参数 | 不需要 | [docs/manifests.md](docs/manifests.md) |
| 2. 插件包 | 添加适配器/渲染器，把 `onnx-vision-kit` 当依赖 | 少量 Python | [examples/downstream_project](examples/downstream_project) |
| 3. Fork / 内嵌 | 替换 UI、CLI、输入源、打包方式、业务逻辑 | 整个仓库都是你的 | [docs/extending.md](docs/extending.md) |

主要扩展点：

- **适配器**（`Adapter`）：负责某个模型系列的预处理 + 后处理，用
  `@register_adapter("name")` 注册。
- **渲染器**（`Renderer`）：把结果画到 PIL 图上，用
  `@register_renderer("name")` 注册。
- **插件**：manifest `plugins`、环境变量 `OVK_PLUGINS`、`--plugin`，或
  `onnx_vision_kit.adapters` / `onnx_vision_kit.renderers` entry points。
- **管线**：`VisionPipeline.run()` / `with_overrides()` 是公开库接口，CLI 和
  网页 UI 内部也只用它。

完整自定义嵌入适配器示例见 [examples/custom_adapter.py](examples/custom_adapter.py)；
如何把它改成摄像头应用、视频扫描器、批处理服务或打包桌面工具，见
[docs/extending.md](docs/extending.md)。

## CLI 概览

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

说明：

- `--provider` 支持简称（`cpu`、`cuda`、`dml`、`directml`、`coreml`、
  `tensorrt`、`rocm`）或完整 provider 名称。
- 输入目录时会在输出目录下保留相对目录结构；多个输入参数会自动加序号前缀，
  避免同名文件互相覆盖。
- 批量推理中单张图片失败不会中断其余图片；只要有失败，退出码为 `1`。

## 网页 UI 说明

`ovk ui --models DIR` 启动本地服务（默认 `http://127.0.0.1:7860`）：列出
`DIR` 下的 `.onnx`，展示模型输入输出与解析出的任务，接受上传图片并返回标注图
和 JSON 报告。

安全设计：路径被限制在 `--models` 目录内，限制请求体大小，禁止浏览器提交的
manifest 覆盖里使用 `labels_file` 和 `plugins`，默认只绑定回环地址。插件请以
Python 包（entry point）形式安装后再启动服务。不要在不可信网络里绑定
`0.0.0.0`。

## 有意的设计边界

- 这是“模型无关”的基础设施，不是“无条件运行所有 ONNX 图”。不支持的算子和
  自定义算子取决于你的 ONNX Runtime 构建。
- 内置图像适配器要求模型**只有一个图像输入**且 batch=1；带文本、尺寸、token
  等辅助输入的模型需要写自定义适配器。
- 自动任务识别是启发式；重要场景请在 manifest 里显式写 `task`。
- 预处理必须与模型训练/导出一致，OVK 不会从图里猜测 mean/std。
- 外部权重文件（`.onnx.data`）必须和 `.onnx` 放在一起。
- 模型权重有自己的许可证，本仓库的 MIT 许可证不授予第三方模型的分发权。

## 开发

```bash
pip install -e ".[dev]"
pytest
python scripts/make_demo_models.py --out demo_models   # 需要 onnx + Pillow
```

测试会现场构造微型 ONNX 模型，并运行真实的 CPU 执行提供者。约定与适配器贡献
清单见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 路线图

- [ ] 视频、摄像头输入源（可选依赖/示例）
- [ ] 更多适配器：OBB、关键点/姿态、embedding、OCR 风格流水线
- [ ] 批推理与模型预热选项
- [ ] 可选 ONNX 图预处理 / 元数据辅助
- [ ] 打包桌面版与 PyPI 发布
- [ ] 更多下游示例项目（服务、CLI 工具、插件包）

## 许可证

MIT，见 [LICENSE](LICENSE)。你可以 fork、改名、内嵌、打包并改造成自己的视觉
项目，只需保留许可证声明。
