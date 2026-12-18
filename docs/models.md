# Bringing real ONNX vision models

OVK does not ship large weights. Export or obtain an ONNX model, inspect it,
write a small manifest, then run it. Always verify preprocessing against the
model's training/export code; a working graph with the wrong normalization
will still give wrong results.

## 1. Inspect first

```bash
ovk inspect models/my_model.onnx
```

Look at the input shapes (`[1,3,H,W]` vs dynamic), dtypes, output shapes and
the auto task guess. `--json` gives the same data for scripts.

## 2. Object detection

### YOLOv8 / YOLO11 (Ultralytics export)

```bash
yolo export model=yolo11n.pt format=onnx imgsz=640 simplify=True
```

Standard Ultralytics detection exports accept `(1, 3, 640, 640)` and output
`(1, 4+nc, N)` with `cx, cy, w, h` and per-class scores (no objectness).
Use the `yolov8` format (auto also recognizes this with labels):

```json
{
  "schema": "ovk.manifest.v1",
  "task": "detection",
  "labels_file": "coco80.txt",
  "input": { "size": [640, 640], "resize": "letterbox" },
  "params": { "format": "yolov8", "confidence": 0.25, "iou": 0.45 }
}
```

Copy [`examples/manifests/yolov8n_coco.json`](../examples/manifests/yolov8n_coco.json)
and [`coco80.txt`](../examples/manifests/coco80.txt), rename the JSON to
`yolo11n.json` (or `.ovk.json`) next to the model. If you trained on custom
classes, replace the labels file; the line count must be `nc`.

### YOLOv5-style exports

Older YOLOv5 exporters output `(1, N, 5+nc)` with objectness at column 4:
`cx, cy, w, h, objectness, class_scores...`. Use `"format": "yolov5"`.

### NMS-free / end-to-end outputs

If your export already embeds NMS and returns rows
`x1, y1, x2, y2, score, class_id` as `(1, N, 6)` or `(N, 6)`, set
`"format": "end2end"`. OVK still applies a class-aware NMS pass, which is
harmless for already-suppressed output. Outputs with other layouts (e.g.
separate boxes/scores/labels lists, or class-logit matrices of arbitrary
detectors) need a custom adapter; see [adapters.md](adapters.md) and
[extending.md](extending.md).

CLI override example:

```bash
ovk run models/yolo11n.onnx photo.jpg --param format=yolov8 --conf 0.3
```

## 3. Image classification

Export a classifier with a fixed image input, for example `(1, 3, 224, 224)`
returning `(1, C)` logits or probabilities. Use
[`examples/manifests/imagenet_classifier.json`](../examples/manifests/imagenet_classifier.json)
as a starting point. For torchvision-style ImageNet preprocessing:

```json
{
  "input": {
    "size": [224, 224],
    "resize": "center_crop",
    "crop_ratio": 1.142857,
    "interpolation": "bicubic",
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225]
  },
  "params": { "top_k": 5, "activation": "auto" }
}
```

Include class names with `labels` or `labels_file` (one per line, model order).
Without labels the result uses numeric ids.

## 4. Depth

Depth Anything V2 and similar models usually take RGB `(1,3,H,W)` with
ImageNet mean/std and return a single-channel map `(1,1,H,W)` or `(1,H,W)`.
Start from
[`examples/manifests/depth_anything_v2.json`](../examples/manifests/depth_anything_v2.json).

Check the export's input size and preprocessing: official Depth Anything
pipelines may use aspect-preserving resizing with multiples of 14, while the
example manifest uses a simple `518x518` stretch. Adjust `input.size`,
`input.resize` (e.g. `letterbox` or `center_crop`) and normalization to match
your export/training preprocessing. Depth output is normalized per-image
(`normalize: "minmax"`) and is **relative**, not metric depth.

## 5. Segmentation

Semantic segmentation models take an image and return `(1, C, H, W)` class
scores (or a single-channel mask for binary segmentation). Set `labels` to the
class names in channel order (C lines); for binary masks provide 0–2 labels
(`background`, `foreground`) or rely on the defaults. If the output axis order
is ambiguous, set `params.output_layout` to `"chw"` or `"hwc"`.

## 6. Models with non-image inputs or exotic outputs

OVK's built-in adapters expect one image input and batch size 1. Models with
tokens, text, auxiliary scalar inputs, or multiple outputs need a custom
adapter; see the multi-input pattern in [extending.md](extending.md). If the
output is complex, start with `task: "raw"` to inspect shapes and values, then
write a postprocessor.

## 7. External weights

Models larger than 2 GB, or exports configured for external data, produce
`.onnx` plus sidecar `.data` files. Keep them together in `--models`; OVK checks
for missing external files when `onnx` is installed and reports the missing
names.

## 8. Runtime providers

`ovk adapters` prints available ONNX Runtime providers. Install the runtime
that matches your hardware:

- CPU: `onnxruntime` (default dependency)
- NVIDIA CUDA: `onnxruntime-gpu` with matching CUDA/cuDNN
- Windows DirectML: `onnxruntime-directml`
- Apple CoreML: provider included in onnxruntime builds where available

Pass `--provider cuda` (or `cpu`, `dml`, `directml`, `coreml`, `rocm`,
`tensorrt`, or a full provider name) to pin a provider. Without an explicit
provider OVK tries GPU providers first and falls back to CPU if the session
cannot start. Pinning a provider makes failures loud instead of falling back.

## 9. Model licenses

Weights and model architectures have their own licenses (for example,
Ultralytics models, Depth Anything models, etc.). The OVK MIT license covers
the toolkit code only. Verify terms before redistributing models with your
application. The demo models in `demo_models/` are synthetic and generated by
`scripts/make_demo_models.py`.
