# Manifests

A manifest is an optional JSON file that tells ONNX Vision Kit how to talk to
one model. Everything has defaults; manifests are only required when you need
labels, a specific task, preprocessing hints or adapter parameters.

An editor schema is available at [`manifest.schema.json`](manifest.schema.json).

## Discovery and sidecar naming

`VisionPipeline.from_model()` and `ovk run` look for a manifest next to the
model in this order:

1. An explicit `--manifest FILE` / `manifest_path=...`.
2. `<model-stem>.ovk.json` (always treated as a manifest).
3. `<model-stem>.json` only when it looks like a manifest (contains a `task`
   key or a `schema` beginning with `ovk.manifest`).
4. No manifest: task is `"auto"` and all input settings use defaults.

`--no-sidecar` (CLI) or `auto_sidecar=False` (API) disables step 2–3.
In the web UI, a sidecar is loaded automatically; the browser form can also
submit a manifest override, but `labels_file` and `plugins` are rejected there
for security reasons (install plugins as entry points and inline labels).

## Top-level fields

| Field | Type | Default | Meaning |
|---|---|---|---|
| `schema` | string | `"ovk.manifest.v1"` | Format marker. Must start with `ovk.manifest`. |
| `name` | string / null | `null` | Human-friendly model name. Defaults to the file stem in reports. |
| `description` | string | `""` | Free-form note. |
| `version` | string | `"1"` | Your manifest/model version string (numbers are converted). |
| `task` | string | `"auto"` | Adapter name: built-in or a registered plugin task. |
| `labels` | string[] | `null` | Class names in model order. |
| `labels_file` | string | `null` | Text file with one label per line, relative to the manifest. Mutually exclusive with `labels`. |
| `plugins` | string[] | `[]` | Module names to import before resolving the adapter. |
| `input` | object | `{}` | Input preprocessing settings (below). |
| `params` | object | `{}` | Adapter-specific parameters. Unknown keys are passed through to custom adapters. |

Unknown keys are rejected with a "did you mean ...?" hint, so typos do not
silently become defaults. `labels_file` lines are stripped and empty lines are
ignored.

## Input fields

| Field | Type | Default | Meaning |
|---|---|---|---|
| `name` | string / null | `null` | Model input tensor name. Usually unnecessary for single-input models. |
| `size` | `[width, height]` / null | `null` | Resize target. Required for dynamic spatial dims; must match static dims when both exist. |
| `layout` | `auto` / `nchw` / `nhwc` | `auto` | Tensor layout. Auto checks which axis looks like 1/3/4 channels. |
| `color` | `rgb` / `bgr` / `gray` | `rgb` | Channel order. 1-channel models always get grayscale; `gray` is only valid for them. |
| `resize` | `auto` / `stretch` / `letterbox` / `center_crop` | `auto` | Resize strategy. `auto` uses the adapter default. |
| `scale` | number | `1/255` | Multiplicative scale applied before mean/std. |
| `mean` | number[] / null | `null` (zeros) | Per-channel mean; length 1 or equal to channel count. |
| `std` | number[] / null | `null` (ones) | Per-channel standard deviation; values must be > 0. |
| `dtype` | `float32` / `float16` | `float32` | Input tensor dtype. |
| `interpolation` | `nearest` / `bilinear` / `bicubic` / `lanczos` | `bilinear` | PIL resize filter. |
| `pad_value` | 0–255 | `114` | Fill value for letterbox padding. |
| `crop_ratio` | number ≥ 1.0 | `1.0` | Extra zoom factor for `center_crop` (see below). |

Channels are inferred from a static model shape when possible, otherwise from
the length of `mean`, otherwise 3. Supported image channel counts are 1, 3
and 4.

## Preprocessing in detail

Given an RGB PIL image of size `(W, H)` and target `(tw, th)`:

1. **Convert** to grayscale/RGB/RGBA according to the channel count. `bgr`
   swaps the channel order after resizing.
2. **Resize**:
   - `stretch`: directly resize to `(tw, th)`. Scale factors
     `scale_x = tw / W`, `scale_y = th / H`.
   - `letterbox`: resize while preserving aspect ratio until the image fits
     inside `(tw, th)`, then center-pad with `pad_value`. Padding and scale
     factors are recorded in the report, and detection boxes are mapped back
     through them.
   - `center_crop`: scale the image to cover `(tw, th)` with the minimum scale
     (`max(tw/W, th/H) * crop_ratio`), then center-crop the target box.
     For torchvision-style ImageNet preprocessing (`Resize(256)` then
     `CenterCrop(224)`), use `size: [224, 224]`, `resize: "center_crop"`,
     `crop_ratio: 1.142857` (256/224), `interpolation: "bicubic"`.
3. **Normalize**:

   ```text
   value = (pixel * scale - mean) / std
   ```

   `mean`/`std` of length 1 are broadcast to all channels.
4. **Layout**: NHWC arrays are transposed to NCHW when `layout: "nchw"`; a
   batch dimension is added when the model input has rank 4. Rank-3 CHW/HWC
   image inputs are also supported.

The prepared tensor is checked against static dimensions of the model input,
so layout/size mismatches fail early with a clear message.

## Adapter params and CLI overrides

`params` are merged over the adapter's `default_params`. Common keys:

- `output_name` / `output_index` select among multiple outputs (default: first).
- Detection: `format`, `confidence`, `iou`, `max_detections`, `agnostic_nms`,
  `normalized_boxes`, `transpose`.
- Classification: `top_k`, `activation`, `threshold`.
- Depth: `normalize`, `colormap`.
- Segmentation: `mode`, `threshold`, `activation`, `output_layout`,
  `overlay_alpha`.
- Raw: `max_listed_outputs`.

See [adapters.md](adapters.md) for exact behavior. CLI flags override the
manifest for that run:

- `--task NAME` replaces `task`.
- `--param KEY=VALUE` sets/overrides one param; values are parsed as JSON when
  possible (`true`, `0.3`, `[1,2]`), otherwise used as strings.
- `--conf F`, `--iou F`, `--top-k N` are shortcuts for common params.
- `--labels FILE` replaces `labels`/`labels_file`.

## Examples

Minimal detector sidecar `models/my-yolo.ovk.json`:

```json
{
  "schema": "ovk.manifest.v1",
  "name": "my-yolo",
  "task": "detection",
  "labels_file": "coco80.txt",
  "input": { "size": [640, 640], "resize": "letterbox" },
  "params": { "format": "yolov8", "confidence": 0.25, "iou": 0.45 }
}
```

Classification with inline labels and ImageNet preprocessing:

```json
{
  "schema": "ovk.manifest.v1",
  "task": "classification",
  "labels": ["cat", "dog", "bird"],
  "input": {
    "size": [224, 224],
    "resize": "center_crop",
    "crop_ratio": 1.142857,
    "interpolation": "bicubic",
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225]
  },
  "params": { "top_k": 5 }
}
```

Raw model with a dynamic input:

```json
{
  "schema": "ovk.manifest.v1",
  "task": "raw",
  "input": { "size": [512, 512], "resize": "stretch" },
  "params": { "max_listed_outputs": 12 }
}
```

More ready-to-edit examples are in
[`examples/manifests/`](../examples/manifests/).
