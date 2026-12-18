# Built-in adapters

An adapter is the bridge between images, a model's tensor contract and a typed
result. Each adapter is a subclass of `onnx_vision_kit.Adapter`.

Common behavior:

- `default_resize` is used when `input.resize` is `"auto"`.
- `params` come from `default_params` merged with manifest `params`.
- `postprocess` returns `(result, arrays)`: `result` must implement
  `to_dict()`; `arrays` are saved to `.npz` and excluded from JSON reports.
- `output_name` or `output_index` select a specific output; otherwise the first
  output is used.
- Built-in image preprocessing expects a single image input and batch size 1.
  See [extending.md](extending.md) for multi-input models.

## `raw`

Runs the graph and summarizes every output tensor.

- Default resize: `stretch`
- Renderer: `raw` (overlay panel listing output names/shapes/dtypes)
- Params: `max_listed_outputs` (default 8) limits the summary list; all arrays
  are still stored in `arrays`/`.npz`.
- Result:

  ```json
  {
    "outputs": [
      { "name": "logits", "shape": [1, 1000], "dtype": "float32",
        "minimum": -4.2, "maximum": 6.1, "mean": -0.03 }
    ]
  }
  ```

Non-numeric or empty outputs report `null` stats.

## `classification`

Classifies an image into a fixed class vector.

- Default resize: `center_crop`
- Renderer: `classification` (top-k panel with score bars)
- Params:

| Param | Default | Meaning |
|---|---|---|
| `top_k` | `5` | Maximum number of predictions returned. |
| `activation` | `"auto"` | `auto`, `softmax`, `sigmoid`, or `none`. |
| `threshold` | `0.0` | Drop predictions with score below this value. |
| `output_name` / `output_index` | first output | Output selector. |

Outputs may be `(1, C)`, `(C,)`, `(1, 1, C)`, etc.; leading batch/singleton
axes are removed. A 1D vector is required after that. If `labels` is present
its length must equal `C`. `auto` treats a vector as probabilities when every
value is in `[0, 1]` and the sum is within `0.01` of 1; otherwise it applies
softmax. For logits whose sum happens to be near 1, set `activation` explicitly.

Result:

```json
{
  "classes": 3,
  "activation": "softmax",
  "predictions": [
    { "class_id": 0, "label": "red", "score": 0.9647 }
  ]
}
```

## `detection`

Detects axis-aligned boxes from YOLO-style or end-to-end outputs, applies
non-maximum suppression and maps boxes back to original image pixels.

- Default resize: `letterbox`
- Renderer: `detection` (boxes, translucent fill, label chips)
- Params:

| Param | Default | Meaning |
|---|---|---|
| `format` | `"auto"` | `auto`, `yolov8`, `yolov5`, or `end2end`. |
| `confidence` | `0.25` | Minimum score in `[0, 1]`. |
| `iou` | `0.45` | NMS IoU threshold in `[0, 1]`. |
| `max_detections` | `300` | Cap after NMS. |
| `agnostic_nms` | `false` | Suppress across classes instead of per class. |
| `normalized_boxes` | `"auto"` | `auto`/`true`/`false`: multiply boxes by input width/height when max coordinate ≤ 1.001. |
| `transpose` | `null` | `true`/`false`/`null`: override rows/columns orientation. |
| `output_name` / `output_index` | first output | Output selector. |

### Supported layouts

`yolov8` (YOLOv8/YOLO11-style, no objectness)

- Channels-first `(1, 4+nc, N)` or transposed `(N, 4+nc)`.
- Each row/column: `cx, cy, w, h, class_score_0 ... class_score_(nc-1)`.
- Confidence is the maximum class score; class id is its argmax.

`yolov5` (YOLOv5-style with objectness)

- `(1, N, 5+nc)` (or the transposed channel-first form); rows contain
  `cx, cy, w, h, objectness, class_score_0 ...`.
- Confidence is `objectness * max(class_scores)`.

`end2end` (NMS-free exports such as YOLOv10/YOLO26-style NMS outputs)

- `(1, N, 6)` or `(N, 6)`: `x1, y1, x2, y2, score, class_id`.
- `class_id` is rounded to int. NMS is still applied by OVK (harmless on
  already-suppressed output).

Auto format selection:

- With `labels` (giving `nc`): OVK matches channels `4+nc` / `5+nc`; `(N, 6)`
  with an integer-looking last column is treated as `end2end`; square or
  ambiguous shapes raise an error asking for explicit `format`/`transpose`.
- Without labels: common channels-first YOLOv8 outputs `(1, 4+nc, N)` are
  detected; other ambiguous row-major shapes require labels or an explicit
  `format`.
- Always set `format` and `labels` when the shape is not obvious.

Boxes are converted to `xyxy`, filtered by confidence and validity, NMSed,
limited to `max_detections`, mapped back through the preprocessing transform
(`(coord - pad + crop) / scale`) and clipped to the original image. The
result is sorted by descending score.

Result:

```json
{
  "count": 2,
  "detections": [
    {
      "class_id": 0, "label": "box", "score": 0.92,
      "box": { "x1": 120.0, "y1": 44.65, "x2": 240.0, "y2": 163.72 }
    }
  ]
}
```

## `depth`

Normalizes a monocular depth map for visualization and downstream use.

- Default resize: `stretch`
- Renderer: `depth` (input and colormapped depth side by side)
- Params:

| Param | Default | Meaning |
|---|---|---|
| `normalize` | `"minmax"` | `minmax` maps finite values to `[0, 1]`; `none` keeps values as-is. |
| `colormap` | `"viridis"` | `viridis`, `magma`, `plasma`, or `gray` (rendering only). |
| `output_name` / `output_index` | first output | Output selector. |

Accepts `(1, 1, H, W)`, `(1, H, W)` or `(H, W)` and removes leading singleton
axes. Other shapes raise an error. The normalized map is stored as
`arrays["depth"]` (float32, `0..1` when `normalize: minmax`). The report's
`minimum`/`maximum`/`mean` are computed on raw finite values. A constant map
normalizes to all zeros.

Result:

```json
{
  "width": 518, "height": 518,
  "minimum": 0.0, "maximum": 15.0, "mean": 7.5,
  "normalize": "minmax", "colormap": "magma"
}
```

## `segmentation`

Turns class logits/scores into a class map or a binary mask.

- Default resize: `stretch`
- Renderer: `segmentation` (alpha overlay + legend panel)
- Params:

| Param | Default | Meaning |
|---|---|---|
| `mode` | `"auto"` | `auto`, `multiclass`, or `binary`. |
| `threshold` | `0.5` | Binary threshold. |
| `activation` | `"auto"` | Binary only: `auto`, `sigmoid`, or `none`. |
| `output_layout` | `"auto"` | `auto`, `chw`, or `hwc` for 3D outputs. |
| `overlay_alpha` | `0.45` | Renderer overlay opacity (`0..1`). |
| `output_name` / `output_index` | first output | Output selector. |

Inputs:

- 2D `(H, W)` → binary.
- `(1, H, W)` is treated as a single-channel binary map.
- 3D `(C, H, W)` or `(H, W, C)` → binary if `C == 1`, otherwise multiclass.
- Auto layout picks `chw` for small leading channel counts or when the first
  axis is smaller; set `output_layout` when both spatial and class dimensions
  are ambiguous (e.g. square toy inputs).

For multiclass, `class_map = argmax(channels)`; if `labels` is present its
length must equal `C`. Class ids present in the map are reported sorted by
pixel count. For binary, probabilities in `[0, 1]` are used as-is in `auto`
activation, otherwise sigmoid is applied, then thresholded. Binary labels: two
labels map to background/foreground (model order), one label is used as the
foreground with a default `background`, and no labels default to
`background`/`foreground`.

Result:

```json
{
  "mode": "multiclass",
  "width": 512, "height": 512,
  "classes": [
    { "class_id": 1, "label": "cat", "pixel_count": 131072, "area_fraction": 0.5 }
  ]
}
```

`arrays["class_map"]` is saved as `.npz` (`uint8` for up to 255 classes,
otherwise `int32`).

## Writing a custom adapter

```python
from dataclasses import dataclass
import numpy as np
from onnx_vision_kit import Adapter, register_adapter

@dataclass
class EmbeddingResult:
    dimension: int
    def to_dict(self):
        return {"dimension": self.dimension}

@register_adapter("embedding")
class EmbeddingAdapter(Adapter):
    renderer = None                  # or a registered renderer name
    default_resize = "stretch"
    default_params = {"l2_normalize": True}

    def postprocess(self, outputs, prepared, model):
        vector = np.asarray(outputs["output0"], dtype=np.float32).reshape(-1)
        if self.params["l2_normalize"]:
            vector = vector / max(float(np.linalg.norm(vector)), 1e-12)
        return EmbeddingResult(int(vector.size)), {"embedding": vector}
```

`result` must be an object with `to_dict()` (a dataclass is cleaner; see
[`examples/custom_adapter.py`](../examples/custom_adapter.py) and
[`examples/downstream_project`](../examples/downstream_project)). See
[extending.md](extending.md) for multi-input preprocessing, renderers, plugin
packages and packaging.
