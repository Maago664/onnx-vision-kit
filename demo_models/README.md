# Demo models

These files are synthetic and deterministic; they are meant for smoke tests,
the README quickstart and trying the web UI without downloading a real model.

| File | Task | Notes |
|---|---|---|
| `ovk_classifier.onnx` + `ovk_classifier.json` | classification | Classifies the dominant RGB channel (`red`, `green`, `blue`). |
| `ovk_detector.onnx` + `ovk_detector.json` | detection | Always emits the same two YOLOv8-style boxes (`box`, `circle`). |
| `sample_red.png` | - | Mostly red test image. |
| `sample_scene.png` | - | Blue-dominant 480x320 scene with bright shapes. |

Regenerate them with the optional `onnx` dependency:

```bash
pip install onnx
python scripts/make_demo_models.py --out demo_models
```

Try them:

```bash
ovk run demo_models/ovk_classifier.onnx demo_models/sample_red.png
ovk run demo_models/ovk_detector.onnx demo_models/sample_scene.png
ovk ui --models demo_models --open
```
