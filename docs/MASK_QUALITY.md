# Training-label fidelity: native pixel masks vs YOLO polygons

**Scope.** This is label fidelity, not model performance or clinical validation. Source: `dataset_20261223` (960 × 720, one visible instance at most per scan ID per frame) and `prepared_20261223`. New, non-destructive revision: `prepared_centered_20261223`. No held-out test images or masks were scored. Across all splits, the converter mechanically verifies dimensions, source fine/coarse polygon equality, class mapping, normalized bounds, serialization precision, saved rows and crop counts. Fine and coarse use the same adjusted geometry. Old label caches and old quality reports are not copied. Files in either hardlinked image tree must be treated as read-only.

## Why the native export audit was not enough

The original export audited serialized points with rounding and polygon fill at full resolution. Ultralytics 8.4.254 uses a different path: `YOLODataset.update_labels_info` resamples segment edges, `LetterBox` transforms the coordinates, `Format` uses integer conversion (truncation), polygon fill and resizing to the training mask grid. With overlap enabled, the smaller instance wins on overlapping pixels. These are different from rounding the original contour vertices. In particular, interpolated coordinates just below integers can lose a pixel, substantial for a hairline tweezer. Two defects must be distinguished: **contour pixel alignment** and **loss of native resolution when downsampling**.

### Baseline: all 450 validation scenes, 1,578 instances

No random geometry; centered letterbox to 960 × 960. Exercised actual training-mode overlap rasterization, `mask_ratio=2`, independently of model inference. ID map decoded by actual sorted instance order. Grid IoU compares against the native raw binary mask downsampled by the same OpenCV resize; restored IoU upsamples the resulting binary prediction label with nearest neighbor and compares to the original 960 × 720 mask. Each instance gets equal weight.

| Scan ID | n | mean grid IoU | 5th percentile | mean restored IoU |
|---|---:|---:|---:|---:|
|054|176|.9403|.7879|.7766|
|058|175|.9774|.9274|.9189|
|062|176|.9685|.8953|.8726|
|063|175|.9575|.9092|.8334|
|071|175|.9615|.9112|.8509|
|079|176|.9590|.9003|.8393|
|093|175|.9119|.6935|.6706|
|095|175|.9396|.7939|.7672|
|098|175|.9408|.7673|.7742|
|All|1578|.9507|.8352|.8115|

203 instances had grid IoU <.90. Lowest: scan 093, frame 000049, 386 native foreground pixels, grid IoU .4830. Smallest area quartile (395) averaged .9209; multi-ring cases (982) averaged .9475. Across 1,032 enclosed scissor holes of at least 16 native pixels, restored masks retained on average 93.64% of hole-interior background pixels (each hole weighted equally). This is hole-background retention, not proof that every hole stayed topologically enclosed.

### Corrected revision

Place each integer contour vertex at the source pixel center: `((x + 0.5) / W, (y + 0.5) / H)`. This is an explicit paired coordinate convention for **this exporter and parser**, not a universal fix for arbitrary YOLO input. The independent converter refuses non-grid-aligned or already-centered input. Raw PNG ground truth and classification crops remain unchanged.

| Condition | Grid IoU mean | Grid IoU p05 | Restored/original IoU mean |
|---|---:|---:|---:|
| Original, ratio 1 | .9466 | .8202 | .9466 |
| Original, ratio 2 | .9561 | .8622 | .8137 |
| Centered, ratio 1 | .9995 | .9976 | .9995 |
| Centered, ratio 2 | .9992 | .9934 | .8305 |

Validation, every fourth frame from sorted manifest, 113 frames/384 instances, no random geometry. On scan 093 at ratio 2, mean grid IoU improved from .9300 to approximately .999 on this subset. The half-resolution labels still lose native fine details: do not compare IoU from different grids as though denominators were identical.

**Training-only augmented regression:** 24 frames sampled every 90th index; actual Ultralytics RandomPerspective (10° max rotation, ±5% translation, ±20% scale) and alternating horizontal flip; identical geometric transform parameters applied to raw ID masks with nearest-neighbor warp. 71 surviving instances. Relative to original, centered labels improved ratio-1 native IoU from .8152 to .9301 (p05 .5770 to .8615); ratio-2 grid IoU .8413 to .9411, restored IoU .7696 to .8160. Differences with a nearest-neighbor bitmap warp after arbitrary angles are expected. This is not a mosaic or an all-augmentations audit.

## Reproduce (Windows PowerShell, from project root)

```powershell
# Read-only checks, CPU; never reads held-out test masks.
.\training\.venv\Scripts\python.exe -B training\center_labels.py audit --split train --stride 90 --affine
.\training\.venv\Scripts\python.exe -B training\center_labels.py audit --split val --stride 4
# Use --stride 1 for all validation scenes.
# One-time build; refuses existing destination and partial staging directories.
.\training\.venv\Scripts\python.exe -B training\center_labels.py build
```

**Training/acceptance:** Use the same immutable labeled version, spatial resolution, mask ratio and fixed test protocol for all three pipelines. Prefer ratio 1 if throughput and memory are acceptable for both YOLO variants; otherwise report ratio 2 and its separately measured quantization cost. Check the new manifest before selecting the dataset. Treat high-percentile contour errors as a reason to inspect thin classes even if the dataset-wide mean is good. Do not interpret rasterization fidelity as achieved network IoU, or change preprocessing after inspecting test results.


