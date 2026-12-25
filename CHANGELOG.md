# Changelog

## v0.4.0 — 2026-12-25

- Completed all four formal fine-tuning runs (two 50-epoch detectors and two 30-epoch classifiers), followed by one frozen 450-frame held-out comparison.
- Added checkpoint provenance gate and measured A/B/C results: 1548 ground-truth instances, end-to-end success 95.80% / 97.22% / 96.83%.
- Added structured Chinese results report, per-class/size metrics, paired frame uncertainty, latency and localization coverage. The report script checks completed real runs before export.
- Offline real-result viewer generated and 18 demo unit tests passed. Added CPU MuJoCo camera demo and validated two real validation layouts (ten states), target highlight, moved/hidden/restored object refresh and identical B/C masks/coordinates. GUI keyboard controls not manually tested. Raw data, weights, detailed predictions and local environments remain local.
- The scope is synthetic visual perception only; no clinical or physical-grasp claim.

## v0.3.1 — 2026-12-24

- Corrected YOLO polygon coordinates for pixel-center rasterization, with identical splits and source data.
- Added GPU training and resume pipeline for two detectors and two classifiers; four smoke tests passed.
- Added frozen held-out evaluation protocol, metrics and offline demo viewer; CPU and adapter smoke checks passed.
- Source milestone only: formal training in progress; no final comparison results or weights included.

## v0.3.0 — 2026-12-23

- Exported identical YOLO 9/3-class segmentation splits and 10,428 fine-grained crops.
- Audited every polygon against pixel masks and verified labels/crops across splits.
- Model training pending.

## v0.2.0 — 2026-12-23

- Nine scan meshes, independent visual scene, reproducible structured RGB-D capture.
- 3000 unique RGB-D and full instance-mask frames validated; 70/15/15 split.
- 10428 instances, balanced classes. Model training and evaluation pending.
- Alpha demonstration retained with original limitations.

## v0.1.0-alpha

- Historical G1 kinematic demonstration.
