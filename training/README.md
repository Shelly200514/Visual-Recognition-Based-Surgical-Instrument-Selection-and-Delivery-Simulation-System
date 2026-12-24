# ScrubRelay training

The three comparison pipelines share the same frozen synthetic data partitions:

- A: direct YOLO26n-seg, nine scan IDs.
- B: three-class YOLO26n-seg + ImageNet-pretrained ResNet18.
- C: the same three-class YOLO26n-seg checkpoint + ImageNet-pretrained DeiT-Tiny.

No test data is passed to a trainer. The ground-truth classification crops use the same image split and the square crop function in training/export_datasets.py. The end-to-end evaluator uses predicted boxes/masks, not ground-truth crops. Coarse detector weights are reused, not trained twice.

## Environment
For Windows x64 / Python 3.12 and a compatible NVIDIA driver, create a separate training/.venv environment. Install an appropriate CUDA-enabled PyTorch wheel from the official PyTorch package index first. The tested environment uses torch 2.11.0+cu128, torchvision 0.26.0+cu128, ultralytics 8.4.254 and timm 1.0.32. CPU rendering continues to use the existing MuJoCo environment.

The training scripts keep model caches, Ultralytics settings and downloaded pretrained weights under training/pretrained. Downloaded assets and all generated training data/checkpoints remain local and are not part of the source release. See weight_manifest.json for the observed pretrained asset hashes and upstream source links.

## Commands (run inside project root)

    training\.venv\Scripts\python.exe training\run_pipeline.py --phase smoke --workers 0
    training\.venv\Scripts\python.exe training\run_pipeline.py --phase smoke --only yolo --tag _b4 --yolo-batch 4 --workers 0
    training\.venv\Scripts\python.exe training\run_pipeline.py --phase smoke --only yolo --tag _r1_b2 --yolo-batch 2 --mask-ratio 1 --workers 0
    training\.venv\Scripts\python.exe training\run_pipeline.py --phase formal --dataset prepared_centered_20261223 --imgsz 960 --yolo-batch 2 --cls-batch 32 --workers 2 --mask-ratio 1 --mosaic 0

Formal data uses centered polygon coordinates from training/center_labels.py; original images/classification crops and split membership are unchanged. Both formal detectors use batch 2 and mask_ratio 1 to retain full-resolution mask supervision. Full-resolution batch 4 smoke had only ~844 MiB VRAM spare; batch 2 is more conservative. Mosaic is disabled identically to avoid combining already dense synthetic scenes (up to 9 tools per source frame) and changing their scene distribution; remaining geometric/color augmentations are retained. These are data fidelity and GPU memory decisions, not tuned on held-out test outcomes. Smoke data are deliberately small and are only used to check runtime and memory, never to claim model performance.

A pipeline runs one process at a time on the GPU. Its Windows lock prevents competing pipeline instances. All stdout/stderr are written per model in training/runs/pipeline_logs. Stage status is saved atomically in training/runs/pipeline_status.json and phase-specific status files.

Resume a failed or interrupted formal pipeline with the same arguments and --resume. Completed stages with verified checkpoint markers are skipped. An existing incomplete run without a usable last checkpoint is preserved instead of silently overwritten. To intentionally start a separate fresh experiment, use a different --tag; update evaluation checkpoint paths accordingly. A changed configuration requires a new run rather than resuming it.

## Formal run artifacts

    training/runs/exp_yolo9/weights/best.pt
    training/runs/exp_yolo3/weights/best.pt
    training/runs/exp_resnet18/best.pt
    training/runs/exp_deit_tiny/best.pt

The segmentation scripts save results.csv, args.yaml, best/last weights and completion metadata. The classifier scripts save config.json, history.json, best/last weights and completion metadata; best is selected on validation accuracy. Classifier checkpoints have model, classes, state_dict, epoch and validation accuracy. Resume uses a last checkpoint containing optimizer/scheduler/scaler state.

Both detectors use the same resolution, batch, seed, optimizer, train/validation budget, loss-mask ratio and augmentation policy. The classifiers likewise share image resolution, crop source, optimizer, augmentation and validation selection rule. Early stopping can produce different actual epoch counts and must be reported.

