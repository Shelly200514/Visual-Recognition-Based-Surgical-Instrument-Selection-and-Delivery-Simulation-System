"""Fine-tune YOLO26n-seg on one frozen scan-ID/coarse-class split."""
from pathlib import Path
import argparse
import json
import os

ROOT = Path(__file__).resolve().parent
PRETRAIN = ROOT / "pretrained"
RUNS = ROOT / "runs"
DATA = ROOT / "datasets"

# Keep Ultralytics settings and local weight caches project-scoped.
os.environ.setdefault("YOLO_CONFIG_DIR", str(PRETRAIN / "ultralytics_config"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("WANDB_MODE", "disabled")

import torch
from ultralytics import YOLO, settings


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["yolo9", "yolo3"], required=True)
    p.add_argument("--dataset", default="prepared_20261223")
    p.add_argument("--name", required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--mask-ratio",type=int,choices=[1,2,4],default=2)
    p.add_argument("--mosaic", type=float, default=0.0)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available")
    if not a.name.isidentifier() or not a.dataset.isidentifier():
        raise ValueError("Use simple folder names")
    PRETRAIN.mkdir(exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    settings.update({"sync": False, "wandb": False, "comet":False,"clearml":False,
                     "dvc":False,"mlflow":False,"raytune":False,"datasets_dir": str(DATA),
                     "weights_dir": str(PRETRAIN), "runs_dir": str(RUNS)})
    run = RUNS / a.name
    yaml = DATA / a.dataset / a.task / "data.yaml"
    if not yaml.is_file():
        raise FileNotFoundError(yaml)
    os.chdir(PRETRAIN)
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(0)
    def require_common_batch(trainer):
        # Ultralytics can automatically halve a first-epoch batch after OOM.
        # A/B/C comparison must not silently diverge in physical batch size.
        if int(trainer.batch_size) != a.batch:
            raise RuntimeError(f"Batch changed from {a.batch} to {trainer.batch_size}; "
                               "choose a common safe batch and restart matched detectors")

    if a.resume:
        last = run / "weights" / "last.pt"
        if not last.is_file():
            raise FileNotFoundError(last)
        model = YOLO(str(last))
        model.add_callback("on_train_epoch_start",require_common_batch)
        # Read the original training args from the checkpoint; no test data is used.
        model.train(resume=True, device=0, workers=a.workers)
    else:
        if run.exists():
            raise FileExistsError(run)
        model = YOLO("yolo26n-seg.pt")
        model.add_callback("on_train_epoch_start",require_common_batch)
        # Match the two segmentation training budgets and augmentations.
        model.train(
            data=str(yaml), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=0,
            workers=a.workers, project=str(RUNS), name=a.name, exist_ok=False,
            seed=20261224, deterministic=True, amp=True, patience=12,
            optimizer="AdamW", lr0=.001, mask_ratio=a.mask_ratio, overlap_mask=True,
            mosaic=a.mosaic, close_mosaic=min(10, max(0, a.epochs-1)) if a.mosaic else 0,
            degrees=10, translate=.05, scale=.20, fliplr=.5,
            hsv_h=.01, hsv_s=.3, hsv_v=.2,
            plots=True, save=True, save_period=5,
        )
    best = run / "weights" / "best.pt"
    results = run / "results.csv"
    if not best.exists() or not results.exists():
        raise RuntimeError("Best checkpoint or training history missing")
    info = {"status": "complete", "task": a.task, "dataset": a.dataset,
            "epochs_requested": a.epochs, "batch_requested": a.batch,
            "imgsz": a.imgsz, "mask_ratio": getattr(model.trainer.args,"mask_ratio",a.mask_ratio),
            "mosaic": getattr(model.trainer.args,"mosaic",a.mosaic),
            "batch_actual": int(getattr(model.trainer,"batch_size",a.batch)),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved(0)/2**20,1),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated(0)/2**20,1),
            "weight": "yolo26n-seg.pt", "resumed": a.resume,
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0), "best_checkpoint": str(best.name)}
    write_json(run / "scrubrelay_run.json", info)
    print("COMPLETE", a.task, best, flush=True)


if __name__ == "__main__":
    main()

