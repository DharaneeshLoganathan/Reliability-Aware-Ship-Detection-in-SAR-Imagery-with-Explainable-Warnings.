"""Train YOLOv8 baseline detector on the prepared SSDD partition."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detector import train_yolov8
from src.utils import ensure_dir, get_logger, load_config, resolve_path, save_json, set_seed

logger = get_logger("train_yolo")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8 baseline on SAR dataset.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs (e.g., 2 for smoke test).")
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--name", default="sar_baseline")
    parser.add_argument("--device", default=None, help="Force 'cpu' or GPU index '0'.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["yolo"]["seed"]))
    data_yaml = resolve_path(cfg["paths"]["data_yaml"])
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"data.yaml not found at {data_yaml}. Run scripts/prepare_datasets.py first."
        )

    epochs = args.epochs if args.epochs is not None else int(cfg["yolo"]["epochs"])
    batch = args.batch if args.batch is not None else int(cfg["yolo"]["batch"])

    summary = train_yolov8(
        data_yaml=data_yaml,
        model_name=cfg["yolo"]["model_name"],
        epochs=epochs,
        imgsz=int(cfg["yolo"]["imgsz"]),
        batch=batch,
        optimizer=cfg["yolo"]["optimizer"],
        patience=int(cfg["yolo"]["patience"]),
        seed=int(cfg["yolo"]["seed"]),
        project=resolve_path("runs"),
        name=args.name,
        workers=int(cfg["yolo"]["workers"]),
        device=args.device,
    )

    best_src = Path(summary["best_weights"])
    if best_src.exists() and args.name != "smoke_test":
        models_dir = ensure_dir(resolve_path(cfg["paths"]["models_dir"]))
        shutil.copy2(best_src, models_dir / "best.pt")
        logger.info("Copied best checkpoint to %s", models_dir / "best.pt")

    out_path = resolve_path(cfg["paths"]["metrics_dir"]) / f"yolo_train_{args.name}.json"
    save_json(summary, out_path)
    logger.info("Training summary saved to %s", out_path)


if __name__ == "__main__":
    main()
