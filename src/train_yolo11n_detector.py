"""Train YOLO11n as a second detector architecture on the exact same SSDD_YOLO_v2 split.

Validates that our enhancement-aware consistency & backbone-embedding OOD
framework is detector-agnostic (YOLOv8n AND YOLO11n).
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import torch
from ultralytics import YOLO


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    dataset = root / "processed_dataset" / "SSDD_YOLO_v2" / "data.yaml"
    weights_init = root / "yolo11n.pt"
    if not dataset.exists():
        raise FileNotFoundError(dataset)
    if not weights_init.exists():
        raise FileNotFoundError(weights_init)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for fast YOLO11n training.")

    print("GPU:", torch.cuda.get_device_name(0))
    t0 = time.perf_counter()
    model = YOLO(str(weights_init))
    model.train(
        data=str(dataset),
        epochs=60,
        patience=15,
        imgsz=640,
        batch=4,
        device=0,
        workers=0,
        optimizer="AdamW",
        lr0=0.001,
        seed=42,
        deterministic=True,
        amp=True,
        project=str(root / "results" / "training"),
        name="baseline_yolo11n",
        exist_ok=True,
        plots=True,
        save=True,
        val=True,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    best_src = Path(model.trainer.save_dir) / "weights" / "best.pt"
    dst = root / "models" / "baseline_yolo11n.pt"
    shutil.copy2(best_src, dst)

    # Evaluate on SSDD official test & HRSID external test
    best = YOLO(str(dst))
    ssdd_m = best.val(data=str(dataset), split="test", imgsz=640, batch=4, device=0, workers=0, verbose=False)
    hrsid_yaml = root / "processed_dataset" / "HRSID_YOLO_external" / "data.yaml"
    hrsid_m = best.val(data=str(hrsid_yaml), split="test", imgsz=640, batch=4, device=0, workers=0, verbose=False)

    report = {
        "model": "YOLO11n",
        "elapsed_seconds": elapsed,
        "best_weights": str(dst),
        "ssdd_test": {
            "precision": float(ssdd_m.box.mp),
            "recall": float(ssdd_m.box.mr),
            "mAP50": float(ssdd_m.box.map50),
            "mAP50_95": float(ssdd_m.box.map),
        },
        "hrsid_external": {
            "precision": float(hrsid_m.box.mp),
            "recall": float(hrsid_m.box.mr),
            "mAP50": float(hrsid_m.box.map50),
            "mAP50_95": float(hrsid_m.box.map),
        },
    }
    out_dir = root / "results" / "q1_upgrade"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "yolo11n_detection_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nYOLO11N TRAINING & EVAL COMPLETE:")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
