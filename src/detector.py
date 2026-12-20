"""YOLOv8 baseline wrapper: training, cached inference, evaluation, and profiling."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from src.lee_filter import ensure_3channel_bgr
from src.utils import ensure_dir, get_logger, load_json, save_json

logger = get_logger("detector")


def get_best_device() -> str | int:
    """Return GPU index 0 if CUDA is available, else 'cpu'."""
    try:
        import torch

        if torch.cuda.is_available():
            return 0
    except Exception:
        pass
    return "cpu"


def load_yolo_model(weights_path: str | Path = "yolov8n.pt"):
    """Load an Ultralytics YOLO model checkpoint."""
    from ultralytics import YOLO

    return YOLO(str(weights_path))


def train_yolov8(
    data_yaml: str | Path,
    model_name: str = "yolov8n.pt",
    epochs: int = 80,
    imgsz: int = 640,
    batch: int = 8,
    optimizer: str = "AdamW",
    patience: int = 15,
    seed: int = 42,
    project: str | Path = "runs",
    name: str = "sar_baseline",
    workers: int = 2,
    device: str | int | None = None,
) -> Dict[str, Any]:
    """Train YOLOv8 on a prepared YOLO data.yaml configuration."""
    chosen_device = get_best_device() if device is None else device
    logger.info(
        "Starting YOLOv8 training | model=%s epochs=%d imgsz=%d batch=%d device=%s seed=%d",
        model_name,
        epochs,
        imgsz,
        batch,
        chosen_device,
        seed,
    )
    model = load_yolo_model(model_name)
    start = time.perf_counter()
    results = model.train(
        data=str(Path(data_yaml).resolve()),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        optimizer=optimizer,
        patience=patience,
        seed=seed,
        device=chosen_device,
        project=str(Path(project).resolve()),
        name=name,
        workers=workers,
        exist_ok=True,
    )
    elapsed_sec = time.perf_counter() - start
    save_dir = Path(results.save_dir)
    return {
        "save_dir": str(save_dir),
        "best_weights": str(save_dir / "weights" / "best.pt"),
        "last_weights": str(save_dir / "weights" / "last.pt"),
        "elapsed_seconds": round(elapsed_sec, 2),
        "device": str(chosen_device),
    }


def predict_single_image(
    model,
    image: np.ndarray | str | Path,
    conf_threshold: float = 0.25,
    iou_nms_threshold: float = 0.50,
    imgsz: int = 640,
    max_det: int = 300,
    device: str | int | None = None,
) -> Dict[str, Any]:
    """Run YOLOv8 inference on a single image array or path and time it."""
    if isinstance(image, np.ndarray):
        inp = ensure_3channel_bgr(image)
        img_h, img_w = inp.shape[:2]
    else:
        import cv2

        arr = cv2.imread(str(image), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise IOError(f"Could not read image: {image}")
        inp = ensure_3channel_bgr(arr)
        img_h, img_w = inp.shape[:2]

    chosen_device = get_best_device() if device is None else device
    peak_gpu_mb = None
    try:
        import torch

        if torch.cuda.is_available() and chosen_device != "cpu":
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass

    t0 = time.perf_counter()
    results = model.predict(
        source=inp,
        conf=conf_threshold,
        iou=iou_nms_threshold,
        imgsz=imgsz,
        max_det=max_det,
        device=chosen_device,
        verbose=False,
    )
    inference_ms = (time.perf_counter() - t0) * 1000.0

    try:
        import torch

        if torch.cuda.is_available() and chosen_device != "cpu":
            peak_gpu_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
    except Exception:
        pass

    detections: List[Dict[str, Any]] = []
    if results and len(results) > 0 and results[0].boxes is not None:
        boxes_obj = results[0].boxes
        xyxy = boxes_obj.xyxy.detach().cpu().numpy()
        confs = boxes_obj.conf.detach().cpu().numpy()
        clss = boxes_obj.cls.detach().cpu().numpy()
        for box, c, cls_id in zip(xyxy, confs, clss):
            detections.append(
                {
                    "xyxy": [float(v) for v in box],
                    "conf": float(c),
                    "cls": int(cls_id),
                }
            )

    return {
        "width": int(img_w),
        "height": int(img_h),
        "detections": detections,
        "inference_ms": float(inference_ms),
        "peak_gpu_mb": peak_gpu_mb,
    }


def predict_batch_cached(
    model,
    image_items: Sequence[Dict[str, Any]],
    cache_path: str | Path,
    conf_threshold: float = 0.25,
    iou_nms_threshold: float = 0.50,
    imgsz: int = 640,
    max_det: int = 300,
    overwrite: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Run inference over image items with JSON caching to avoid duplicate compute.

    Each item must contain ``image_id`` and either ``image_path`` or ``image``.
    """
    cache_file = Path(cache_path)
    if cache_file.exists() and not overwrite:
        logger.info("Loading cached predictions from %s", cache_file)
        return load_json(cache_file)

    ensure_dir(cache_file.parent)
    preds: Dict[str, Dict[str, Any]] = {}
    for item in image_items:
        img_id = str(item["image_id"])
        src = item["image"] if "image" in item else item["image_path"]
        preds[img_id] = predict_single_image(
            model=model,
            image=src,
            conf_threshold=conf_threshold,
            iou_nms_threshold=iou_nms_threshold,
            imgsz=imgsz,
            max_det=max_det,
        )
    save_json(preds, cache_file)
    logger.info("Saved %d image predictions to %s", len(preds), cache_file)
    return preds
