"""Extract quality features, fit Isolation Forest, and run 4-version detection consistency.

Strictly respects data partitioning:
- Isolation Forest is fit ONLY on ``detector_train`` image quality features.
- Detection consistency & reliability features are extracted independently
  for ``reliability_train``, ``reliability_cal``, ``test``, ``hrsid``, and
  ``background`` (whichever are present).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.anomaly import UnfamiliarityDetector
from src.consistency import assess_image_consistency
from src.detector import load_yolo_model, predict_batch_cached
from src.lee_filter import generate_enhanced_versions
from src.preprocessing import IMAGE_EXTS, load_gt_boxes_xyxy
from src.quality import extract_quality_features
from src.reliability import build_reliability_dataset
from src.utils import ensure_dir, get_logger, load_config, resolve_path, save_json, set_seed

logger = get_logger("extract_features")


def _list_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted([p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def _extract_quality_table(images: List[Path], cfg: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for p in images:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        feats = extract_quality_features(
            img,
            entropy_bins=int(cfg["quality"]["entropy_bins"]),
            local_window_size=int(cfg["quality"]["local_window_size"]),
        )
        rows.append({"image_id": p.stem, "image_path": str(p), **feats})
    return pd.DataFrame(rows)


def _process_split(
    split_name: str,
    images: List[Path],
    labels_dir: Path | None,
    yolo_model,
    anomaly_model: UnfamiliarityDetector,
    cfg: Dict[str, Any],
    ship_free: bool = False,
) -> None:
    if not images:
        logger.warning("Skipping split '%s' (no images found).", split_name)
        return

    logger.info("Processing split '%s' (%d images)...", split_name, len(images))
    enh_cfg = cfg["enhancement"]
    pred_dir = ensure_dir(resolve_path(cfg["paths"]["predictions_dir"]) / split_name)
    tables_dir = ensure_dir(resolve_path(cfg["paths"]["tables_dir"]))

    # 1. Generate 4 versions in memory per image and extract original quality
    quality_by_image: Dict[str, Dict[str, float]] = {}
    version_items: Dict[str, List[Dict[str, Any]]] = {v: [] for v in enh_cfg["versions"]}
    img_dims: Dict[str, tuple[int, int]] = {}
    gt_by_image: Dict[str, Any] = {}

    for p in images:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        h, w = img.shape[:2]
        img_dims[p.stem] = (w, h)
        quality_by_image[p.stem] = extract_quality_features(
            img,
            entropy_bins=int(cfg["quality"]["entropy_bins"]),
            local_window_size=int(cfg["quality"]["local_window_size"]),
        )
        versions = generate_enhanced_versions(
            img,
            lee_window_size=int(enh_cfg["lee"]["window_size"]),
            lee_noise_variance=enh_cfg["lee"]["noise_variance"],
            clahe_clip_limit=float(enh_cfg["clahe"]["clip_limit"]),
            clahe_tile_grid_size=tuple(enh_cfg["clahe"]["tile_grid_size"]),
            as_bgr=True,
        )
        for ver_name, ver_img in versions.items():
            version_items[ver_name].append({"image_id": p.stem, "image": ver_img})

        if labels_dir is not None and not ship_free:
            lbl_path = labels_dir / f"{p.stem}.txt"
            if lbl_path.exists():
                gt_by_image[p.stem] = load_gt_boxes_xyxy(lbl_path, w, h)

    # 2. Cached 4-version YOLOv8 predictions
    preds_by_version: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for ver_name in enh_cfg["versions"]:
        cache_path = pred_dir / f"preds_{ver_name}.json"
        preds_by_version[ver_name] = predict_batch_cached(
            yolo_model,
            version_items[ver_name],
            cache_path=cache_path,
            conf_threshold=float(cfg["yolo"]["conf_threshold"]),
            iou_nms_threshold=float(cfg["yolo"]["iou_nms_threshold"]),
            imgsz=int(cfg["yolo"]["imgsz"]),
            max_det=int(cfg["yolo"]["max_det"]),
        )

    # 3. Anomaly scores (Isolation Forest trained on detector_train only)
    anomaly_by_image = {
        iid: anomaly_model.score_dict(qf) for iid, qf in quality_by_image.items()
    }

    # 4. Consistency assessment per image
    all_cons_rows: List[Dict[str, object]] = []
    enh_only_all: List[Dict[str, object]] = []
    for iid, (w, h) in img_dims.items():
        dets_by_ver = {v: preds_by_version[v].get(iid, {}).get("detections", []) for v in enh_cfg["versions"]}
        rows, summary = assess_image_consistency(
            dets_by_ver,
            image_width=w,
            image_height=h,
            iou_threshold=float(cfg["matching"]["iou_threshold"]),
            versions=enh_cfg["versions"],
            image_id=iid,
        )
        all_cons_rows.extend(rows)
        enh_only_all.extend(summary["enhancement_only_records"])

    # 5. Merge into reliability CSV (with GT labels if available)
    rel_df = build_reliability_dataset(
        consistency_rows=all_cons_rows,
        quality_by_image=quality_by_image,
        anomaly_by_image=anomaly_by_image,
        gt_boxes_by_image=None if (labels_dir is None and not ship_free) else gt_by_image,
        gt_iou_threshold=float(cfg["matching"]["ground_truth_iou_threshold"]),
        ship_free_images=set(img_dims.keys()) if ship_free else None,
    )
    out_csv = tables_dir / f"reliability_{split_name}.csv"
    rel_df.to_csv(out_csv, index=False)

    q_df = pd.DataFrame([{"image_id": iid, **qf, "anomaly_score": anomaly_by_image[iid]} for iid, qf in quality_by_image.items()])
    q_df.to_csv(tables_dir / f"quality_{split_name}.csv", index=False)
    save_json(enh_only_all, pred_dir / "enhancement_only_detections.json")

    logger.info("Saved %d detection rows to %s (enhancement-only=%d)", len(rel_df), out_csv, len(enh_only_all))


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract quality, Isolation Forest scores, and consistency features.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--weights", default=None, help="Path to YOLOv8 best.pt (defaults to models/best.pt).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["project"]["seed"]))

    weights_path = Path(args.weights) if args.weights else resolve_path(cfg["paths"]["models_dir"]) / "best.pt"
    if not weights_path.exists():
        raise FileNotFoundError(f"Trained YOLOv8 weights not found at {weights_path}. Run train_yolo.py first.")

    proc_ssdd = resolve_path(cfg["paths"]["processed_dir"]) / "SSDD"
    train_imgs = _list_images(proc_ssdd / "detector_train" / "images")
    if not train_imgs:
        raise FileNotFoundError(f"No detector_train images found under {proc_ssdd}. Run prepare_datasets.py first.")

    # Fit Isolation Forest strictly on familiar detector_train images
    logger.info("Fitting Isolation Forest on %d detector_train images...", len(train_imgs))
    train_q_df = _extract_quality_table(train_imgs, cfg)
    tables_dir = ensure_dir(resolve_path(cfg["paths"]["tables_dir"]))
    train_q_df.to_csv(tables_dir / "quality_detector_train.csv", index=False)

    anom = UnfamiliarityDetector(
        feature_names=cfg["anomaly"]["features"],
        n_estimators=int(cfg["anomaly"]["n_estimators"]),
        contamination=cfg["anomaly"]["contamination"],
        random_state=int(cfg["anomaly"]["random_state"]),
    ).fit(train_q_df)
    anom_path = resolve_path(cfg["paths"]["models_dir"]) / "isolation_forest.pkl"
    anom.save(anom_path)
    logger.info("Saved Isolation Forest model to %s", anom_path)

    yolo_model = load_yolo_model(weights_path)

    # SSDD held-out development & test splits
    for split_name in ("reliability_train", "reliability_cal", "test"):
        imgs = _list_images(proc_ssdd / split_name / "images")
        lbls = proc_ssdd / split_name / "labels"
        _process_split(split_name, imgs, lbls, yolo_model, anom, cfg, ship_free=False)

    # External HRSID evaluation set
    hrsid_imgs = _list_images(resolve_path(cfg["paths"]["hrsid_dir"]))
    hrsid_lbls = resolve_path(cfg["paths"]["processed_dir"]) / "HRSID" / "labels"
    _process_split("hrsid", hrsid_imgs, hrsid_lbls if hrsid_lbls.exists() else None, yolo_model, anom, cfg, ship_free=False)

    # 400 verified ship-free HRSID background images
    bg_imgs = _list_images(resolve_path(cfg["paths"]["background_dir"]))
    _process_split("background", bg_imgs, None, yolo_model, anom, cfg, ship_free=True)


if __name__ == "__main__":
    main()
