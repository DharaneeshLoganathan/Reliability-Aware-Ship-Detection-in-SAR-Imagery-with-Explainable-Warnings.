"""Prepare SSDD, HRSID, and background datasets with leakage-safe splits.

Inspects actual layouts automatically (Pascal VOC XML, COCO JSON, or YOLO txt),
preserves official SSDD test partitions wherever detected, checks for exact and
near-duplicate images (within and across SSDD/HRSID), writes YOLO data.yaml,
and saves a 20-image annotated verification montage.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing import (
    IMAGE_EXTS,
    build_inventory_table,
    check_cross_dataset_duplicates,
    convert_coco_json_to_yolo,
    convert_voc_dir_to_yolo,
    find_duplicates,
    infer_scene_group,
    materialize_yolo_split,
    read_yolo_label_file,
    save_annotated_montage,
    save_dataset_manifest,
    split_development_images,
    write_yolo_data_yaml,
)
from src.utils import ensure_dir, get_logger, load_config, resolve_path, set_seed

logger = get_logger("prepare_datasets")


def _find_images(root: Path) -> List[Path]:
    return sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def _is_official_test(img_path: Path, official_test_stems: set[str]) -> bool:
    if img_path.stem in official_test_stems:
        return True
    parts_lower = {pt.lower() for pt in img_path.parts}
    return "test" in parts_lower


def _read_imagesets_test_stems(root: Path) -> set[str]:
    stems: set[str] = set()
    for txt in root.rglob("*test*.txt"):
        if "imagesets" in str(txt).lower():
            for line in txt.read_text(encoding="utf-8", errors="ignore").splitlines():
                tok = line.strip().split()[0] if line.strip() else ""
                if tok:
                    stems.add(Path(tok).stem)
    return stems


def prepare_ssdd(cfg: Dict[str, Any]) -> Dict[str, Any]:
    ssdd_root = resolve_path(cfg["paths"]["ssdd_dir"])
    proc_root = resolve_path(cfg["paths"]["processed_dir"]) / "SSDD"
    tmp_labels = ensure_dir(proc_root / "all_labels")

    images = _find_images(ssdd_root)
    if not images:
        logger.warning("No images found in %s. Place authentic SSDD data there first.", ssdd_root)
        return {"status": "missing", "num_images": 0}

    logger.info("Found %d images in SSDD (%s)", len(images), ssdd_root)

    # Detect and convert annotation format
    xml_files = list(ssdd_root.rglob("*.xml"))
    coco_jsons = [p for p in ssdd_root.rglob("*.json") if "instance" in p.name.lower() or "annot" in p.name.lower() or "coco" in p.name.lower()]
    if xml_files:
        logger.info("Converting %d Pascal VOC XML files to YOLO format...", len(xml_files))
        conv = convert_voc_dir_to_yolo(ssdd_root, ssdd_root, tmp_labels)
        logger.info("VOC conversion: %s", conv)
    elif coco_jsons:
        logger.info("Converting COCO JSON annotation files: %s", [p.name for p in coco_jsons])
        for cj in coco_jsons:
            conv = convert_coco_json_to_yolo(cj, tmp_labels)
            logger.info("COCO conversion (%s): %s", cj.name, conv)
    else:
        logger.info("Assuming native YOLO .txt labels alongside SSDD images.")
        for txt in ssdd_root.rglob("*.txt"):
            if "imagesets" in str(txt).lower() or txt.name.lower() in {"classes.txt", "readme.txt"}:
                continue
            dst = tmp_labels / txt.name
            if not dst.exists():
                dst.write_text(txt.read_text(encoding="utf-8"), encoding="utf-8")

    # Deduplication & corruption check
    dup_info = find_duplicates(images, hamming_threshold=int(cfg["splits"]["duplicate_hamming_threshold"]))
    corrupt_set = set(dup_info["corrupt_images"])
    valid_images = [p for p in images if str(p) not in corrupt_set]

    # Map duplicate groups to consistent group_id so duplicates never leak across splits
    group_map: Dict[str, str] = {}
    for grp_idx, grp in enumerate(dup_info["exact_duplicate_groups"]):
        gid = f"dup_exact_{grp_idx}"
        for path_str in grp:
            group_map[path_str] = gid

    official_test_stems = _read_imagesets_test_stems(ssdd_root)
    test_records: List[Dict[str, Any]] = []
    dev_records: List[Dict[str, Any]] = []
    label_issues: Dict[str, List[str]] = {}

    for p in valid_images:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        h, w = img.shape[:2]
        lbl = tmp_labels / f"{p.stem}.txt"
        _, issues = read_yolo_label_file(lbl)
        if issues:
            label_issues[p.stem] = issues
        rec = {
            "image_path": str(p),
            "label_path": str(lbl) if lbl.exists() else "",
            "width": int(w),
            "height": int(h),
            "group_id": group_map.get(str(p), infer_scene_group(p.stem)),
        }
        if _is_official_test(p, official_test_stems):
            rec["split"] = "test"
            test_records.append(rec)
        else:
            dev_records.append(rec)

    used_fallback_test = False
    if not test_records:
        import random

        used_fallback_test = True
        rng = random.Random(int(cfg["project"]["seed"]))
        dev_sorted = list(dev_records)
        rng.shuffle(dev_sorted)
        n_test = max(1, int(round(len(dev_sorted) * float(cfg["splits"]["fallback_test_ratio"]))))
        test_records = dev_sorted[:n_test]
        for r in test_records:
            r["split"] = "test"
        dev_records = dev_sorted[n_test:]
        logger.warning(
            "No official SSDD test split detected; created deterministic fallback test split (%d images).",
            len(test_records),
        )

    dev_splits = split_development_images(
        dev_records,
        detector_train_ratio=float(cfg["splits"]["dev_detector_train"]),
        detector_val_ratio=float(cfg["splits"]["dev_detector_val"]),
        reliability_train_ratio=float(cfg["splits"]["dev_reliability_train"]),
        reliability_cal_ratio=float(cfg["splits"]["dev_reliability_cal"]),
        seed=int(cfg["project"]["seed"]),
    )

    all_records: List[Dict[str, Any]] = []
    split_counts: Dict[str, int] = {}
    for split_name, recs in {**dev_splits, "test": test_records}.items():
        for r in recs:
            r["split"] = split_name
        materialize_yolo_split(
            recs,
            proc_root / split_name / "images",
            proc_root / split_name / "labels",
        )
        split_counts[split_name] = len(recs)
        all_records.extend(recs)

    data_yaml = write_yolo_data_yaml(
        resolve_path(cfg["paths"]["data_yaml"]),
        train_dir=proc_root / "detector_train" / "images",
        val_dir=proc_root / "detector_val" / "images",
        test_dir=proc_root / "test" / "images",
        class_names=cfg["dataset"]["class_names"],
    )

    inv_df = build_inventory_table(all_records)
    inv_csv = resolve_path(cfg["paths"]["tables_dir"]) / "ssdd_inventory.csv"
    ensure_dir(inv_csv.parent)
    inv_df.to_csv(inv_csv, index=False)

    montage_path = save_annotated_montage(
        dev_splits["detector_train"],
        resolve_path(cfg["paths"]["graphs_dir"]) / "ssdd_sample_20_annotations.png",
        max_images=20,
    )

    return {
        "status": "ready",
        "num_valid_images": len(valid_images),
        "corrupt_images": len(dup_info["corrupt_images"]),
        "exact_duplicate_groups": len(dup_info["exact_duplicate_groups"]),
        "near_duplicate_pairs": len(dup_info["near_duplicate_pairs"]),
        "label_issue_files": len(label_issues),
        "used_fallback_test": used_fallback_test,
        "split_counts": split_counts,
        "data_yaml": str(data_yaml),
        "inventory_csv": str(inv_csv),
        "montage_png": str(montage_path) if montage_path else None,
        "image_paths": valid_images,
    }


def prepare_hrsid(cfg: Dict[str, Any]) -> Dict[str, Any]:
    hrsid_root = resolve_path(cfg["paths"]["hrsid_dir"])
    proc_root = resolve_path(cfg["paths"]["processed_dir"]) / "HRSID"
    lbl_root = ensure_dir(proc_root / "labels")

    images = _find_images(hrsid_root)
    if not images:
        logger.warning("No images found in %s. Place HRSID there for external testing.", hrsid_root)
        return {"status": "missing", "num_images": 0}

    json_files = sorted(hrsid_root.rglob("*.json"))
    for jf in json_files:
        if any(tok in jf.name.lower() for tok in ("train", "test", "val", "hrsid", "ship", "instance")):
            conv = convert_coco_json_to_yolo(jf, lbl_root)
            logger.info("HRSID COCO conversion (%s): %d images, %d boxes", jf.name, conv["converted_images"], conv["total_boxes"])

    return {
        "status": "ready",
        "num_images": len(images),
        "labels_dir": str(lbl_root),
        "image_paths": images,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare SAR datasets with leakage-safe partitions.")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config file.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["project"]["seed"]))

    ssdd_res = prepare_ssdd(cfg)
    hrsid_res = prepare_hrsid(cfg)
    bg_images = _find_images(resolve_path(cfg["paths"]["background_dir"]))

    cross_dup = None
    if ssdd_res.get("image_paths") and hrsid_res.get("image_paths"):
        logger.info("Checking cross-dataset duplicate overlap between SSDD and HRSID...")
        cross_dup = check_cross_dataset_duplicates(
            ssdd_res["image_paths"],
            hrsid_res["image_paths"],
            hamming_threshold=int(cfg["splits"]["duplicate_hamming_threshold"]),
        )
        logger.info(
            "Cross-dataset exact overlaps=%d, near overlaps=%d",
            cross_dup["exact_overlap_count"],
            cross_dup["near_overlap_count"],
        )

    ssdd_summary = {k: v for k, v in ssdd_res.items() if k != "image_paths"}
    hrsid_summary = {k: v for k, v in hrsid_res.items() if k != "image_paths"}

    manifest = {
        "ssdd": ssdd_summary,
        "hrsid": hrsid_summary,
        "background_images": len(bg_images),
        "cross_dataset_duplicates": cross_dup,
    }
    manifest_path = resolve_path(cfg["paths"]["processed_dir"]) / "dataset_manifest.json"
    save_dataset_manifest(manifest, manifest_path)
    logger.info("Saved dataset manifest to %s", manifest_path)


if __name__ == "__main__":
    main()
