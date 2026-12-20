"""Enhancement-aware detection consistency assessment (primary research module).

Given YOLOv8 detections on four aligned versions of the same SAR image
(``original``, ``lee``, ``clahe``, ``lee_clahe``), this module uses the
original-image detections as reference candidates, performs one-to-one
IoU-based matching against each enhanced version, and extracts consistency
features for downstream reliability modeling.

Enhancement-only detections (appearing in enhanced versions without matching
any original-image detection) are tracked explicitly and kept separate from
the original-image reliability table.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.matching import box_area, match_boxes_one_to_one, normalized_center_displacement

DEFAULT_VERSIONS: Tuple[str, ...] = ("original", "lee", "clahe", "lee_clahe")


def _extract_arrays(dets: Sequence[Dict[str, float]] | Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize detection list or dict into (boxes [N,4], confs [N])."""
    if isinstance(dets, dict):
        boxes = np.asarray(dets.get("boxes", []), dtype=np.float64).reshape(-1, 4)
        confs = np.asarray(dets.get("scores", dets.get("conf", [])), dtype=np.float64).reshape(-1)
        return boxes, confs
    if not dets:
        return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    boxes = np.asarray([d["xyxy"] for d in dets], dtype=np.float64).reshape(-1, 4)
    confs = np.asarray([d["conf"] for d in dets], dtype=np.float64).reshape(-1)
    return boxes, confs


def assess_image_consistency(
    detections_by_version: Dict[str, Sequence[Dict[str, float]] | Dict[str, np.ndarray]],
    image_width: int,
    image_height: int,
    iou_threshold: float = 0.50,
    versions: Sequence[str] = DEFAULT_VERSIONS,
    image_id: str = "",
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Compute per-detection consistency features and image-level summary.

    Treatment of unmatched detections
    ---------------------------------
    When a reference (original-image) detection disappears in an enhanced view:
    - Its confidence contribution for that view is recorded as ``0.0`` when
      computing ``conf_mean``, ``conf_std``, and ``conf_max_diff`` (explicitly
      penalizing disappearance across versions).
    - Its IoU for missing views is recorded as ``0.0`` in ``mean_iou`` (averaged
      across the 3 enhanced views), while ``mean_iou_matched`` tracks overlap
      among matched views only.
    - Center displacement and relative box-area change are computed across
      matched enhanced views (defaulting to ``0.0`` if matched in none).
    """
    if "original" not in versions:
        raise ValueError("versions must include 'original' as reference.")

    enhanced_versions = [v for v in versions if v != "original"]
    n_versions = len(versions)
    img_area = float(max(image_width, 1) * max(image_height, 1))

    orig_boxes, orig_confs = _extract_arrays(detections_by_version.get("original", []))
    n_orig = len(orig_boxes)

    # Match each enhanced version against original detections
    version_match_maps: Dict[str, Dict[int, Tuple[int, float]]] = {}
    enhancement_only_counts: Dict[str, int] = {}
    enhancement_only_records: List[Dict[str, object]] = []

    for ver in enhanced_versions:
        ver_boxes, ver_confs = _extract_arrays(detections_by_version.get(ver, []))
        res = match_boxes_one_to_one(
            orig_boxes, ver_boxes, iou_threshold=iou_threshold, scores_a=orig_confs
        )
        version_match_maps[ver] = {o_idx: (v_idx, iou_val) for o_idx, v_idx, iou_val in res.matches}
        enhancement_only_counts[ver] = len(res.unmatched_b)
        for u_idx in res.unmatched_b:
            enhancement_only_records.append(
                {
                    "image_id": image_id,
                    "version": ver,
                    "xyxy": ver_boxes[u_idx].tolist(),
                    "conf": float(ver_confs[u_idx]),
                }
            )

    total_enhancement_only = int(sum(enhancement_only_counts.values()))
    records: List[Dict[str, object]] = []

    for o_idx in range(n_orig):
        ref_box = orig_boxes[o_idx]
        ref_conf = float(orig_confs[o_idx])
        ref_area = box_area(ref_box)
        rel_area_img = ref_area / img_area

        per_ver_conf: Dict[str, float] = {"original": ref_conf}
        per_ver_iou: Dict[str, float] = {}
        matched_displacements: List[float] = []
        matched_area_changes: List[float] = []
        matched_ious: List[float] = []
        missing_versions: List[str] = []

        present_count = 1  # Present in 'original'
        for ver in enhanced_versions:
            ver_boxes, ver_confs = _extract_arrays(detections_by_version.get(ver, []))
            match_info = version_match_maps[ver].get(o_idx)
            if match_info is not None:
                v_idx, iou_val = match_info
                present_count += 1
                v_box = ver_boxes[v_idx]
                v_conf = float(ver_confs[v_idx])
                per_ver_conf[ver] = v_conf
                per_ver_iou[ver] = float(iou_val)
                matched_ious.append(float(iou_val))
                matched_displacements.append(
                    normalized_center_displacement(ref_box, v_box, image_width, image_height)
                )
                v_area = box_area(v_box)
                area_change = abs(v_area - ref_area) / max(ref_area, 1e-6)
                matched_area_changes.append(float(area_change))
            else:
                per_ver_conf[ver] = 0.0
                per_ver_iou[ver] = 0.0
                missing_versions.append(ver)

        conf_values = np.asarray([per_ver_conf[v] for v in versions], dtype=np.float64)
        all_enhanced_ious = np.asarray([per_ver_iou[v] for v in enhanced_versions], dtype=np.float64)

        persistence = float(present_count / n_versions)
        conf_mean = float(np.mean(conf_values))
        conf_std = float(np.std(conf_values))
        conf_max_diff = float(np.max(conf_values) - np.min(conf_values))
        mean_iou = float(np.mean(all_enhanced_ious)) if len(all_enhanced_ious) > 0 else 1.0
        mean_iou_matched = float(np.mean(matched_ious)) if matched_ious else 0.0
        box_displacement = float(np.mean(matched_displacements)) if matched_displacements else 0.0
        rel_area_change = float(np.mean(matched_area_changes)) if matched_area_changes else 0.0
        missing_count = int(len(missing_versions))

        record: Dict[str, object] = {
            "image_id": image_id,
            "detection_id": o_idx,
            "x1": float(ref_box[0]),
            "y1": float(ref_box[1]),
            "x2": float(ref_box[2]),
            "y2": float(ref_box[3]),
            "confidence": ref_conf,
            "relative_box_area": float(rel_area_img),
            "persistence": persistence,
            "conf_mean": conf_mean,
            "conf_std": conf_std,
            "conf_max_diff": conf_max_diff,
            "mean_iou": mean_iou,
            "mean_iou_matched": mean_iou_matched,
            "box_displacement": box_displacement,
            "relative_box_area_change": rel_area_change,
            "missing_count": missing_count,
            "enhancement_only_count": total_enhancement_only,
            "missing_versions": ",".join(missing_versions),
        }
        for v in versions:
            record[f"conf_{v}"] = float(per_ver_conf[v])
        for v in enhanced_versions:
            record[f"iou_{v}"] = float(per_ver_iou[v])
            record[f"detected_{v}"] = int(v not in missing_versions)

        records.append(record)

    summary: Dict[str, object] = {
        "image_id": image_id,
        "num_original_detections": n_orig,
        "enhancement_only_counts": enhancement_only_counts,
        "total_enhancement_only": total_enhancement_only,
        "enhancement_only_records": enhancement_only_records,
        "mean_persistence": float(np.mean([r["persistence"] for r in records])) if records else None,
    }
    return records, summary
