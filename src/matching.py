"""Bounding-box IoU calculation and optimal one-to-one matching utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between two sets of [x1, y1, x2, y2] boxes.

    Returns array of shape ``(len(boxes_a), len(boxes_b))``.
    """
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)

    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter

    iou = np.where(union > 0.0, inter / union, 0.0)
    return iou


def box_area(box: Sequence[float]) -> float:
    """Area of a single [x1, y1, x2, y2] box."""
    return float(max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]))


def box_center(box: Sequence[float]) -> Tuple[float, float]:
    """Center (cx, cy) of a single [x1, y1, x2, y2] box."""
    return (0.5 * float(box[0] + box[2]), 0.5 * float(box[1] + box[3]))


def normalized_center_displacement(
    box_a: Sequence[float],
    box_b: Sequence[float],
    img_width: float,
    img_height: float,
) -> float:
    """Euclidean center shift normalized by image diagonal."""
    ax, ay = box_center(box_a)
    bx, by = box_center(box_b)
    diag = float(np.hypot(max(img_width, 1.0), max(img_height, 1.0)))
    return float(np.hypot(ax - bx, ay - by) / diag)


@dataclass
class MatchResult:
    """Outcome of one-to-one box assignment."""

    matches: List[Tuple[int, int, float]]  # (idx_a, idx_b, iou)
    unmatched_a: List[int]
    unmatched_b: List[int]
    iou_matrix: np.ndarray


def match_boxes_one_to_one(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
    iou_threshold: float = 0.50,
    scores_a: np.ndarray | None = None,
) -> MatchResult:
    """Match two sets of boxes one-to-one maximizing total valid IoU.

    Uses the Hungarian algorithm (linear_sum_assignment) with pairs below
    ``iou_threshold`` disallowed via a large penalty cost. Duplicate predictions
    therefore remain unmatched (and can be explicitly labeled incorrect).
    If ``scores_a`` is provided, a tiny confidence tie-breaker favors matching
    the higher-confidence prediction when IoUs are equal.
    """
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    n_a, n_b = a.shape[0], b.shape[0]
    iou_mat = compute_iou_matrix(a, b)

    if n_a == 0 or n_b == 0:
        return MatchResult(
            matches=[],
            unmatched_a=list(range(n_a)),
            unmatched_b=list(range(n_b)),
            iou_matrix=iou_mat,
        )

    # Penalize pairs below threshold so they are never selected as valid matches.
    invalid_penalty = 1e6
    score_mat = iou_mat.copy()
    if scores_a is not None and len(scores_a) == n_a:
        s = np.asarray(scores_a, dtype=np.float64).reshape(n_a, 1)
        score_mat = score_mat + 1e-4 * s

    cost_mat = np.where(iou_mat >= iou_threshold, -score_mat, invalid_penalty)
    row_ind, col_ind = linear_sum_assignment(cost_mat)

    matches: List[Tuple[int, int, float]] = []
    matched_a = set()
    matched_b = set()
    for r, c in zip(row_ind, col_ind):
        iou_val = float(iou_mat[r, c])
        if iou_val >= iou_threshold:
            matches.append((int(r), int(c), iou_val))
            matched_a.add(int(r))
            matched_b.add(int(c))

    unmatched_a = [i for i in range(n_a) if i not in matched_a]
    unmatched_b = [j for j in range(n_b) if j not in matched_b]

    return MatchResult(
        matches=matches,
        unmatched_a=unmatched_a,
        unmatched_b=unmatched_b,
        iou_matrix=iou_mat,
    )


def match_predictions_to_ground_truth(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    iou_threshold: float = 0.50,
) -> Dict[str, object]:
    """Label YOLO detections against ground truth using one-to-one matching.

    Rules:
    - Matched prediction (IoU >= threshold) -> label 1 (Correct / TP)
    - Unmatched or duplicate prediction      -> label 0 (Incorrect / FP)
    - Unmatched ground-truth box             -> missed ship (FN), tracked separately
    """
    p_boxes = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
    p_scores = np.asarray(pred_scores, dtype=np.float64).reshape(-1)
    g_boxes = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)

    res = match_boxes_one_to_one(
        p_boxes, g_boxes, iou_threshold=iou_threshold, scores_a=p_scores
    )
    labels = np.zeros(len(p_boxes), dtype=np.int32)
    matched_ious = np.zeros(len(p_boxes), dtype=np.float64)
    matched_gt_idx = np.full(len(p_boxes), -1, dtype=np.int32)

    for p_idx, g_idx, iou_val in res.matches:
        labels[p_idx] = 1
        matched_ious[p_idx] = iou_val
        matched_gt_idx[p_idx] = g_idx

    return {
        "labels": labels,
        "matched_ious": matched_ious,
        "matched_gt_idx": matched_gt_idx,
        "tp_count": int(labels.sum()),
        "fp_count": int((labels == 0).sum()),
        "fn_count": int(len(res.unmatched_b)),
        "unmatched_gt_indices": res.unmatched_b,
    }
