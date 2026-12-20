"""Evaluation metrics, image-level bootstrap CIs, and 300 DPI publication figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.calibration import compute_brier, compute_ece
from src.matching import match_predictions_to_ground_truth
from src.utils import ensure_dir


# ---------------------------------------------------------------------------
# Detection & Reliability Metrics
# ---------------------------------------------------------------------------

def compute_detection_counts_and_prf(
    preds_by_image: Dict[str, Dict[str, Any]],
    gt_boxes_by_image: Dict[str, np.ndarray],
    iou_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute image-aggregated TP, FP, FN, Precision, Recall, F1, and mean inference ms."""
    tp = fp = fn = 0
    inf_times: List[float] = []

    all_ids = sorted(set(preds_by_image.keys()).union(gt_boxes_by_image.keys()))
    for img_id in all_ids:
        pred_entry = preds_by_image.get(img_id, {"detections": []})
        dets = pred_entry.get("detections", [])
        if "inference_ms" in pred_entry and pred_entry["inference_ms"] is not None:
            inf_times.append(float(pred_entry["inference_ms"]))
        p_boxes = np.asarray([d["xyxy"] for d in dets], dtype=np.float64).reshape(-1, 4) if dets else np.zeros((0, 4))
        p_scores = np.asarray([d["conf"] for d in dets], dtype=np.float64).reshape(-1) if dets else np.zeros((0,))
        g_boxes = gt_boxes_by_image.get(img_id, np.zeros((0, 4), dtype=np.float64))

        res = match_predictions_to_ground_truth(p_boxes, p_scores, g_boxes, iou_threshold=iou_threshold)
        tp += int(res["tp_count"])
        fp += int(res["fp_count"])
        fn += int(res["fn_count"])

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_inference_ms": float(np.mean(inf_times)) if inf_times else None,
        "num_images": len(all_ids),
    }


def compute_risk_coverage_curve(
    y_true: np.ndarray,
    reliability_scores: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute risk-coverage curve (selective prediction) and AURC.

    Sorts detections from most reliable to least reliable. At coverage c, risk
    is the fraction of *incorrect* detections (y_true == 0) among the top c
    fraction of accepted detections. Lower AURC is better.
    """
    yt = np.asarray(y_true, dtype=np.int32).ravel()
    rs = np.asarray(reliability_scores, dtype=np.float64).ravel()
    if len(yt) == 0:
        return np.array([]), np.array([]), float("nan")

    order = np.argsort(-rs)  # descending reliability
    errors_sorted = (yt[order] == 0).astype(np.float64)
    n = len(errors_sorted)
    coverages = np.arange(1, n + 1, dtype=np.float64) / n
    risks = np.cumsum(errors_sorted) / np.arange(1, n + 1, dtype=np.float64)
    # Use np.trapezoid (NumPy 2.x) with fallback to np.trapz
    trap_fn = getattr(np, "trapezoid", None) or np.trapz
    aurc = float(trap_fn(risks, coverages))
    return coverages, risks, aurc


def compute_warning_metrics(
    y_true: np.ndarray,
    reliability_scores: np.ndarray,
    warning_threshold: float,
) -> Dict[str, float]:
    """Evaluate warning recall/precision where warning means score < warning_threshold.

    Positive warning event = actual incorrect detection (y_true == 0).
    """
    yt = np.asarray(y_true, dtype=np.int32).ravel()
    rs = np.asarray(reliability_scores, dtype=np.float64).ravel()
    if len(yt) == 0:
        return {
            "warning_recall": float("nan"),
            "warning_precision": float("nan"),
            "accepted_error_rate": float("nan"),
            "coverage": float("nan"),
        }

    flagged = rs < warning_threshold
    actual_err = yt == 0

    tp_w = int((flagged & actual_err).sum())
    fp_w = int((flagged & ~actual_err).sum())
    fn_w = int((~flagged & actual_err).sum())

    accepted = ~flagged
    accepted_err_rate = float(actual_err[accepted].mean()) if accepted.any() else 0.0

    return {
        "warning_recall": float(tp_w / (tp_w + fn_w)) if (tp_w + fn_w) > 0 else float("nan"),
        "warning_precision": float(tp_w / (tp_w + fp_w)) if (tp_w + fp_w) > 0 else float("nan"),
        "accepted_error_rate": accepted_err_rate,
        "coverage": float(accepted.mean()),
        "flagged_count": int(flagged.sum()),
        "total_errors": int(actual_err.sum()),
    }


def compute_reliability_metrics(
    y_true: np.ndarray,
    scores_correct: np.ndarray,
    n_bins: int = 10,
    warning_threshold: float | None = None,
) -> Dict[str, Any]:
    """Compute full suite of correctness & error-detection reliability metrics."""
    yt = np.asarray(y_true, dtype=np.int32).ravel()
    sc = np.clip(np.asarray(scores_correct, dtype=np.float64).ravel(), 0.0, 1.0)
    y_err = 1 - yt
    score_err = 1.0 - sc

    has_both = len(np.unique(yt)) == 2
    auroc = float(roc_auc_score(yt, sc)) if has_both else float("nan")
    auprc_err = float(average_precision_score(y_err, score_err)) if has_both else float("nan")
    brier = compute_brier(yt, sc)
    ece, _ = compute_ece(yt, sc, n_bins=n_bins)
    _, _, aurc = compute_risk_coverage_curve(yt, sc)

    metrics: Dict[str, Any] = {
        "n_detections": int(len(yt)),
        "error_rate": float(y_err.mean()) if len(y_err) else float("nan"),
        "auroc": auroc,
        "error_auprc": auprc_err,
        "brier": brier,
        "ece": ece,
        "aurc": aurc,
    }
    if warning_threshold is not None:
        metrics.update(compute_warning_metrics(yt, sc, warning_threshold=warning_threshold))
    return metrics


def compute_background_false_alarm_metrics(
    bg_df: pd.DataFrame,
    score_col: str,
    warning_threshold: float,
    high_conf_threshold: float = 0.70,
    total_bg_images: int | None = None,
) -> Dict[str, Any]:
    """Evaluate false alarms on verified ship-free background SAR images (Experiment 6)."""
    if bg_df.empty:
        return {
            "total_bg_images": int(total_bg_images or 0),
            "total_false_detections": 0,
            "images_with_false_alarms": 0,
            "false_alarms_per_image": 0.0,
            "flagged_false_detections": 0,
            "high_conf_false_detections": 0,
            "high_conf_flagged": 0,
            "remaining_accepted_false_alarms": 0,
        }

    n_imgs = int(total_bg_images if total_bg_images is not None else bg_df["image_id"].nunique())
    scores = bg_df[score_col].to_numpy(dtype=np.float64)
    confs = bg_df["confidence"].to_numpy(dtype=np.float64)
    flagged = scores < warning_threshold
    high_conf = confs >= high_conf_threshold

    return {
        "total_bg_images": n_imgs,
        "total_false_detections": int(len(bg_df)),
        "images_with_false_alarms": int(bg_df["image_id"].nunique()),
        "false_alarms_per_image": float(len(bg_df) / max(n_imgs, 1)),
        "flagged_false_detections": int(flagged.sum()),
        "flag_rate": float(flagged.mean()),
        "high_conf_false_detections": int(high_conf.sum()),
        "high_conf_flagged": int((high_conf & flagged).sum()),
        "remaining_accepted_false_alarms": int((~flagged).sum()),
    }


def image_level_bootstrap_ci(
    df: pd.DataFrame,
    score_col: str,
    target_col: str = "correctness_label",
    group_col: str = "group_id",
    metric_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute image/scene-level cluster bootstrap confidence interval for a scalar metric."""
    if metric_fn is None:
        def metric_fn(yt: np.ndarray, sc: np.ndarray) -> float:
            return float(roc_auc_score(yt, sc)) if len(np.unique(yt)) == 2 else float("nan")

    groups = df[group_col].astype(str).unique()
    if len(groups) < 2:
        val = metric_fn(df[target_col].to_numpy(), df[score_col].to_numpy())
        return {"estimate": float(val), "ci_low": float("nan"), "ci_high": float("nan")}

    grouped_indices = {g: df.index[df[group_col].astype(str) == g].to_numpy() for g in groups}
    y_all = df[target_col].to_numpy(dtype=np.int32)
    s_all = df[score_col].to_numpy(dtype=np.float64)
    pos_map = {idx: pos for pos, idx in enumerate(df.index)}

    point_est = metric_fn(y_all, s_all)
    rng = np.random.default_rng(seed)
    boot_vals: List[float] = []

    for _ in range(n_bootstrap):
        sampled_groups = rng.choice(groups, size=len(groups), replace=True)
        positions = np.concatenate([[pos_map[i] for i in grouped_indices[g]] for g in sampled_groups])
        val = metric_fn(y_all[positions], s_all[positions])
        if np.isfinite(val):
            boot_vals.append(float(val))

    if not boot_vals:
        return {"estimate": float(point_est), "ci_low": float("nan"), "ci_high": float("nan")}

    alpha = (1.0 - confidence_level) / 2.0
    return {
        "estimate": float(point_est),
        "ci_low": float(np.quantile(boot_vals, alpha)),
        "ci_high": float(np.quantile(boot_vals, 1.0 - alpha)),
    }


# ---------------------------------------------------------------------------
# Publication-Quality Figures (300 DPI PNG + vector PDF)
# ---------------------------------------------------------------------------

def _save_fig(fig: plt.Figure, out_dir: Path, name: str, dpi: int = 300) -> Dict[str, Path]:
    ensure_dir(out_dir)
    png_path = out_dir / f"{name}.png"
    pdf_path = out_dir / f"{name}.pdf"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return {"png": png_path, "pdf": pdf_path}


def plot_roc_pr_curves(
    y_true: np.ndarray,
    model_scores: Dict[str, np.ndarray],
    output_dir: str | Path,
    dpi: int = 300,
) -> Dict[str, Path]:
    """Plot comparative ROC curves (correctness) and PR curves (error detection)."""
    yt = np.asarray(y_true, dtype=np.int32).ravel()
    y_err = 1 - yt
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    for name, sc in model_scores.items():
        s = np.clip(np.asarray(sc, dtype=np.float64).ravel(), 0.0, 1.0)
        if len(np.unique(yt)) == 2:
            fpr, tpr, _ = roc_curve(yt, s)
            auc = roc_auc_score(yt, s)
            axes[0].plot(fpr, tpr, linewidth=1.8, label=f"{name} (AUROC={auc:.3f})")

            prec, rec, _ = precision_recall_curve(y_err, 1.0 - s)
            ap = average_precision_score(y_err, 1.0 - s)
            axes[1].plot(rec, prec, linewidth=1.8, label=f"{name} (AUPRC={ap:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6)
    axes[0].set_title("ROC Curve — Correct vs Incorrect Detection")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Precision–Recall Curve — Error Detection")
    axes[1].set_xlabel("Recall (of incorrect detections)")
    axes[1].set_ylabel("Precision (of flagged detections)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    return _save_fig(fig, Path(output_dir), "roc_pr_comparison", dpi=dpi)


def plot_calibration_diagrams(
    y_true: np.ndarray,
    model_scores: Dict[str, np.ndarray],
    output_dir: str | Path,
    n_bins: int = 10,
    dpi: int = 300,
) -> Dict[str, Path]:
    """Plot reliability diagrams comparing probability calibration across models."""
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect calibration")

    for name, sc in model_scores.items():
        ece, stats = compute_ece(y_true, sc, n_bins=n_bins)
        valid = np.isfinite(stats["bin_conf"]) & np.isfinite(stats["bin_acc"])
        ax.plot(
            stats["bin_conf"][valid],
            stats["bin_acc"][valid],
            marker="o",
            linewidth=1.7,
            label=f"{name} (ECE={ece:.3f})",
        )

    ax.set_xlabel("Mean Predicted Reliability Probability")
    ax.set_ylabel("Observed Fraction Correct")
    ax.set_title("Reliability Calibration Diagram")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save_fig(fig, Path(output_dir), "reliability_calibration", dpi=dpi)


def plot_risk_coverage(
    y_true: np.ndarray,
    model_scores: Dict[str, np.ndarray],
    output_dir: str | Path,
    dpi: int = 300,
) -> Dict[str, Path]:
    """Plot selective-prediction risk–coverage curves."""
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    for name, sc in model_scores.items():
        cov, risk, aurc = compute_risk_coverage_curve(y_true, sc)
        if len(cov) > 0:
            ax.plot(cov, risk, linewidth=1.8, label=f"{name} (AURC={aurc:.3f})")

    ax.set_xlabel("Coverage (fraction of accepted detections)")
    ax.set_ylabel("Risk (error rate among accepted detections)")
    ax.set_title("Risk–Coverage Curves")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(bottom=0.0)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save_fig(fig, Path(output_dir), "risk_coverage", dpi=dpi)


def plot_ablation_bar(
    ablation_df: pd.DataFrame,
    output_dir: str | Path,
    metrics: Sequence[str] = ("auroc", "error_auprc", "brier", "ece", "aurc"),
    dpi: int = 300,
) -> Dict[str, Path]:
    """Plot multi-panel ablation study comparison."""
    avail = [m for m in metrics if m in ablation_df.columns]
    fig, axes = plt.subplots(1, len(avail), figsize=(3.2 * len(avail), 4.2))
    axes_list = np.atleast_1d(axes).ravel()
    labels = ablation_df["model"].tolist()

    for ax, metric in zip(axes_list, avail):
        vals = ablation_df[metric].to_numpy(dtype=np.float64)
        bars = ax.bar(range(len(labels)), vals, color="#2b6cb0")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        direction = "↑" if metric in {"auroc", "error_auprc"} else "↓"
        ax.set_title(f"{metric.upper()} ({direction})", fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)

    fig.tight_layout()
    return _save_fig(fig, Path(output_dir), "ablation_comparison", dpi=dpi)


def plot_enhancement_comparison_grid(
    versions: Dict[str, np.ndarray],
    output_dir: str | Path,
    name: str = "enhancement_comparison",
    dpi: int = 300,
) -> Dict[str, Path]:
    """Save 1x4 side-by-side comparison of original, Lee, CLAHE, and Lee+CLAHE images."""
    titles = {
        "original": "Original SAR",
        "lee": "Lee Filter (5×5)",
        "clahe": "CLAHE (clip=2.0)",
        "lee_clahe": "Lee + CLAHE",
    }
    order = [k for k in ("original", "lee", "clahe", "lee_clahe") if k in versions]
    fig, axes = plt.subplots(1, len(order), figsize=(3.8 * len(order), 3.8))
    axes_list = np.atleast_1d(axes).ravel()
    for ax, key in zip(axes_list, order):
        img = versions[key]
        if img.ndim == 3:
            ax.imshow(img[:, :, ::-1])  # BGR -> RGB
        else:
            ax.imshow(img, cmap="gray")
        ax.set_title(titles.get(key, key), fontsize=11)
        ax.axis("off")
    fig.tight_layout()
    return _save_fig(fig, Path(output_dir), name, dpi=dpi)
