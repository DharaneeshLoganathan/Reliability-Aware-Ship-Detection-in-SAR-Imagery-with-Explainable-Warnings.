"""Explainable AI module using SHAP TreeExplainer and faithful warning text.

Important scientific note
-------------------------
SHAP explains the *raw* Random Forest decision output (before post-hoc
probability calibration). It describes model behavior and feature
associations—it does NOT establish the physical cause of a SAR detection error.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.calibration import classify_reliability_level
from src.reliability import ReliabilityModel, extract_feature_matrix
from src.utils import ensure_dir

FEATURE_HUMAN_LABELS: Dict[str, str] = {
    "confidence": "Detector confidence",
    "rms_contrast": "Local/global image contrast indicator",
    "entropy": "Image entropy (information distribution)",
    "local_cv": "Local intensity variation indicator",
    "laplacian_var": "Image sharpness indicator",
    "anomaly_score": "Unfamiliar image characteristics (Isolation Forest)",
    "persistence": "Low detection persistence across enhancements",
    "conf_std": "High confidence variation across enhancements",
    "mean_iou": "Unstable bounding-box overlap across enhancements",
    "box_displacement": "Bounding-box position shift across enhancements",
    "relative_box_area": "Relative ship bounding-box size",
}


def _extract_positive_class_shap(raw_values: Any, n_samples: int, n_features: int) -> np.ndarray:
    """Handle SHAP output shape differences across SHAP versions for binary RF.

    Supported formats:
    - list of 2 arrays [class0, class1], each (N, F)
    - 3D numpy array (N, F, 2)
    - 2D numpy array (N, F)
    """
    if isinstance(raw_values, list):
        arr = np.asarray(raw_values[-1], dtype=np.float64)
    else:
        arr = np.asarray(raw_values, dtype=np.float64)
        if arr.ndim == 3 and arr.shape[-1] == 2:
            arr = arr[:, :, 1]
    if arr.shape != (n_samples, n_features):
        raise ValueError(f"Unexpected SHAP values shape {arr.shape}, expected {(n_samples, n_features)}")
    return arr


class ReliabilityExplainer:
    """SHAP TreeExplainer wrapper for Random Forest reliability models."""

    def __init__(self, reliability_model: ReliabilityModel) -> None:
        if reliability_model.model_type != "random_forest":
            raise ValueError("ReliabilityExplainer requires a Random Forest ReliabilityModel.")
        self.model = reliability_model
        self.feature_names = list(reliability_model.feature_names)
        self._explainer = None

    def _get_explainer(self):
        if self._explainer is None:
            import shap

            self._explainer = shap.TreeExplainer(self.model.estimator)
        return self._explainer

    def explain_dataframe(self, df: pd.DataFrame) -> Tuple[np.ndarray, float]:
        """Compute SHAP values for the positive (correct=1) class on a DataFrame."""
        x = extract_feature_matrix(df, self.feature_names)
        explainer = self._get_explainer()
        raw = explainer.shap_values(x)
        shap_pos = _extract_positive_class_shap(raw, x.shape[0], x.shape[1])

        ev = explainer.expected_value
        if isinstance(ev, (list, np.ndarray)):
            base_val = float(np.asarray(ev).ravel()[-1])
        else:
            base_val = float(ev)
        return shap_pos, base_val

    def explain_single(
        self,
        feature_dict: Dict[str, float],
        raw_score: float,
        calibrated_score: float | None = None,
        high_threshold: float = 0.80,
        medium_threshold: float = 0.50,
        top_k: int = 4,
    ) -> Dict[str, Any]:
        """Generate structured local SHAP explanation and faithful warning text."""
        row = pd.DataFrame([{k: feature_dict[k] for k in self.feature_names}])
        shap_vals, base_val = self.explain_dataframe(row)
        contrib = shap_vals[0]

        items = [
            {
                "feature": fname,
                "label": FEATURE_HUMAN_LABELS.get(fname, fname),
                "value": float(feature_dict[fname]),
                "shap_value": float(sv),
            }
            for fname, sv in zip(self.feature_names, contrib)
        ]
        # Negative contributions push reliability DOWN (risk factors)
        negative_factors = sorted([it for it in items if it["shap_value"] < 0], key=lambda d: d["shap_value"])
        positive_factors = sorted([it for it in items if it["shap_value"] > 0], key=lambda d: -d["shap_value"])

        display_score = calibrated_score if calibrated_score is not None else raw_score
        level, action = classify_reliability_level(
            display_score, high_threshold=high_threshold, medium_threshold=medium_threshold
        )

        # Build faithful natural-language bullets for top negative contributors
        reasons: List[str] = [
            f"{it['label']} ({it['feature']}={it['value']:.3f}, SHAP={it['shap_value']:+.3f})"
            for it in negative_factors[:top_k]
        ]
        if not reasons and display_score < high_threshold:
            reasons.append("Overall score falls below the reliability threshold based on combined model features.")

        cal_note = (
            f"Note: SHAP explains the raw Random Forest score ({raw_score:.1%}). "
            f"Post-hoc calibration maps this to the displayed reliability estimate ({calibrated_score:.1%}). "
            "SHAP reflects model behavior, not the physical root cause of an error."
            if calibrated_score is not None
            else "Note: SHAP explains the raw Random Forest score and reflects model behavior, not physical root cause."
        )

        return {
            "raw_score": float(raw_score),
            "calibrated_score": float(calibrated_score) if calibrated_score is not None else None,
            "displayed_score": float(display_score),
            "base_value": float(base_val),
            "level": level,
            "action": action,
            "top_risk_factors": negative_factors[:top_k],
            "top_support_factors": positive_factors[:top_k],
            "all_contributions": items,
            "warning_reasons": reasons,
            "calibration_note": cal_note,
        }

    def save_global_plots(
        self,
        df: pd.DataFrame,
        output_dir: str | Path,
        prefix: str = "shap",
        dpi: int = 300,
    ) -> Dict[str, Path]:
        """Generate publication-quality global SHAP bar importance and beeswarm plots."""
        import shap

        out = ensure_dir(output_dir)
        x = extract_feature_matrix(df, self.feature_names)
        shap_pos, _ = self.explain_dataframe(df)

        # 1. Global mean |SHAP| bar plot
        mean_abs = np.mean(np.abs(shap_pos), axis=0)
        order = np.argsort(mean_abs)
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        ax.barh([self.feature_names[i] for i in order], mean_abs[order], color="#1f77b4")
        ax.set_xlabel("Mean |SHAP value| (impact on raw reliability output)")
        ax.set_title("Global Feature Importance (SHAP TreeExplainer)")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        fig.tight_layout()
        bar_png = out / f"{prefix}_importance.png"
        bar_pdf = out / f"{prefix}_importance.pdf"
        fig.savefig(bar_png, dpi=dpi, bbox_inches="tight")
        fig.savefig(bar_pdf, bbox_inches="tight")
        plt.close(fig)

        # 2. Beeswarm / summary plot
        beeswarm_png = out / f"{prefix}_beeswarm.png"
        plt.figure(figsize=(8.0, 5.2))
        shap.summary_plot(
            shap_pos,
            features=x,
            feature_names=self.feature_names,
            show=False,
        )
        plt.tight_layout()
        plt.savefig(beeswarm_png, dpi=dpi, bbox_inches="tight")
        plt.close()

        return {
            "importance_png": bar_png,
            "importance_pdf": bar_pdf,
            "beeswarm_png": beeswarm_png,
        }


def format_warning_text(explanation: Dict[str, Any], detection_id: int, yolo_conf: float) -> str:
    """Format a concise human-readable warning string matching the project report style."""
    lines = [
        f"Detection ID: {detection_id:03d}",
        f"YOLO Confidence: {yolo_conf:.1%}",
        f"Estimated Reliability: {explanation['displayed_score']:.1%}",
        f"Status: {explanation['action']}",
    ]
    if explanation["warning_reasons"]:
        lines.append("Main contributing factors:")
        for reason in explanation["warning_reasons"]:
            lines.append(f"  - {reason}")
    lines.append(explanation["calibration_note"])
    return "\n".join(lines)
