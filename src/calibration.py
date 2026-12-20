"""Probability calibration, ECE/Brier metrics, and warning threshold selection.

Important
---------
Calibration models and warning thresholds MUST be fit/selected strictly on the
held-out development calibration split — never on the final test split.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from src.utils import ensure_dir


def _safe_logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, Dict[str, np.ndarray]]:
    """Compute Expected Calibration Error (ECE) and bin statistics for reliability diagrams."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    if len(yt) == 0:
        return 0.0, {
            "bin_edges": np.linspace(0.0, 1.0, n_bins + 1),
            "bin_centers": np.array([]),
            "bin_conf": np.array([]),
            "bin_acc": np.array([]),
            "bin_counts": np.array([]),
        }

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_confs = []
    bin_accs = []
    bin_counts = []
    bin_centers = []

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        count = int(mask.sum())
        bin_centers.append(0.5 * (lo + hi))
        bin_counts.append(count)
        if count == 0:
            bin_confs.append(np.nan)
            bin_accs.append(np.nan)
        else:
            conf = float(np.mean(yp[mask]))
            acc = float(np.mean(yt[mask]))
            bin_confs.append(conf)
            bin_accs.append(acc)
            ece += (count / len(yt)) * abs(acc - conf)

    return float(ece), {
        "bin_edges": bin_edges,
        "bin_centers": np.asarray(bin_centers, dtype=np.float64),
        "bin_conf": np.asarray(bin_confs, dtype=np.float64),
        "bin_acc": np.asarray(bin_accs, dtype=np.float64),
        "bin_counts": np.asarray(bin_counts, dtype=np.int64),
    }


def compute_brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Brier score (lower is better)."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    if len(yt) == 0:
        return float("nan")
    return float(brier_score_loss(yt, yp))


class ProbabilityCalibrator:
    """Post-hoc probability calibrator supporting sigmoid (Platt), isotonic, or identity."""

    def __init__(self, method: str = "sigmoid") -> None:
        if method not in {"sigmoid", "isotonic", "none"}:
            raise ValueError(f"Unsupported calibration method: {method}")
        self.method = method
        self._model = None
        self._fitted = False

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> "ProbabilityCalibrator":
        p = np.asarray(raw_probs, dtype=np.float64).ravel()
        y = np.asarray(y_true, dtype=np.int32).ravel()
        if self.method == "none":
            self._fitted = True
            return self
        if len(np.unique(y)) < 2:
            raise ValueError("Calibration split must contain both correct (1) and incorrect (0) labels.")
        if self.method == "sigmoid":
            lr = LogisticRegression(C=1.0, max_iter=1000)
            lr.fit(_safe_logit(p).reshape(-1, 1), y)
            self._model = lr
        elif self.method == "isotonic":
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            iso.fit(p, y)
            self._model = iso
        self._fitted = True
        return self

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("ProbabilityCalibrator must be fitted before transform.")
        p = np.clip(np.asarray(raw_probs, dtype=np.float64).ravel(), 0.0, 1.0)
        if self.method == "none":
            return p
        if self.method == "sigmoid":
            return self._model.predict_proba(_safe_logit(p).reshape(-1, 1))[:, 1].astype(np.float64)
        return np.clip(self._model.transform(p), 0.0, 1.0).astype(np.float64)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        ensure_dir(p.parent)
        joblib.dump({"method": self.method, "_model": self._model, "_fitted": self._fitted}, p)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "ProbabilityCalibrator":
        bundle = joblib.load(path)
        obj = cls(method=bundle["method"])
        obj._model = bundle["_model"]
        obj._fitted = bool(bundle["_fitted"])
        return obj


def compare_calibration_methods(
    cal_raw_probs: np.ndarray,
    cal_y: np.ndarray,
    eval_raw_probs: np.ndarray | None = None,
    eval_y: np.ndarray | None = None,
    n_bins: int = 10,
) -> Dict[str, Dict[str, float]]:
    """Compare uncalibrated, sigmoid, and isotonic calibration on calibration (and optional eval) data."""
    out: Dict[str, Dict[str, float]] = {}
    target_probs = eval_raw_probs if eval_raw_probs is not None else cal_raw_probs
    target_y = eval_y if eval_y is not None else cal_y
    for method in ("none", "sigmoid", "isotonic"):
        cal = ProbabilityCalibrator(method=method).fit(cal_raw_probs, cal_y)
        calibrated = cal.transform(target_probs)
        ece, _ = compute_ece(target_y, calibrated, n_bins=n_bins)
        out[method] = {
            "brier": compute_brier(target_y, calibrated),
            "ece": ece,
        }
    return out


def select_warning_thresholds(
    cal_probs: np.ndarray,
    cal_y: np.ndarray,
    target_error_recall: float = 0.90,
) -> Dict[str, float]:
    """Select high-priority and medium verification thresholds on calibration data.

    - ``medium_threshold``: reliability below which detections are flagged for
      verification so that at least ``target_error_recall`` fraction of actual
      incorrect detections (label=0) are flagged (falls back cleanly if needed).
    - ``high_threshold``: stricter threshold separating "likely reliable" from
      "verification recommended" (chosen as median reliability of correctly
      predicted items above ``medium_threshold``, bounded in [medium+0.05, 0.95]).
    """
    p = np.clip(np.asarray(cal_probs, dtype=np.float64).ravel(), 0.0, 1.0)
    y = np.asarray(cal_y, dtype=np.int32).ravel()

    incorrect_probs = p[y == 0]
    correct_probs = p[y == 1]

    if len(incorrect_probs) == 0:
        medium_thr = 0.50
    else:
        q = float(np.clip(target_error_recall, 0.0, 1.0))
        medium_thr = float(np.quantile(incorrect_probs, q))
        medium_thr = float(np.clip(medium_thr, 0.05, 0.90))

    # High threshold separates clearly reliable detections from borderline ones
    above_med = correct_probs[correct_probs >= medium_thr]
    if len(above_med) > 0:
        high_thr = float(np.clip(np.quantile(above_med, 0.50), medium_thr + 0.05, 0.95))
    else:
        high_thr = float(min(0.95, medium_thr + 0.20))

    return {
        "high_reliability": round(high_thr, 4),
        "medium_reliability": round(medium_thr, 4),
        "target_error_recall": float(target_error_recall),
    }


def classify_reliability_level(
    reliability_score: float,
    high_threshold: float = 0.80,
    medium_threshold: float = 0.50,
) -> Tuple[str, str]:
    """Map calibrated reliability score to human-readable status and action."""
    if reliability_score >= high_threshold:
        return "Likely reliable", "Lower review priority"
    if reliability_score >= medium_threshold:
        return "Verification recommended", "Human verification recommended"
    return "High-priority verification", "WARNING: High-priority human verification required"
