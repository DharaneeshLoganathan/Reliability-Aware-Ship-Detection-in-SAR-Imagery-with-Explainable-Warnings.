"""Reliability dataset builder, Random Forest / Logistic Regression models, and schema enforcement."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.matching import match_predictions_to_ground_truth
from src.utils import ensure_dir

FORBIDDEN_INFERENCE_FEATURES = {"correctness_label", "gt_iou", "matched_gt_idx"}

DEFAULT_RELIABILITY_FEATURES = [
    "confidence",
    "rms_contrast",
    "entropy",
    "local_cv",
    "laplacian_var",
    "anomaly_score",
    "persistence",
    "conf_std",
    "mean_iou",
    "box_displacement",
    "relative_box_area",
]


def validate_feature_schema(feature_names: Sequence[str], df: pd.DataFrame | None = None) -> List[str]:
    """Ensure no ground-truth/leakage columns appear and all required features exist."""
    feats = list(feature_names)
    leaked = set(feats).intersection(FORBIDDEN_INFERENCE_FEATURES)
    if leaked:
        raise ValueError(f"Leakage detected! Forbidden columns in feature list: {sorted(leaked)}")
    if df is not None:
        missing = [c for c in feats if c not in df.columns]
        if missing:
            raise KeyError(f"Missing reliability features in DataFrame: {missing}")
    return feats


def build_reliability_dataset(
    consistency_rows: Sequence[Dict[str, object]],
    quality_by_image: Dict[str, Dict[str, float]],
    anomaly_by_image: Dict[str, float],
    gt_boxes_by_image: Dict[str, np.ndarray] | None = None,
    gt_iou_threshold: float = 0.50,
    ship_free_images: set[str] | None = None,
    group_by_image: Dict[str, str] | None = None,
) -> pd.DataFrame:
    """Merge consistency, image quality, anomaly score, and optional GT correctness labels.

    Rules for creating training labels (when ``gt_boxes_by_image`` is supplied):
    - Matched actual ship with IoU >= gt_iou_threshold -> 1 (Correct)
    - Unmatched or duplicate prediction                -> 0 (Incorrect)
    - Detection on verified ship-free image            -> 0 (Incorrect)
    """
    if not consistency_rows:
        return pd.DataFrame()

    df = pd.DataFrame(list(consistency_rows)).copy()
    ship_free = ship_free_images or set()

    # Attach image quality & anomaly scores
    quality_cols = sorted({k for d in quality_by_image.values() for k in d.keys()})
    for qc in quality_cols:
        df[qc] = df["image_id"].map(lambda iid, col=qc: quality_by_image.get(str(iid), {}).get(col, np.nan))
    df["anomaly_score"] = df["image_id"].map(lambda iid: anomaly_by_image.get(str(iid), np.nan))
    if group_by_image is not None:
        df["group_id"] = df["image_id"].map(lambda iid: group_by_image.get(str(iid), str(iid)))
    else:
        df["group_id"] = df["image_id"].astype(str)

    # Match against GT if provided (never used as inference feature!)
    if gt_boxes_by_image is not None:
        labels = np.zeros(len(df), dtype=np.int32)
        gt_ious = np.zeros(len(df), dtype=np.float64)
        for img_id, grp_idx in df.groupby("image_id").groups.items():
            idx_list = list(grp_idx)
            if str(img_id) in ship_free:
                labels[idx_list] = 0
                gt_ious[idx_list] = 0.0
                continue
            gt_boxes = gt_boxes_by_image.get(str(img_id), np.zeros((0, 4), dtype=np.float64))
            pred_boxes = df.loc[idx_list, ["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)
            pred_scores = df.loc[idx_list, "confidence"].to_numpy(dtype=np.float64)
            res = match_predictions_to_ground_truth(
                pred_boxes, pred_scores, gt_boxes, iou_threshold=gt_iou_threshold
            )
            labels[idx_list] = res["labels"]
            gt_ious[idx_list] = res["matched_ious"]
        df["gt_iou"] = gt_ious
        df["correctness_label"] = labels

    return df


def extract_feature_matrix(df: pd.DataFrame, feature_names: Sequence[str]) -> np.ndarray:
    """Validate schema and return float64 numpy matrix with finite values."""
    feats = validate_feature_schema(feature_names, df)
    x = df[feats].astype(np.float64).to_numpy()
    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x


class ReliabilityModel:
    """Supervised reliability classifier preserving exact feature order."""

    def __init__(
        self,
        feature_names: Sequence[str] = DEFAULT_RELIABILITY_FEATURES,
        model_type: str = "random_forest",
        model_params: Dict[str, Any] | None = None,
    ) -> None:
        self.feature_names = validate_feature_schema(feature_names)
        self.model_type = model_type
        params = dict(model_params or {})
        if model_type == "random_forest":
            defaults = dict(
                n_estimators=300,
                max_depth=10,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )
            defaults.update(params)
            self.estimator = RandomForestClassifier(**defaults)
        elif model_type == "logistic_regression":
            defaults = dict(max_iter=1000, class_weight="balanced", random_state=42)
            defaults.update(params)
            self.estimator = Pipeline(
                [("scaler", StandardScaler()), ("clf", LogisticRegression(**defaults))]
            )
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")
        self._fitted = False

    def fit(self, df: pd.DataFrame, target_col: str = "correctness_label") -> "ReliabilityModel":
        """Fit reliability classifier on development detections."""
        if target_col not in df.columns:
            raise KeyError(f"Target column '{target_col}' missing from training DataFrame.")
        x = extract_feature_matrix(df, self.feature_names)
        y = df[target_col].astype(np.int32).to_numpy()
        unique_classes = np.unique(y)
        if len(unique_classes) < 2:
            raise ValueError(
                f"Cannot train reliability classifier with only one class present: {unique_classes}. "
                "Generate out-of-fold predictions on development data to obtain both correct and incorrect detections."
            )
        self.estimator.fit(x, y)
        self._fitted = True
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Predict raw probability P(correct = 1) for each detection row."""
        if not self._fitted:
            raise RuntimeError("ReliabilityModel must be fitted before calling predict_proba.")
        x = extract_feature_matrix(df, self.feature_names)
        return self.estimator.predict_proba(x)[:, 1].astype(np.float64)

    def predict_single(self, feature_dict: Dict[str, float]) -> float:
        """Predict raw probability P(correct = 1) for a single detection dict."""
        row = pd.DataFrame([{k: feature_dict[k] for k in self.feature_names}])
        return float(self.predict_proba(row)[0])

    def cross_validate_grouped(
        self,
        df: pd.DataFrame,
        target_col: str = "correctness_label",
        group_col: str = "group_id",
        n_splits: int = 5,
    ) -> np.ndarray:
        """Compute out-of-fold raw probabilities using GroupKFold (prevents image leakage)."""
        x = extract_feature_matrix(df, self.feature_names)
        y = df[target_col].astype(np.int32).to_numpy()
        groups = df[group_col].astype(str).to_numpy()
        unique_groups = len(np.unique(groups))
        actual_splits = min(n_splits, unique_groups)
        if actual_splits < 2:
            raise ValueError("Need at least 2 distinct image groups for grouped cross-validation.")

        oof = np.full(len(df), np.nan, dtype=np.float64)
        gkf = GroupKFold(n_splits=actual_splits)
        for tr_idx, va_idx in gkf.split(x, y, groups):
            if len(np.unique(y[tr_idx])) < 2:
                continue
            clone = ReliabilityModel(feature_names=self.feature_names, model_type=self.model_type)
            clone.estimator.set_params(**self.estimator.get_params())
            clone.estimator.fit(x[tr_idx], y[tr_idx])
            oof[va_idx] = clone.estimator.predict_proba(x[va_idx])[:, 1]
        return oof

    def save(self, path: str | Path) -> Path:
        """Persist model bundle with explicit feature schema."""
        p = Path(path)
        ensure_dir(p.parent)
        joblib.dump(
            {
                "feature_names": self.feature_names,
                "model_type": self.model_type,
                "estimator": self.estimator,
                "_fitted": self._fitted,
            },
            p,
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> "ReliabilityModel":
        """Load persisted model bundle."""
        bundle = joblib.load(path)
        obj = cls(feature_names=bundle["feature_names"], model_type=bundle["model_type"])
        obj.estimator = bundle["estimator"]
        obj._fitted = bool(bundle["_fitted"])
        return obj


def train_ablation_models(
    train_df: pd.DataFrame,
    ablation_sets: Dict[str, Sequence[str]],
    rf_params: Dict[str, Any] | None = None,
    target_col: str = "correctness_label",
) -> Dict[str, ReliabilityModel]:
    """Train Random Forest reliability models for each ablation feature subset."""
    models: Dict[str, ReliabilityModel] = {}
    for name, feats in ablation_sets.items():
        model = ReliabilityModel(feature_names=feats, model_type="random_forest", model_params=rf_params)
        model.fit(train_df, target_col=target_col)
        models[name] = model
    return models
