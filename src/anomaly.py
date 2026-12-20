"""Unfamiliar-condition detection using Isolation Forest.

Scientific note
---------------
Fit strictly on familiar training-split image quality features. A higher
anomaly score indicates more unusual image characteristics under this model;
it does NOT automatically establish that the image or any detection is wrong.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.utils import ensure_dir


class UnfamiliarityDetector:
    """Wrapper coupling a StandardScaler and IsolationForest with explicit schema."""

    def __init__(
        self,
        feature_names: Sequence[str],
        n_estimators: int = 200,
        contamination: str | float = "auto",
        random_state: int = 42,
    ) -> None:
        self.feature_names = list(feature_names)
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
        )
        self._fitted = False

    def _validate_and_extract(self, df: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.feature_names if c not in df.columns]
        if missing:
            raise KeyError(f"Missing anomaly input features: {missing}")
        arr = df[self.feature_names].astype(np.float64).to_numpy()
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return arr

    def fit(self, train_df: pd.DataFrame) -> "UnfamiliarityDetector":
        """Fit scaler and Isolation Forest strictly on familiar training images."""
        x_raw = self._validate_and_extract(train_df)
        x_scaled = self.scaler.fit_transform(x_raw)
        self.model.fit(x_scaled)
        self._fitted = True
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        """Return continuous anomaly scores (higher = more unfamiliar)."""
        if not self._fitted:
            raise RuntimeError("UnfamiliarityDetector must be fitted before scoring.")
        x_raw = self._validate_and_extract(df)
        x_scaled = self.scaler.transform(x_raw)
        return (-self.model.score_samples(x_scaled)).astype(np.float64)

    def score_dict(self, features: Dict[str, float]) -> float:
        """Score a single image's quality feature dictionary."""
        row = pd.DataFrame([{k: features[k] for k in self.feature_names}])
        return float(self.score(row)[0])

    def save(self, path: str | Path) -> Path:
        """Persist fitted detector bundle via joblib."""
        p = Path(path)
        ensure_dir(p.parent)
        joblib.dump(
            {
                "feature_names": self.feature_names,
                "scaler": self.scaler,
                "model": self.model,
                "_fitted": self._fitted,
            },
            p,
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> "UnfamiliarityDetector":
        """Load persisted detector bundle."""
        bundle = joblib.load(path)
        obj = cls(feature_names=bundle["feature_names"])
        obj.scaler = bundle["scaler"]
        obj.model = bundle["model"]
        obj._fitted = bool(bundle["_fitted"])
        return obj
