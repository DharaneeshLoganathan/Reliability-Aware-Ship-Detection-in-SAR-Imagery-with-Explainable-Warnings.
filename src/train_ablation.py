
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import pandas as pd
import numpy as np
import joblib
import json

from train_reliability import (
    logit,
    calculate_metrics
)


ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results" / "reliability"

train_data = pd.read_csv(
    RESULTS / "reliability_training.csv"
)

cal_data = pd.read_csv(
    RESULTS / "reliability_calibration.csv"
)

y_train = train_data[
    "correct_detection"
].to_numpy()

y_cal = cal_data[
    "correct_detection"
].to_numpy()


confidence_features = [
    "original_confidence"
]

consistency_features = [
    "persistence",
    "mean_confidence",
    "confidence_std",
    "mean_matching_iou"
]

quality_features = [
    "brightness",
    "contrast",
    "local_variation",
    "laplacian_variance"
]

anomaly_features = [
    "anomaly_score"
]


feature_groups = {

    "A_confidence_only":
        confidence_features,

    "B_confidence_consistency":
        confidence_features
        + consistency_features,

    "C_confidence_consistency_quality":
        confidence_features
        + consistency_features
        + quality_features,

    "D_proposed_full":
        confidence_features
        + consistency_features
        + quality_features
        + anomaly_features
}


artifacts = {}

report = {}


for name, features in feature_groups.items():

    print("\nTRAINING:", name)

    x_train = train_data[
        features
    ].to_numpy()

    x_cal = cal_data[
        features
    ].to_numpy()

    model = RandomForestClassifier(

        n_estimators=200,

        max_depth=5,

        min_samples_leaf=5,

        random_state=42,

        n_jobs=-1
    )

    model.fit(
        x_train,
        y_train
    )

    scores = model.predict_proba(
        x_cal
    )[:, 1]

    calibrator = LogisticRegression(
        random_state=42
    )

    calibrator.fit(
        logit(scores),
        y_cal
    )

    calibrated_scores = (
        calibrator.predict_proba(
            logit(scores)
        )[:, 1]
    )

    artifacts[name] = {

        "model": model,

        "calibrator": calibrator,

        "features": features
    }

    report[name] = {

        "feature_count": len(features),

        "features": features,

        "uncalibrated_metrics":
            calculate_metrics(
                y_cal,
                scores
            ),

        "calibration_fit_metrics":
            calculate_metrics(
                y_cal,
                calibrated_scores
            )
    }

    print(
        json.dumps(
            report[name],
            indent=4
        )
    )


output = ROOT / "results" / "ablation"

output.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(
    artifacts,
    ROOT / "models" / "ablation_models.pkl"
)

with open(
    output / "ablation_development_report.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )

print("\nABLATION MODELS TRAINED")
print("All four models saved successfully.")
