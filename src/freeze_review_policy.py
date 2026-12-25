
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import json

from train_reliability import logit


ROOT = Path(__file__).resolve().parents[1]

data = pd.read_csv(
    ROOT / "results" / "reliability"
    / "calibration_predictions.csv"
)

isolation = joblib.load(
    ROOT / "models" / "isolation_forest.pkl"
)

confidence_calibrator = joblib.load(
    ROOT / "models" / "confidence_calibrator.pkl"
)

TARGET_ERROR_RECALL = 0.80

y = data["correct_detection"].to_numpy()

unfamiliar = (
    data["anomaly_score"].to_numpy()
    > isolation["threshold"]
)

raw_yolo = data[
    "original_confidence"
].to_numpy()

calibrated_yolo = (
    confidence_calibrator.predict_proba(
        logit(raw_yolo)
    )[:, 1]
)

rf_scores = data["rf_score"].to_numpy()

rf_calibrated = data[
    "reliability_score"
].to_numpy()


def evaluate_policy(scores, threshold, use_anomaly):

    warnings = scores <= threshold

    if use_anomaly:
        warnings = warnings | unfamiliar

    errors = y == 0
    correct = y == 1
    accepted = ~warnings

    error_recall = (
        np.sum(warnings & errors)
        / max(1, np.sum(errors))
    )

    false_warning_rate = (
        np.sum(warnings & correct)
        / max(1, np.sum(correct))
    )

    coverage = np.mean(accepted)

    accepted_precision = (
        float(np.mean(y[accepted]))
        if np.any(accepted)
        else None
    )

    return {
        "threshold": float(threshold),
        "error_recall": float(error_recall),
        "false_warning_rate": float(
            false_warning_rate
        ),
        "coverage": float(coverage),
        "accepted_precision": accepted_precision,
        "warnings": int(np.sum(warnings)),
        "missed_errors": int(
            np.sum(accepted & errors)
        )
    }


def select_policy(scores, use_anomaly=False):

    thresholds = np.unique(
        np.concatenate([
            [0.0],
            scores,
            [1.0]
        ])
    )

    eligible = []

    for threshold in thresholds:

        metrics = evaluate_policy(
            scores,
            threshold,
            use_anomaly
        )

        if metrics["error_recall"] >= TARGET_ERROR_RECALL:

            eligible.append(metrics)

    return max(
        eligible,
        key=lambda row: (
            row["coverage"],
            row["error_recall"]
        )
    )


methods = {
    "raw_yolo": (raw_yolo, False),

    "calibrated_yolo": (
        calibrated_yolo, False
    ),

    "random_forest": (
        rf_scores, False
    ),

    "calibrated_rf": (
        rf_calibrated, False
    ),

    "calibrated_yolo_plus_anomaly": (
        calibrated_yolo, True
    ),

    "proposed_rf_plus_anomaly": (
        rf_calibrated, True
    )
}

report = {}

for name, (scores, use_anomaly) in methods.items():

    report[name] = select_policy(
        scores,
        use_anomaly
    )

    print("\nMETHOD:", name)

    print(
        json.dumps(
            report[name],
            indent=4
        )
    )

output = ROOT / "results" / "review_policy"

output.mkdir(
    parents=True,
    exist_ok=True
)

with open(
    output / "review_policy.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        {
            "target_error_recall": TARGET_ERROR_RECALL,
            "calibration_detections": len(y),
            "policies": report
        },
        file,
        indent=4
    )

print("\nREVIEW POLICIES SAVED")
