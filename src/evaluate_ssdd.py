
from pathlib import Path
from ultralytics import YOLO

import numpy as np
import pandas as pd
import joblib
import json

from train_reliability import (
    collect_partition,
    calculate_metrics,
    logit
)


ROOT = Path(__file__).resolve().parents[1]

DATASET = (
    ROOT / "processed_dataset"
    / "SSDD_YOLO_v2"
)

OUTPUT = (
    ROOT / "results"
    / "final_evaluation"
    / "SSDD"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)


def predict_scores(artifact, dataframe):

    x = dataframe[
        artifact["features"]
    ].to_numpy()

    model = artifact["model"]

    positive_index = list(
        model.classes_
    ).index(1)

    raw = model.predict_proba(
        x
    )[:, positive_index]

    calibrator = artifact["calibrator"]

    if calibrator is not None:

        calibrated = calibrator.predict_proba(
            logit(raw)
        )[:, 1]

    else:

        calibrated = raw

    return raw, calibrated


def safe_divide(a, b):

    return float(a / b) if b else None


def review_metrics(
    scores,
    threshold,
    y,
    unfamiliar,
    use_anomaly,
    ground_truth_count
):

    warnings = scores <= threshold

    if use_anomaly:

        warnings = warnings | unfamiliar

    errors = y == 0

    correct = y == 1

    accepted = ~warnings

    return {

        "threshold": float(threshold),

        "error_recall": safe_divide(
            np.sum(warnings & errors),
            np.sum(errors)
        ),

        "false_warning_rate": safe_divide(
            np.sum(warnings & correct),
            np.sum(correct)
        ),

        "coverage": float(
            np.mean(accepted)
        ),

        "accepted_precision": safe_divide(
            np.sum(accepted & correct),
            np.sum(accepted)
        ),

        "accepted_ship_recall": safe_divide(
            np.sum(accepted & correct),
            ground_truth_count
        ),

        "warnings": int(
            np.sum(warnings)
        ),

        "missed_errors": int(
            np.sum(accepted & errors)
        ),

        "flagged_correct_detections": int(
            np.sum(warnings & correct)
        )
    }


def main():

    required_files = [

        ROOT / "models"
        / "baseline_yolov8n.pt",

        ROOT / "models"
        / "isolation_forest.pkl",

        ROOT / "models"
        / "reliability_model.pkl",

        ROOT / "models"
        / "confidence_calibrator.pkl",

        ROOT / "models"
        / "ablation_models.pkl",

        ROOT / "results"
        / "review_policy"
        / "review_policy.json"
    ]

    for path in required_files:

        if not path.exists():

            raise FileNotFoundError(path)

    detector = YOLO(
        str(required_files[0])
    )

    isolation = joblib.load(
        required_files[1]
    )

    reliability = joblib.load(
        required_files[2]
    )

    confidence_calibrator = joblib.load(
        required_files[3]
    )

    ablation_models = joblib.load(
        required_files[4]
    )

    with open(
        required_files[5],
        encoding="utf-8"
    ) as f:

        policies = json.load(f)["policies"]

    # =================================================
    # DETECTOR MAP EVALUATION
    # =================================================

    print("\nEVALUATING BASELINE YOLO ON SSDD TEST SET")

    detector_metrics = detector.val(

        data=str(DATASET / "data.yaml"),

        split="test",

        imgsz=640,

        batch=4,

        device=0,

        workers=0,

        plots=True,

        project=str(OUTPUT),

        name="yolo_detection"
    )

    detection_report = {

        "precision": float(
            detector_metrics.box.mp
        ),

        "recall": float(
            detector_metrics.box.mr
        ),

        "mAP50": float(
            detector_metrics.box.map50
        ),

        "mAP50_95": float(
            detector_metrics.box.map
        )
    }

    # =================================================
    # DETECTION CONSISTENCY FEATURES
    # =================================================

    print("\nEXTRACTING INDEPENDENT TEST FEATURES")

    rows, image_summary = collect_partition(

        detector,

        isolation,

        DATASET,

        "test"
    )

    dataframe = pd.DataFrame(rows)

    images = pd.DataFrame(image_summary)

    if len(images) != 232:

        raise ValueError(
            "Unexpected SSDD test image count"
        )

    ground_truth = int(
        images["ground_truth"].sum()
    )

    if ground_truth != 546:

        raise ValueError(
            "Unexpected SSDD ground-truth count"
        )

    if dataframe.empty:

        raise RuntimeError(
            "No detections available for reliability evaluation"
        )

    y = dataframe[
        "correct_detection"
    ].to_numpy()

    tp = int(images["correct"].sum())

    fp = int(images["incorrect"].sum())

    fn = int(images["missed"].sum())

    precision = safe_divide(
        tp, tp + fp
    )

    recall = safe_divide(
        tp, tp + fn
    )

    f1 = safe_divide(
        2 * tp,
        2 * tp + fp + fn
    )

    fixed_detection_report = {

        "confidence_threshold": 0.25,

        "matching_iou": 0.5,

        "TP": tp,

        "FP": fp,

        "FN": fn,

        "precision": precision,

        "recall": recall,

        "f1_score": f1
    }

    # =================================================
    # RELIABILITY SCORES
    # =================================================

    raw_yolo = dataframe[
        "original_confidence"
    ].to_numpy()

    calibrated_yolo = (

        confidence_calibrator.predict_proba(
            logit(raw_yolo)
        )[:, 1]
    )

    rf_scores, calibrated_rf = predict_scores(
        reliability,
        dataframe
    )

    unfamiliar = (

        dataframe["anomaly_score"].to_numpy()

        > isolation["threshold"]
    )

    methods = {

        "raw_yolo": (
            raw_yolo, False
        ),

        "calibrated_yolo": (
            calibrated_yolo, False
        ),

        "random_forest": (
            rf_scores, False
        ),

        "calibrated_rf": (
            calibrated_rf, False
        ),

        "calibrated_yolo_plus_anomaly": (
            calibrated_yolo, True
        ),

        "proposed_rf_plus_anomaly": (
            calibrated_rf, True
        )
    }

    reliability_report = {}

    review_report = {}

    for name, (scores, use_anomaly) in methods.items():

        threshold = policies[name]["threshold"]

        reliability_report[name] = (
            calculate_metrics(y, scores)
        )

        review_report[name] = review_metrics(

            scores,

            threshold,

            y,

            unfamiliar,

            use_anomaly,

            ground_truth
        )

        dataframe[name + "_score"] = scores

        warning = scores <= threshold

        if use_anomaly:

            warning = warning | unfamiliar

        dataframe[name + "_warning"] = (
            warning.astype(int)
        )

    # =================================================
    # ABLATION EVALUATION
    # =================================================

    print("\nEVALUATING ABLATION MODELS")

    ablation_report = {}

    for name, artifact in ablation_models.items():

        raw_scores, calibrated_scores = (
            predict_scores(
                artifact,
                dataframe
            )
        )

        ablation_report[name] = {

            "feature_count": len(
                artifact["features"]
            ),

            "uncalibrated_metrics": (
                calculate_metrics(
                    y,
                    raw_scores
                )
            ),

            "calibrated_metrics": (
                calculate_metrics(
                    y,
                    calibrated_scores
                )
            )
        }

        dataframe[name + "_score"] = (
            calibrated_scores
        )

    # =================================================
    # SAVE FINAL RESULTS
    # =================================================

    report = {

        "dataset": "SSDD official test",

        "test_images": len(images),

        "ground_truth_ships": ground_truth,

        "yolo_detection_metrics":
            detection_report,

        "fixed_threshold_detection_metrics":
            fixed_detection_report,

        "reliability_metrics":
            reliability_report,

        "review_policy_metrics":
            review_report,

        "ablation_results":
            ablation_report
    }

    dataframe.to_csv(

        OUTPUT / "detection_predictions.csv",

        index=False
    )

    images.to_csv(

        OUTPUT / "image_summary.csv",

        index=False
    )

    with open(

        OUTPUT / "final_ssdd_report.json",

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(
            report,
            f,
            indent=4
        )

    pd.DataFrame(
        reliability_report
    ).T.to_csv(

        OUTPUT / "reliability_comparison.csv"
    )

    pd.DataFrame(
        review_report
    ).T.to_csv(

        OUTPUT / "review_policy_comparison.csv"
    )

    print("\nFINAL SSDD TEST RESULTS")

    print(
        json.dumps(
            report,
            indent=4
        )
    )

    print("\nSSDD INDEPENDENT EVALUATION COMPLETED")

    print("Results saved at:", OUTPUT)


if __name__ == "__main__":

    main()
