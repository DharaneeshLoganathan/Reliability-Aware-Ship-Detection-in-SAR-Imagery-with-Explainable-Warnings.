
from pathlib import Path
from ultralytics import YOLO

import numpy as np
import pandas as pd
import cv2
import joblib
import json

from train_reliability import (
    collect_partition,
    calculate_metrics,
    logit
)

from unfamiliar_detection import (
    check_unfamiliar
)

from evaluate_ssdd import (
    predict_scores,
    review_metrics,
    safe_divide
)


ROOT = Path(__file__).resolve().parents[1]

DATASET = (

    ROOT / "processed_dataset"

    / "HRSID_YOLO_external"
)

OUTPUT = (

    ROOT / "results"

    / "final_evaluation"

    / "HRSID"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)


def load_models():

    detector = YOLO(

        str(
            ROOT / "models"

            / "baseline_yolov8n.pt"
        )
    )

    isolation = joblib.load(

        ROOT / "models"

        / "isolation_forest.pkl"
    )

    reliability = joblib.load(

        ROOT / "models"

        / "reliability_model.pkl"
    )

    confidence_calibrator = joblib.load(

        ROOT / "models"

        / "confidence_calibrator.pkl"
    )

    ablation_models = joblib.load(

        ROOT / "models"

        / "ablation_models.pkl"
    )

    policy_path = (

        ROOT / "results"

        / "review_policy"

        / "review_policy.json"
    )

    with open(
        policy_path,
        encoding="utf-8"
    ) as f:

        policies = json.load(
            f
        )["policies"]

    return (

        detector,

        isolation,

        reliability,

        confidence_calibrator,

        ablation_models,

        policies
    )


def main():

    (

        detector,

        isolation,

        reliability,

        confidence_calibrator,

        ablation_models,

        policies

    ) = load_models()

    # =============================================
    # LOAD PREPARED DATASET STATISTICS
    # =============================================

    with open(

        DATASET / "preparation_report.json",

        encoding="utf-8"

    ) as f:

        dataset_report = json.load(f)

    expected_images = (
        dataset_report["prepared_test_images"]
    )

    expected_ships = (
        dataset_report["prepared_ship_annotations"]
    )

    # =============================================
    # YOLO DETECTION EVALUATION
    # =============================================

    print("\nHRSID EXTERNAL DETECTION EVALUATION")

    metrics = detector.val(

        data=str(
            DATASET / "data.yaml"
        ),

        split="test",

        imgsz=640,

        batch=4,

        device=0,

        workers=0,

        plots=True,

        project=str(OUTPUT),

        name="yolo_detection"
    )

    yolo_report = {

        "precision": float(
            metrics.box.mp
        ),

        "recall": float(
            metrics.box.mr
        ),

        "mAP50": float(
            metrics.box.map50
        ),

        "mAP50_95": float(
            metrics.box.map
        )
    }

    # =============================================
    # EXTRACT CONSISTENCY AND RELIABILITY FEATURES
    # =============================================

    print("\nEXTRACTING HRSID TEST FEATURES")

    rows, image_summary = collect_partition(

        detector,

        isolation,

        DATASET,

        "test"
    )

    dataframe = pd.DataFrame(rows)

    images = pd.DataFrame(image_summary)

    if len(images) != expected_images:

        raise ValueError(
            "Unexpected HRSID image count"
        )

    ground_truth = int(
        images["ground_truth"].sum()
    )

    if ground_truth != expected_ships:

        raise ValueError(
            "Unexpected HRSID ship count"
        )

    if dataframe.empty:

        raise RuntimeError(
            "No predictions available"
        )

    y = dataframe[
        "correct_detection"
    ].to_numpy()

    tp = int(
        images["correct"].sum()
    )

    fp = int(
        images["incorrect"].sum()
    )

    fn = int(
        images["missed"].sum()
    )

    fixed_detection_report = {

        "confidence_threshold": 0.25,

        "matching_iou": 0.5,

        "TP": tp,

        "FP": fp,

        "FN": fn,

        "precision": safe_divide(
            tp, tp + fp
        ),

        "recall": safe_divide(
            tp, tp + fn
        ),

        "f1_score": safe_divide(

            2 * tp,

            2 * tp + fp + fn
        )
    }

    # =============================================
    # RELIABILITY ESTIMATION
    # =============================================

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

        warnings = scores <= threshold

        if use_anomaly:

            warnings = warnings | unfamiliar

        dataframe[name + "_warning"] = (
            warnings.astype(int)
        )

    # =============================================
    # IMAGE-LEVEL UNFAMILIARITY ASSESSMENT
    # =============================================

    print("\nASSESSING HRSID IMAGE CONDITIONS")

    anomaly_rows = []

    for path in sorted(

        (DATASET / "images" / "test").glob("*.jpg")
    ):

        original = cv2.imread(
            str(path)
        )

        if original is None:

            raise ValueError(path)

        gray = cv2.cvtColor(

            original,

            cv2.COLOR_BGR2GRAY
        )

        result = check_unfamiliar(

            gray,

            isolation
        )

        anomaly_rows.append({

            "image": path.name,

            "anomaly_score":
                result["anomaly_score"],

            "unfamiliar": int(
                result["unfamiliar"]
            )
        })

    anomaly_dataframe = pd.DataFrame(
        anomaly_rows
    )

    unfamiliar_count = int(

        anomaly_dataframe[
            "unfamiliar"
        ].sum()
    )

    anomaly_report = {

        "total_images": len(
            anomaly_dataframe
        ),

        "unfamiliar_images": unfamiliar_count,

        "familiar_images": (

            len(anomaly_dataframe)

            - unfamiliar_count
        ),

        "image_warning_rate": float(

            anomaly_dataframe[
                "unfamiliar"
            ].mean()
        ),

        "anomaly_threshold": float(
            isolation["threshold"]
        )
    }

    # =============================================
    # ABLATION STUDY
    # =============================================

    print("\nHRSID ABLATION EVALUATION")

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

    # =============================================
    # SAVE RESULTS
    # =============================================

    report = {

        "dataset": "HRSID external test",

        "test_images": len(images),

        "ground_truth_ships": ground_truth,

        "yolo_detection_metrics":
            yolo_report,

        "fixed_threshold_detection_metrics":
            fixed_detection_report,

        "reliability_metrics":
            reliability_report,

        "review_policy_metrics":
            review_report,

        "unfamiliar_condition_metrics":
            anomaly_report,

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

    anomaly_dataframe.to_csv(

        OUTPUT / "image_anomaly_scores.csv",

        index=False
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

    with open(

        OUTPUT / "final_hrsid_report.json",

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(

            report,

            f,

            indent=4
        )

    print("\nFINAL HRSID EXTERNAL TEST RESULTS")

    print(
        json.dumps(
            report,
            indent=4
        )
    )

    print("\nHRSID EXTERNAL EVALUATION COMPLETED")

    print("Results saved at:", OUTPUT)


if __name__ == "__main__":

    main()
