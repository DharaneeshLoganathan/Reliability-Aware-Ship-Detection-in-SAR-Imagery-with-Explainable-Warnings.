
from pathlib import Path
from ultralytics import YOLO

import numpy as np
import pandas as pd
import hashlib
import cv2
import joblib
import json

from train_reliability import (
    extract_detection_features,
    logit
)

from unfamiliar_detection import (
    check_unfamiliar
)

from evaluate_ssdd import (
    predict_scores,
    safe_divide
)


ROOT = Path(__file__).resolve().parents[1]

SOURCE = (

    ROOT / "dataset"

    / "pure background"

    / "pure background"
)

OUTPUT = (

    ROOT / "results"

    / "final_evaluation"

    / "BACKGROUND"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)


def image_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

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

    with open(

        ROOT / "results"

        / "review_policy"

        / "review_policy.json",

        encoding="utf-8"

    ) as f:

        policies = json.load(f)[
            "policies"
        ]

    # =============================================
    # LOAD AND CHECK BACKGROUND IMAGES
    # =============================================

    images = sorted(

        path for path in SOURCE.rglob("*")

        if path.suffix.lower() in {

            ".jpg", ".jpeg", ".png"
        }
    )

    if not images:

        raise RuntimeError(
            "No background images found"
        )

    print(
        "Original background images:",
        len(images)
    )

    ssdd_folder = (

        ROOT / "processed_dataset"

        / "SSDD_YOLO_v2"

        / "images"
    )

    ssdd_hashes = {

        image_hash(path)

        for path in ssdd_folder.rglob("*.jpg")
    }

    seen = set()

    excluded = []

    image_rows = []

    detection_rows = []

    # =============================================
    # PROCESS EVERY BACKGROUND IMAGE
    # =============================================

    for index, path in enumerate(images):

        digest = image_hash(path)

        if digest in ssdd_hashes or digest in seen:

            excluded.append(
                str(path.relative_to(SOURCE))
            )

            continue

        seen.add(digest)

        original_source = cv2.imread(

            str(path),

            cv2.IMREAD_UNCHANGED
        )

        original = cv2.imread(

            str(path),

            cv2.IMREAD_COLOR
        )

        if original is None or original_source is None:

            raise ValueError(
                f"Cannot read {path}"
            )

        name = str(
            path.relative_to(SOURCE)
        )

        gray = cv2.cvtColor(

            original,

            cv2.COLOR_BGR2GRAY
        )

        anomaly = check_unfamiliar(

            gray,

            isolation
        )

        raw, rows = extract_detection_features(

            detector,

            original,

            isolation
        )

        image_rows.append({

            "image": name,

            "source_dtype": str(
                original_source.dtype
            ),

            "false_detections": len(raw),

            "anomaly_score":
                anomaly["anomaly_score"],

            "unfamiliar": int(
                anomaly["unfamiliar"]
            )
        })

        for detection_id, row in enumerate(rows):

            detection_rows.append({

                "image": name,

                "detection_id": detection_id,

                **row,

                "correct_detection": 0
            })

        print(

            f"{index + 1}/{len(images)} "

            f"{path.name} "

            f"| False detections: {len(raw)}"

            f" | Unfamiliar: "
            f"{anomaly['unfamiliar']}"
        )

    # =============================================
    # BACKGROUND FALSE ALARM METRICS
    # =============================================

    image_dataframe = pd.DataFrame(
        image_rows
    )

    dataframe = pd.DataFrame(
        detection_rows
    )

    n_images = len(
        image_dataframe
    )

    if n_images == 0:

        raise RuntimeError(
            "No eligible background images"
        )

    total_false_detections = int(

        image_dataframe[
            "false_detections"
        ].sum()
    )

    false_alarm_images = int(

        (

            image_dataframe[
                "false_detections"
            ] > 0

        ).sum()
    )

    report = {

        "dataset":
            "HRSID pure background",

        "original_images": len(images),

        "evaluated_images": n_images,

        "excluded_duplicates": excluded,

        "source_image_types":

            image_dataframe[
                "source_dtype"
            ].value_counts().to_dict(),

        "total_false_detections":
            total_false_detections,

        "false_alarm_images":
            false_alarm_images,

        "image_false_alarm_rate":

            false_alarm_images / n_images,

        "false_detections_per_image":

            total_false_detections / n_images,

        "unfamiliar_images": int(

            image_dataframe[
                "unfamiliar"
            ].sum()
        ),

        "image_anomaly_warning_rate": float(

            image_dataframe[
                "unfamiliar"
            ].mean()
        )
    }

    # =============================================
    # COMPARE ALL REVIEW POLICIES
    # =============================================

    method_report = {}

    if not dataframe.empty:

        raw_yolo = dataframe[
            "original_confidence"
        ].to_numpy()

        calibrated_yolo = (

            confidence_calibrator.predict_proba(
                logit(raw_yolo)
            )[:, 1]
        )

        rf_scores, calibrated_rf = (

            predict_scores(

                reliability,

                dataframe
            )
        )

        unfamiliar = (

            dataframe[
                "anomaly_score"
            ].to_numpy()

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

        for name, (scores, use_anomaly) in methods.items():

            threshold = policies[name][
                "threshold"
            ]

            warnings = scores <= threshold

            if use_anomaly:

                warnings = (
                    warnings | unfamiliar
                )

            unflagged = dataframe.loc[
                ~warnings
            ]

            remaining_false = int(
                np.sum(~warnings)
            )

            remaining_images = (
                unflagged["image"].nunique()
            )

            method_report[name] = {

                "threshold": float(
                    threshold
                ),

                "flagged_false_detections": int(

                    np.sum(warnings)
                ),

                "unflagged_false_detections":
                    remaining_false,

                "false_detection_warning_rate":

                    safe_divide(

                        np.sum(warnings),

                        len(scores)
                    ),

                "images_with_unflagged_false_detections":

                    int(remaining_images),

                "unflagged_image_false_alarm_rate":

                    remaining_images / n_images,

                "unflagged_false_detections_per_image":

                    remaining_false / n_images
            }

            dataframe[name + "_score"] = scores

            dataframe[name + "_warning"] = (

                warnings.astype(int)
            )

    else:

        print(
            "No false detections generated."
        )

    report["review_policy_results"] = (
        method_report
    )

    # =============================================
    # SAVE RESULTS
    # =============================================

    image_dataframe.to_csv(

        OUTPUT / "background_image_results.csv",

        index=False
    )

    dataframe.to_csv(

        OUTPUT / "background_detections.csv",

        index=False
    )

    if method_report:

        pd.DataFrame(
            method_report
        ).T.to_csv(

            OUTPUT / "background_method_comparison.csv"
        )

    with open(

        OUTPUT / "background_report.json",

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(

            report,

            f,

            indent=4
        )

    print("\nFINAL BACKGROUND EVALUATION RESULTS")

    print(

        json.dumps(

            report,

            indent=4
        )
    )

    print("\nBACKGROUND EVALUATION COMPLETED")

    print("Results saved at:", OUTPUT)


if __name__ == "__main__":

    main()
