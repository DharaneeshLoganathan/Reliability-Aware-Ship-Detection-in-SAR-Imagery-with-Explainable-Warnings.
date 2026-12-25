
from pathlib import Path
from ultralytics import YOLO
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    roc_auc_score,
    average_precision_score
)
from image_enhancement import (
    generate_variants,
    calculate_quality
)
from detection_consistency import (
    detect,
    match_boxes,
    read_labels,
    save_csv
)
from unfamiliar_detection import check_unfamiliar

import numpy as np
import cv2
import joblib
import json
import hashlib


FEATURES = [
    "original_confidence",
    "persistence",
    "mean_confidence",
    "confidence_std",
    "mean_matching_iou",
    "brightness",
    "contrast",
    "local_variation",
    "laplacian_variance",
    "anomaly_score"
]


def extract_detection_features(
    detector,
    original,
    isolation_artifact
):

    gray = cv2.cvtColor(
        original,
        cv2.COLOR_BGR2GRAY
    )

    quality = calculate_quality(gray)

    unfamiliar = check_unfamiliar(
        gray,
        isolation_artifact
    )

    variants = generate_variants(gray)

    raw = detect(detector, original)

    variant_predictions = {}

    variant_matches = {}

    for method in [
        "Lee Filter",
        "CLAHE",
        "Lee + CLAHE"
    ]:

        image = cv2.cvtColor(
            variants[method],
            cv2.COLOR_GRAY2BGR
        )

        predictions = detect(
            detector, image
        )

        variant_predictions[method] = predictions

        variant_matches[method] = match_boxes(
            raw,
            predictions
        )

    rows = []

    for index, box in enumerate(raw):

        scores = [float(box[4])]

        ious = []

        for method, mapping in variant_matches.items():

            if index in mapping:

                match_index, iou = mapping[index]

                confidence = variant_predictions[
                    method
                ][match_index][4]

                scores.append(
                    float(confidence)
                )

                ious.append(iou)

        rows.append({

            "original_confidence": float(box[4]),

            "persistence": len(scores) / 4,

            "mean_confidence": float(
                np.mean(scores)
            ),

            "confidence_std": float(
                np.std(scores)
            ),

            "mean_matching_iou": (
                float(np.mean(ious))
                if ious else 0.0
            ),

            **quality,

            "anomaly_score": unfamiliar[
                "anomaly_score"
            ]
        })

    return raw, rows


def collect_partition(
    detector,
    isolation_artifact,
    dataset,
    partition
):

    image_dir = (
        dataset / "images" / partition
    )

    label_dir = (
        dataset / "labels" / partition
    )

    rows = []

    image_summary = []

    seen = set()

    for path in sorted(image_dir.glob("*.jpg")):

        digest = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        if digest in seen:
            continue

        seen.add(digest)

        original = cv2.imread(str(path))

        if original is None:
            raise ValueError(path)

        height, width = original.shape[:2]

        ground_truth = read_labels(
            label_dir / f"{path.stem}.txt",
            width,
            height
        )

        raw, features = extract_detection_features(
            detector,
            original,
            isolation_artifact
        )

        matches = match_boxes(
            raw,
            ground_truth
        )

        for index, row in enumerate(features):

            rows.append({

                "image": path.name,

                "detection_id": index,

                **row,

                "correct_detection": int(
                    index in matches
                )
            })

        image_summary.append({

            "image": path.name,

            "ground_truth": len(ground_truth),

            "predictions": len(raw),

            "correct": len(matches),

            "incorrect": (
                len(raw) - len(matches)
            ),

            "missed": (
                len(ground_truth) - len(matches)
            )
        })

        print(
            partition,
            path.name,
            "processed"
        )

    return rows, image_summary


def get_xy(rows):

    x = np.asarray([

        [row[feature] for feature in FEATURES]

        for row in rows

    ], dtype=np.float64)

    y = np.asarray([

        row["correct_detection"]

        for row in rows

    ], dtype=int)

    return x, y


def logit(scores):

    scores = np.clip(
        scores,
        1e-4,
        1 - 1e-4
    )

    return np.log(
        scores / (1 - scores)
    ).reshape(-1, 1)


def calculate_metrics(y, scores):

    result = {

        "brier_score": float(
            brier_score_loss(y, scores)
        )
    }

    if len(np.unique(y)) == 2:

        result["roc_auc"] = float(
            roc_auc_score(y, scores)
        )

        result["error_average_precision"] = float(
            average_precision_score(
                1 - y,
                1 - scores
            )
        )

    return result


def main():

    root = Path(__file__).resolve().parents[1]

    dataset = (
        root / "processed_dataset"
        / "SSDD_YOLO_v2"
    )

    output = (
        root / "results"
        / "reliability"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    detector = YOLO(

        str(
            root / "models"
            / "baseline_yolov8n.pt"
        )
    )

    isolation_artifact = joblib.load(

        root / "models"
        / "isolation_forest.pkl"
    )

    print(
        "\nEXTRACTING RELIABILITY TRAINING FEATURES"
    )

    train_rows, train_images = collect_partition(
        detector,
        isolation_artifact,
        dataset,
        "reliability"
    )

    print(
        "\nEXTRACTING CALIBRATION FEATURES"
    )

    cal_rows, cal_images = collect_partition(
        detector,
        isolation_artifact,
        dataset,
        "calibration"
    )

    save_csv(
        output / "reliability_training.csv",
        train_rows
    )

    save_csv(
        output / "reliability_calibration.csv",
        cal_rows
    )

    save_csv(
        output / "training_image_summary.csv",
        train_images
    )

    save_csv(
        output / "calibration_image_summary.csv",
        cal_images
    )

    if not train_rows or not cal_rows:

        raise RuntimeError(
            "No detection features extracted"
        )

    x_train, y_train = get_xy(train_rows)

    x_cal, y_cal = get_xy(cal_rows)

    print("\nTRAINING DATA")

    print(
        "Correct detections:",
        int(np.sum(y_train == 1))
    )

    print(
        "Incorrect detections:",
        int(np.sum(y_train == 0))
    )

    if len(np.unique(y_train)) < 2:

        raise RuntimeError(
            "Both classes are required for training"
        )

    if min(np.bincount(y_train)) < 10:

        print(
            "WARNING: Very few minority-class examples"
        )

    print("\nTRAINING RANDOM FOREST")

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

    rf_scores = model.predict_proba(
        x_cal
    )[:, 1]

    raw_scores = x_cal[:, 0]

    baseline_metrics = calculate_metrics(
        y_cal,
        raw_scores
    )

    rf_metrics = calculate_metrics(
        y_cal,
        rf_scores
    )

    calibrator = None

    calibrated_scores = rf_scores.copy()

    if (
        len(np.unique(y_cal)) == 2
        and min(np.bincount(y_cal)) >= 5
    ):

        calibrator = LogisticRegression(
            random_state=42
        )

        calibrator.fit(
            logit(rf_scores),
            y_cal
        )

        calibrated_scores = (
            calibrator.predict_proba(
                logit(rf_scores)
            )[:, 1]
        )

    else:

        print(
            "WARNING: Insufficient calibration examples"
        )

        print(
            "Reliability scores remain uncalibrated"
        )

    artifact = {

        "model": model,

        "calibrator": calibrator,

        "features": FEATURES,

        "calibrated": calibrator is not None,

        "random_seed": 42
    }

    model_path = (
        root / "models"
        / "reliability_model.pkl"
    )

    joblib.dump(
        artifact,
        model_path
    )

    for row, rf, calibrated in zip(
        cal_rows,
        rf_scores,
        calibrated_scores
    ):

        row["rf_score"] = float(rf)

        row["reliability_score"] = float(
            calibrated
        )

    save_csv(
        output / "calibration_predictions.csv",
        cal_rows
    )

    report = {

        "training_detections": len(y_train),

        "training_correct": int(
            np.sum(y_train == 1)
        ),

        "training_incorrect": int(
            np.sum(y_train == 0)
        ),

        "calibration_detections": len(y_cal),

        "calibration_correct": int(
            np.sum(y_cal == 1)
        ),

        "calibration_incorrect": int(
            np.sum(y_cal == 0)
        ),

        "raw_confidence_metrics": baseline_metrics,

        "random_forest_metrics": rf_metrics,

        "calibration_fit_metrics": calculate_metrics(
            y_cal,
            calibrated_scores
        ),

        "calibrated": calibrator is not None,

        "feature_importance": {

            feature: float(importance)

            for feature, importance in zip(
                FEATURES,
                model.feature_importances_
            )
        }
    }

    with open(
        output / "reliability_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nRELIABILITY MODEL RESULTS")

    print(
        json.dumps(report, indent=4)
    )

    print("\nMODEL SAVED:", model_path)

    print("\nRANDOM FOREST TRAINING COMPLETED")


if __name__ == "__main__":
    main()
