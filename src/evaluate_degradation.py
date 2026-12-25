
from pathlib import Path
from ultralytics import YOLO

import cv2
import numpy as np
import pandas as pd
import joblib
import json

from train_reliability import (
    extract_detection_features,
    calculate_metrics
)

from unfamiliar_detection import (
    check_unfamiliar
)

from detection_consistency import (
    match_boxes,
    read_labels
)

from evaluate_ssdd import (
    predict_scores,
    review_metrics,
    safe_divide
)


ROOT = Path(__file__).resolve().parents[1]

DATASET = (

    ROOT / "processed_dataset"

    / "SSDD_YOLO_v2"
)

OUTPUT = (

    ROOT / "results"

    / "final_evaluation"

    / "DEGRADATION"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)


CONDITIONS = {

    "original": (
        "original", 0
    ),

    "darkening_mild": (
        "darkening", 0.55
    ),

    "darkening_severe": (
        "darkening", 0.20
    ),

    "blur_mild": (
        "blur", 1.5
    ),

    "blur_severe": (
        "blur", 3.5
    ),

    "noise_mild": (
        "noise", 4.0
    ),

    "noise_severe": (
        "noise", 1.0
    )
}


def apply_degradation(
    image,
    method,
    severity,
    seed
):

    if method == "original":

        return image.copy()

    if method == "darkening":

        result = (

            image.astype(np.float32)

            * severity
        )

        return np.clip(

            result,

            0,

            255

        ).astype(np.uint8)

    if method == "blur":

        return cv2.GaussianBlur(

            image,

            (0, 0),

            sigmaX=severity,

            sigmaY=severity
        )

    if method == "noise":

        rng = np.random.default_rng(
            seed
        )

        height, width = image.shape[:2]

        noise = rng.gamma(

            shape=severity,

            scale=1.0 / severity,

            size=(height, width, 1)
        )

        result = (

            image.astype(np.float32)

            * noise
        )

        return np.clip(

            result,

            0,

            255

        ).astype(np.uint8)

    raise ValueError(
        "Unknown degradation method"
    )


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

    with open(

        ROOT / "results"

        / "review_policy"

        / "review_policy.json",

        encoding="utf-8"

    ) as f:

        policies = json.load(f)[
            "policies"
        ]

    image_dir = (

        DATASET / "images" / "test"
    )

    label_dir = (

        DATASET / "labels" / "test"
    )

    images = sorted(
        image_dir.glob("*.jpg")
    )

    if len(images) != 232:

        raise ValueError(
            "Unexpected test image count"
        )

    summary = []

    policy_rows = []

    all_image_rows = []

    all_detection_rows = []

    # =============================================
    # TEST ALL IMAGE CONDITIONS
    # =============================================

    for condition, settings in CONDITIONS.items():

        method, severity = settings

        print("\nTESTING:", condition)

        tp = fp = fn = 0

        anomaly_count = 0

        detection_rows = []

        ground_truth_count = 0

        for index, path in enumerate(images):

            original = cv2.imread(
                str(path)
            )

            if original is None:

                raise ValueError(path)

            modified = apply_degradation(

                original,

                method,

                severity,

                seed=42 + index
            )

            gray = cv2.cvtColor(

                modified,

                cv2.COLOR_BGR2GRAY
            )

            height, width = gray.shape

            ground_truth = read_labels(

                label_dir / f"{path.stem}.txt",

                width,

                height
            )

            ground_truth_count += len(
                ground_truth
            )

            anomaly = check_unfamiliar(

                gray,

                isolation
            )

            anomaly_count += int(

                anomaly["unfamiliar"]
            )

            raw, rows = extract_detection_features(

                detector,

                modified,

                isolation
            )

            matches = match_boxes(

                raw,

                ground_truth
            )

            current_tp = len(matches)

            current_fp = len(raw) - current_tp

            current_fn = (

                len(ground_truth) - current_tp
            )

            tp += current_tp

            fp += current_fp

            fn += current_fn

            all_image_rows.append({

                "condition": condition,

                "image": path.name,

                "ground_truth": len(
                    ground_truth
                ),

                "TP": current_tp,

                "FP": current_fp,

                "FN": current_fn,

                "anomaly_score":
                    anomaly["anomaly_score"],

                "unfamiliar": int(
                    anomaly["unfamiliar"]
                )
            })

            for detection_id, row in enumerate(rows):

                detection_rows.append({

                    "condition": condition,

                    "image": path.name,

                    "detection_id":
                        detection_id,

                    **row,

                    "correct_detection": int(

                        detection_id in matches
                    )
                })

            if (index + 1) % 25 == 0:

                print(

                    f"{index + 1}/{len(images)} "

                    "images processed"
                )

        # =========================================
        # DETECTION AND ANOMALY METRICS
        # =========================================

        result = {

            "condition": condition,

            "images": len(images),

            "ground_truth_ships":
                ground_truth_count,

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
            ),

            "unfamiliar_images":
                anomaly_count,

            "image_warning_rate":

                anomaly_count / len(images)
        }

        dataframe = pd.DataFrame(
            detection_rows
        )

        # =========================================
        # REVIEW POLICY COMPARISON
        # =========================================

        if not dataframe.empty:

            y = dataframe[
                "correct_detection"
            ].to_numpy()

            raw_yolo = dataframe[
                "original_confidence"
            ].to_numpy()

            rf_raw, rf_calibrated = (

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

                "proposed_rf_plus_anomaly": (
                    rf_calibrated, True
                )
            }

            for name, (scores, use_anomaly) in methods.items():

                threshold = policies[name][
                    "threshold"
                ]

                review = review_metrics(

                    scores,

                    threshold,

                    y,

                    unfamiliar,

                    use_anomaly,

                    ground_truth_count
                )

                probability_metrics = (

                    calculate_metrics(
                        y, scores
                    )
                )

                policy_rows.append({

                    "condition": condition,

                    "method": name,

                    **review,

                    **probability_metrics
                })

                warnings = scores <= threshold

                if use_anomaly:

                    warnings = (
                        warnings | unfamiliar
                    )

                dataframe[name + "_warning"] = (
                    warnings.astype(int)
                )

                dataframe[name + "_score"] = (
                    scores
                )

            all_detection_rows.extend(

                dataframe.to_dict(
                    orient="records"
                )
            )

        summary.append(result)

        print(

            json.dumps(

                result,

                indent=4
            )
        )

    # =============================================
    # SAVE EXPERIMENTAL RESULTS
    # =============================================

    pd.DataFrame(summary).to_csv(

        OUTPUT / "degradation_comparison.csv",

        index=False
    )

    pd.DataFrame(policy_rows).to_csv(

        OUTPUT / "degradation_review_comparison.csv",

        index=False
    )

    pd.DataFrame(all_image_rows).to_csv(

        OUTPUT / "degradation_image_results.csv",

        index=False
    )

    pd.DataFrame(all_detection_rows).to_csv(

        OUTPUT / "degradation_detection_results.csv",

        index=False
    )

    report = {

        "conditions":

            list(CONDITIONS.keys()),

        "detection_results":
            summary,

        "review_policy_results":
            policy_rows
    }

    with open(

        OUTPUT / "degradation_report.json",

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(

            report,

            f,

            indent=4
        )

    print("\nFINAL DEGRADATION SUMMARY")

    print(

        pd.DataFrame(summary).to_string(
            index=False
        )
    )

    print("\nDEGRADATION EVALUATION COMPLETED")

    print("Results saved at:", OUTPUT)


if __name__ == "__main__":

    main()
