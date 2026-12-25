
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import shap
import joblib
import csv
import json


def logit(scores):

    scores = np.clip(
        scores,
        1e-4,
        1 - 1e-4
    )

    return np.log(
        scores / (1 - scores)
    ).reshape(-1, 1)


def load_rows(path):

    with open(
        path,
        newline="",
        encoding="utf-8"
    ) as file:

        return list(csv.DictReader(file))


def main():

    root = Path(__file__).resolve().parents[1]

    output = root / "results" / "shap"

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    artifact = joblib.load(
        root / "models"
        / "reliability_model.pkl"
    )

    model = artifact["model"]

    features = artifact["features"]

    csv_path = (
        root / "results"
        / "reliability"
        / "calibration_predictions.csv"
    )

    rows = load_rows(csv_path)

    x = np.asarray([

        [
            float(row[feature])
            for feature in features
        ]

        for row in rows

    ])

    y = np.asarray([

        int(row["correct_detection"])

        for row in rows

    ])

    rf_scores = model.predict_proba(x)[:, 1]

    reliability_scores = np.asarray([

        float(row["reliability_score"])

        for row in rows

    ])

    raw_scores = np.asarray([

        float(row["original_confidence"])

        for row in rows

    ])

    # Fair comparison: calibrate YOLO confidence alone

    confidence_calibrator = LogisticRegression(
        random_state=42
    )

    confidence_calibrator.fit(
        logit(raw_scores),
        y
    )

    calibrated_yolo = (
        confidence_calibrator.predict_proba(
            logit(raw_scores)
        )[:, 1]
    )

    joblib.dump(
        confidence_calibrator,
        root / "models"
        / "confidence_calibrator.pkl"
    )

    print(
        "Calibrated YOLO Brier score:",
        brier_score_loss(y, calibrated_yolo)
    )

    print(
        "Calibrated RF Brier score:",
        brier_score_loss(y, reliability_scores)
    )

    # Initialize SHAP

    print("\nINITIALIZING SHAP EXPLAINER")

    explainer = shap.TreeExplainer(model)

    values = explainer.shap_values(x)

    positive_index = list(
        model.classes_
    ).index(1)

    if isinstance(values, list):

        shap_values = values[positive_index]

    elif np.asarray(values).ndim == 3:

        shap_values = values[
            :, :, positive_index
        ]

    else:

        raise ValueError(
            "Unexpected SHAP output shape"
        )

    base_value = float(

        np.asarray(
            explainer.expected_value
        ).reshape(-1)[positive_index]
    )

    # Verify explanation consistency

    reconstructed = (
        base_value
        + shap_values.sum(axis=1)
    )

    if not np.allclose(
        reconstructed,
        rf_scores,
        atol=1e-5
    ):

        raise ValueError(
            "SHAP additivity check failed"
        )

    print("SHAP additivity check: PASSED")

    explanation = shap.Explanation(

        values=shap_values,

        base_values=np.full(
            len(x),
            base_value
        ),

        data=x,

        feature_names=features
    )

    # Global importance plot

    shap.plots.bar(
        explanation,
        max_display=10,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        output / "shap_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close("all")

    # Global SHAP beeswarm plot

    shap.plots.beeswarm(
        explanation,
        max_display=10,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        output / "shap_beeswarm.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close("all")

    # Select representative development examples

    examples = {

        "lowest_reliability": int(
            np.argmin(reliability_scores)
        ),

        "highest_reliability": int(
            np.argmax(reliability_scores)
        )
    }

    incorrect = np.flatnonzero(y == 0)

    if len(incorrect) > 0:

        examples[
            "incorrect_high_yolo_confidence"
        ] = int(

            incorrect[
                np.argmax(raw_scores[incorrect])
            ]
        )

    warnings = []

    # Local SHAP explanations

    for name, index in examples.items():

        shap.plots.waterfall(
            explanation[index],
            max_display=10,
            show=False
        )

        plt.savefig(
            output / f"{name}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close("all")

        contributions = shap_values[index]

        negative_indices = [

            i for i in np.argsort(contributions)

            if contributions[i] < 0

        ][:3]

        reasons = [

            {
                "feature": features[i],

                "value": float(x[index, i]),

                "shap_contribution": float(
                    contributions[i]
                )
            }

            for i in negative_indices
        ]

        result = {

            "example": name,

            "image": rows[index]["image"],

            "detection_id": rows[index][
                "detection_id"
            ],

            "yolo_confidence": float(
                raw_scores[index]
            ),

            "rf_probability": float(
                rf_scores[index]
            ),

            "reliability_score": float(
                reliability_scores[index]
            ),

            "correct_detection": int(y[index]),

            "negative_factors": reasons
        }

        warnings.append(result)

        print("\n", name.upper())

        print(
            json.dumps(
                result,
                indent=4
            )
        )

    # Save explanation data

    with open(
        output / "example_explanations.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            warnings,
            file,
            indent=4
        )

    importance = {
        features[i]: float(
            np.mean(
                np.abs(shap_values[:, i])
            )
        )

        for i in range(len(features))
    }

    importance = dict(

        sorted(
            importance.items(),
            key=lambda item: item[1],
            reverse=True
        )
    )

    report = {

        "explained_detections": len(x),

        "shap_base_probability": base_value,

        "mean_absolute_shap": importance,

        "calibrated_yolo_brier_fit": float(
            brier_score_loss(
                y,
                calibrated_yolo
            )
        ),

        "calibrated_rf_brier_fit": float(
            brier_score_loss(
                y,
                reliability_scores
            )
        )
    }

    with open(
        output / "shap_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nGLOBAL SHAP REPORT")

    print(
        json.dumps(
            report,
            indent=4
        )
    )

    print("\nSHAP EXPLAINABILITY COMPLETED")

    print("Results saved at:", output)


if __name__ == "__main__":
    main()
