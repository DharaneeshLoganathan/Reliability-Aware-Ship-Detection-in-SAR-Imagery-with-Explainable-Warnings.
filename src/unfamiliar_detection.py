
from pathlib import Path
from sklearn.ensemble import IsolationForest
from image_enhancement import calculate_quality
import numpy as np
import cv2
import joblib
import json
import csv
import hashlib


FEATURES = [
    "brightness",
    "contrast",
    "local_variation",
    "laplacian_variance"
]


def extract_features(image):

    quality = calculate_quality(image)

    return [
        quality[feature]
        for feature in FEATURES
    ]


def load_features(folder):

    values = []
    filenames = []

    seen = set()

    for path in sorted(folder.glob("*.jpg")):

        digest = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        if digest in seen:
            continue

        seen.add(digest)

        image = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise ValueError(
                f"Cannot read {path}"
            )

        values.append(
            extract_features(image)
        )

        filenames.append(path.name)

    return np.asarray(values), filenames


def anomaly_score(model, features):

    return -model.score_samples(features)


def check_unfamiliar(image, artifact):

    features = np.asarray([
        extract_features(image)
    ])

    score = float(
        anomaly_score(
            artifact["model"],
            features
        )[0]
    )

    threshold = artifact["threshold"]

    return {
        "anomaly_score": score,
        "unfamiliar": bool(score > threshold)
    }


def main():

    root = Path(__file__).resolve().parents[1]

    dataset = (
        root
        / "processed_dataset"
        / "SSDD_YOLO_v2"
    )

    model_dir = root / "models"

    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output = (
        root / "results"
        / "unfamiliar_detection"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Extracting SAR quality features...")

    train_features, train_names = load_features(
        dataset / "images" / "train"
    )

    val_features, val_names = load_features(
        dataset / "images" / "val"
    )

    print(
        "Unique training images:",
        len(train_features)
    )

    print(
        "Unique validation images:",
        len(val_features)
    )

    print("\nTraining Isolation Forest...")

    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=42,
        n_jobs=-1
    )

    model.fit(train_features)

    train_scores = anomaly_score(
        model,
        train_features
    )

    val_scores = anomaly_score(
        model,
        val_features
    )

    threshold = float(
        np.percentile(val_scores, 95)
    )

    artifact = {
        "model": model,
        "threshold": threshold,
        "features": FEATURES,
        "random_seed": 42
    }

    model_path = (
        model_dir / "isolation_forest.pkl"
    )

    joblib.dump(
        artifact,
        model_path
    )

    rows = []

    for name, values, score in zip(
        val_names,
        val_features,
        val_scores
    ):

        row = {
            "image": name
        }

        row.update({
            feature: float(value)
            for feature, value in zip(
                FEATURES,
                values
            )
        })

        row["anomaly_score"] = float(score)

        row["unfamiliar"] = int(
            score > threshold
        )

        rows.append(row)

    with open(
        output / "validation_anomaly_scores.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()

        writer.writerows(rows)

    familiar = int(
        np.sum(val_scores <= threshold)
    )

    unfamiliar = int(
        np.sum(val_scores > threshold)
    )

    report = {
        "unique_training_images": len(train_features),
        "unique_validation_images": len(val_features),
        "anomaly_threshold": threshold,
        "training_mean_score": float(
            np.mean(train_scores)
        ),
        "validation_mean_score": float(
            np.mean(val_scores)
        ),
        "validation_familiar": familiar,
        "validation_unfamiliar": unfamiliar,
        "validation_warning_rate": (
            unfamiliar / len(val_features)
        )
    }

    with open(
        output / "isolation_forest_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nISOLATION FOREST RESULTS")

    print(
        "Anomaly threshold:",
        round(threshold, 6)
    )

    print(
        "Familiar images:",
        familiar
    )

    print(
        "Unfamiliar images:",
        unfamiliar
    )

    print(
        "Validation warning rate:",
        round(
            report["validation_warning_rate"] * 100,
            2
        ),
        "%"
    )

    print(
        "Model saved at:",
        model_path
    )

    print("\nISOLATION FOREST TRAINING COMPLETED")


if __name__ == "__main__":
    main()
