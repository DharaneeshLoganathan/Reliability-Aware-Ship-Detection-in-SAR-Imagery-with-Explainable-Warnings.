
from pathlib import Path
import numpy as np
import hashlib
import random
import json
import csv


FEATURES = [
    "brightness",
    "contrast",
    "local_variation",
    "laplacian_variance"
]

METHODS = [
    "Original",
    "Lee Filter",
    "CLAHE",
    "Lee + CLAHE"
]

MIN_GAIN = 0.005


def calculate_metrics(tp, fp, fn):

    precision = tp / (tp + fp + 1e-8)

    recall = tp / (tp + fn + 1e-8)

    f1 = (
        2 * precision * recall
        / (precision + recall + 1e-8)
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def load_data(path):

    records = {}

    with open(
        path,
        newline="",
        encoding="utf-8"
    ) as file:

        for row in csv.DictReader(file):

            name = row["image"]

            method = row["method"]

            if name not in records:
                records[name] = {}

            records[name][method] = row

    for name, row in records.items():

        if set(row) != set(METHODS):
            raise ValueError(
                f"Incomplete methods: {name}"
            )

    return records


def select_method(record, rule):

    if rule["method"] == "Original":
        return "Original"

    feature = rule["feature"]

    value = float(
        record["Original"][feature]
    )

    threshold = rule["threshold"]

    if rule["direction"] == "above":

        valid = value >= threshold

    else:

        valid = value <= threshold

    return (
        rule["method"]
        if valid else "Original"
    )


def evaluate(records, rule):

    tp = fp = fn = 0

    enhanced_count = 0

    for record in records.values():

        method = select_method(
            record,
            rule
        )

        row = record[method]

        tp += int(row["TP"])
        fp += int(row["FP"])
        fn += int(row["FN"])

        if method != "Original":
            enhanced_count += 1

    metrics = calculate_metrics(
        tp, fp, fn
    )

    metrics["enhanced_images"] = (
        enhanced_count
    )

    return metrics


def fit_rule(records):

    best_rule = {
        "method": "Original"
    }

    baseline = evaluate(
        records,
        best_rule
    )

    best_f1 = baseline["f1"]

    for feature in FEATURES:

        values = [
            float(row["Original"][feature])
            for row in records.values()
        ]

        thresholds = np.unique(
            np.percentile(
                values,
                [15, 25, 40, 50, 60, 75, 85]
            )
        )

        for threshold in thresholds:

            for direction in [
                "above",
                "below"
            ]:

                for method in METHODS[1:]:

                    rule = {
                        "method": method,
                        "feature": feature,
                        "threshold": float(threshold),
                        "direction": direction
                    }

                    metrics = evaluate(
                        records, rule
                    )

                    count = metrics[
                        "enhanced_images"
                    ]

                    if count < 10:
                        continue

                    if len(records) - count < 10:
                        continue

                    if metrics["f1"] > best_f1:

                        best_f1 = metrics["f1"]

                        best_rule = rule

    if best_f1 - baseline["f1"] < MIN_GAIN:

        return {
            "method": "Original"
        }

    return best_rule


def create_grouped_folds(records, image_dir):

    groups = {}

    for name in records:

        digest = hashlib.sha256(
            (image_dir / name).read_bytes()
        ).hexdigest()

        groups.setdefault(
            digest, []
        ).append(name)

    grouped_images = list(groups.values())

    random.Random(42).shuffle(
        grouped_images
    )

    folds = [[] for _ in range(5)]

    for i, group in enumerate(grouped_images):

        folds[i % 5].extend(group)

    return folds


def main():

    root = Path(__file__).resolve().parents[1]

    csv_path = (
        root / "results"
        / "detection_consistency"
        / "image_metrics.csv"
    )

    image_dir = (
        root / "processed_dataset"
        / "SSDD_YOLO_v2"
        / "images" / "val"
    )

    output = (
        root / "results"
        / "adaptive_enhancement"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    records = load_data(csv_path)

    original_rule = {
        "method": "Original"
    }

    baseline = evaluate(
        records,
        original_rule
    )

    folds = create_grouped_folds(
        records,
        image_dir
    )

    cv_tp = cv_fp = cv_fn = 0

    print("Running grouped cross-validation...")

    for index, fold in enumerate(folds):

        validation_names = set(fold)

        training_records = {
            name: record
            for name, record in records.items()
            if name not in validation_names
        }

        validation_records = {
            name: records[name]
            for name in fold
        }

        rule = fit_rule(
            training_records
        )

        result = evaluate(
            validation_records,
            rule
        )

        cv_tp += result["TP"]

        cv_fp += result["FP"]

        cv_fn += result["FN"]

        print(
            f"Fold {index + 1}: "
            f"Rule={rule}, "
            f"F1={result['f1']:.4f}"
        )

    cv_result = calculate_metrics(
        cv_tp,
        cv_fp,
        cv_fn
    )

    candidate_rule = fit_rule(records)

    if cv_result["f1"] >= (
        baseline["f1"] + MIN_GAIN
    ):

        final_rule = candidate_rule

    else:

        final_rule = original_rule

    final_result = evaluate(
        records,
        final_rule
    )

    report = {
        "baseline": baseline,
        "adaptive_cross_validation": cv_result,
        "candidate_rule": candidate_rule,
        "selected_rule": final_rule,
        "development_result": final_result
    }

    with open(
        output / "adaptive_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    with open(
        output / "enhancement_rule.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_rule,
            file,
            indent=4
        )

    print("\nADAPTIVE ENHANCEMENT RESULTS")

    print(
        "Original F1:",
        round(baseline["f1"], 4)
    )

    print(
        "Adaptive cross-validation F1:",
        round(cv_result["f1"], 4)
    )

    print(
        "Selected rule:",
        final_rule
    )

    print(
        "Selected rule development F1:",
        round(final_result["f1"], 4)
    )

    print(
        "Images selected for enhancement:",
        final_result["enhanced_images"]
    )

    print("\nADAPTIVE SELECTION COMPLETED")

    print("Results saved at:", output)


if __name__ == "__main__":
    main()
