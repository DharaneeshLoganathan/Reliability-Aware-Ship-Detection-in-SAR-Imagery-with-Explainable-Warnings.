
from pathlib import Path
from ultralytics import YOLO
from image_enhancement import (
    generate_variants,
    calculate_quality
)
import cv2
import numpy as np
import csv


def calculate_iou(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])

    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0, x2 - x1)
        * max(0, y2 - y1)
    )

    area_a = (
        (a[2] - a[0])
        * (a[3] - a[1])
    )

    area_b = (
        (b[2] - b[0])
        * (b[3] - b[1])
    )

    union = area_a + area_b - intersection

    return intersection / (union + 1e-8)


def detect(model, image):

    result = model.predict(
        source=image,
        imgsz=640,
        conf=0.25,
        iou=0.7,
        device=0,
        verbose=False
    )[0]

    if result.boxes is None:
        return np.empty((0, 5))

    boxes = result.boxes.xyxy.cpu().numpy()

    scores = result.boxes.conf.cpu().numpy()

    return np.column_stack((boxes, scores))


def read_labels(path, width, height):

    boxes = []

    for line in path.read_text().splitlines():

        _, xc, yc, w, h = map(
            float, line.split()
        )

        x1 = (xc - w / 2) * width
        y1 = (yc - h / 2) * height

        x2 = (xc + w / 2) * width
        y2 = (yc + h / 2) * height

        boxes.append([x1, y1, x2, y2])

    return boxes


def match_boxes(predictions, references):

    matches = {}

    used = set()

    order = sorted(
        range(len(predictions)),
        key=lambda i: predictions[i][4],
        reverse=True
    )

    for i in order:

        best_iou = 0.0

        best_index = -1

        for j, reference in enumerate(references):

            if j in used:
                continue

            iou = calculate_iou(
                predictions[i][:4],
                reference[:4]
            )

            if iou > best_iou:

                best_iou = iou

                best_index = j

        if best_index >= 0 and best_iou >= 0.5:

            used.add(best_index)

            matches[i] = (
                best_index,
                best_iou
            )

    return matches


def save_csv(path, rows):

    if not rows:
        print("No rows to save:", path)
        return

    with open(
        path,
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


def main():

    root = Path(__file__).resolve().parents[1]

    model_path = (
        root / "models"
        / "baseline_yolov8n.pt"
    )

    dataset = (
        root / "processed_dataset"
        / "SSDD_YOLO_v2"
    )

    image_dir = dataset / "images" / "val"

    label_dir = dataset / "labels" / "val"

    output = (
        root / "results"
        / "detection_consistency"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    model = YOLO(str(model_path))

    images = sorted(image_dir.glob("*.jpg"))

    methods = [
        "Original",
        "Lee Filter",
        "CLAHE",
        "Lee + CLAHE"
    ]

    totals = {
        method: {
            "TP": 0,
            "FP": 0,
            "FN": 0
        }
        for method in methods
    }

    image_rows = []

    consistency_rows = []

    for image_path in images:

        original = cv2.imread(str(image_path))

        if original is None:
            raise ValueError(image_path)

        gray = cv2.cvtColor(
            original, cv2.COLOR_BGR2GRAY
        )

        height, width = gray.shape

        ground_truth = read_labels(
            label_dir / f"{image_path.stem}.txt",
            width,
            height
        )

        quality = calculate_quality(gray)

        variants = generate_variants(gray)

        predictions = {}

        for method in methods:

            if method == "Original":

                image = original

            else:

                image = cv2.cvtColor(
                    variants[method],
                    cv2.COLOR_GRAY2BGR
                )

            pred = detect(model, image)

            predictions[method] = pred

            matches = match_boxes(
                pred,
                ground_truth
            )

            tp = len(matches)

            fp = len(pred) - tp

            fn = len(ground_truth) - tp

            totals[method]["TP"] += tp

            totals[method]["FP"] += fp

            totals[method]["FN"] += fn

            image_rows.append({
                "image": image_path.name,
                "method": method,
                "ground_truth_count": len(ground_truth),
                "predicted_count": len(pred),
                "TP": tp,
                "FP": fp,
                "FN": fn,
                **quality
            })

        raw = predictions["Original"]

        variant_matches = {
            method: match_boxes(
                raw,
                predictions[method]
            )
            for method in methods[1:]
        }

        raw_truth_matches = match_boxes(
            raw, ground_truth
        )

        for index, box in enumerate(raw):

            confidence_values = [float(box[4])]

            iou_values = []

            for method in methods[1:]:

                mapping = variant_matches[method]

                if index in mapping:

                    j, iou = mapping[index]

                    confidence_values.append(
                        float(predictions[method][j][4])
                    )

                    iou_values.append(iou)

            persistence = (
                len(confidence_values) / len(methods)
            )

            consistency_rows.append({
                "image": image_path.name,
                "detection_id": index,
                "original_confidence": float(box[4]),
                "persistence": persistence,
                "mean_confidence": float(
                    np.mean(confidence_values)
                ),
                "confidence_std": float(
                    np.std(confidence_values)
                ),
                "mean_matching_iou": (
                    float(np.mean(iou_values))
                    if iou_values else 0.0
                ),
                **quality,
                "correct_detection": int(
                    index in raw_truth_matches
                )
            })

        print(
            "Processed:",
            image_path.name
        )

    summary = []

    print("\nFINAL METHOD COMPARISON")

    for method, values in totals.items():

        tp = values["TP"]
        fp = values["FP"]
        fn = values["FN"]

        precision = tp / (tp + fp + 1e-8)

        recall = tp / (tp + fn + 1e-8)

        f1 = (
            2 * precision * recall
            / (precision + recall + 1e-8)
        )

        summary.append({
            "method": method,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        })

        print(
            f"{method}: "
            f"Precision={precision:.4f}, "
            f"Recall={recall:.4f}, "
            f"F1={f1:.4f}"
        )

    save_csv(
        output / "method_comparison.csv",
        summary
    )

    save_csv(
        output / "image_metrics.csv",
        image_rows
    )

    save_csv(
        output / "consistency_features.csv",
        consistency_rows
    )

    print("\nDETECTION CONSISTENCY COMPLETED")

    print("Results saved at:", output)


if __name__ == "__main__":
    main()
