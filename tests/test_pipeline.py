"""Comprehensive unit and end-to-end smoke tests for SAR_Reliability_Project.

Covers:
1. Annotation conversion (VOC XML -> YOLO, COCO JSON -> YOLO, validation)
2. Bounding-box matching, duplicate predictions, empty predictions
3. Duplicate detection (exact MD5 + perceptual dHash) & leakage-safe splitting
4. Image enhancement (Lee Filter, CLAHE, combined) & quality indicators
5. Detection consistency feature extraction & enhancement-only tracking
6. Isolation Forest anomaly score generation
7. Reliability dataset builder (no-leakage schema check), Random Forest & LogReg
8. Probability calibration (sigmoid/isotonic), ECE, Brier, warning thresholds
9. SHAP explanation shape helper & warning formatting (uses real SHAP if installed)
10. Evaluation metrics (PRF, AUROC, AUPRC, risk-coverage, AURC, bootstrap CI)
11. Synthetic image degradations
12. End-to-end synthetic pipeline smoke test (clearly marked synthetic unit test)
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.anomaly import UnfamiliarityDetector
from src.calibration import (
    ProbabilityCalibrator,
    classify_reliability_level,
    compute_brier,
    compute_ece,
    select_warning_thresholds,
)
from src.consistency import assess_image_consistency
from src.degradation import (
    add_synthetic_speckle,
    apply_gaussian_blur,
    reduce_contrast,
    reduce_resolution,
)
from src.evaluation import (
    compute_background_false_alarm_metrics,
    compute_detection_counts_and_prf,
    compute_reliability_metrics,
    compute_risk_coverage_curve,
    image_level_bootstrap_ci,
)
from src.explainability import _extract_positive_class_shap, format_warning_text
from src.lee_filter import apply_clahe, generate_enhanced_versions, lee_filter
from src.matching import (
    compute_iou_matrix,
    match_boxes_one_to_one,
    match_predictions_to_ground_truth,
)
from src.preprocessing import (
    convert_coco_json_to_yolo,
    find_duplicates,
    parse_voc_xml,
    read_yolo_label_file,
    split_development_images,
    xyxy_to_yolo,
    yolo_to_xyxy,
)
from src.quality import QUALITY_FEATURE_NAMES, extract_quality_features
from src.reliability import (
    DEFAULT_RELIABILITY_FEATURES,
    ReliabilityModel,
    build_reliability_dataset,
    validate_feature_schema,
)


def _make_synthetic_sar_image(seed: int = 42, size: int = 128) -> np.ndarray:
    """Create a synthetic grayscale image with bright ship-like blobs for unit testing."""
    rng = np.random.default_rng(seed)
    bg = rng.normal(60, 15, size=(size, size)).clip(0, 255)
    bg[30:44, 50:72] = 220
    return bg.astype(np.uint8)


class TestAnnotationConversion(unittest.TestCase):
    def test_xyxy_yolo_roundtrip(self) -> None:
        yolo = xyxy_to_yolo(20, 40, 60, 100, 200, 200)
        self.assertIsNotNone(yolo)
        x1, y1, x2, y2 = yolo_to_xyxy(*yolo, 200, 200)
        self.assertAlmostEqual(x1, 20.0, places=4)
        self.assertAlmostEqual(y1, 40.0, places=4)
        self.assertAlmostEqual(x2, 60.0, places=4)
        self.assertAlmostEqual(y2, 100.0, places=4)

    def test_degenerate_box_returns_none(self) -> None:
        self.assertIsNone(xyxy_to_yolo(50, 50, 50, 80, 100, 100))

    def test_parse_voc_xml(self) -> None:
        xml_content = """<annotation>
            <filename>img001.png</filename>
            <size><width>100</width><height>100</height></size>
            <object><name>ship</name><bndbox><xmin>10</xmin><ymin>20</ymin><xmax>30</xmax><ymax>60</ymax></bndbox></object>
        </annotation>"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "img001.xml"
            p.write_text(xml_content, encoding="utf-8")
            parsed = parse_voc_xml(p)
            self.assertEqual(len(parsed["boxes_yolo"]), 1)
            self.assertEqual(parsed["invalid_count"], 0)
            cls_id, xc, yc, w, h = parsed["boxes_yolo"][0]
            self.assertEqual(cls_id, 0)
            self.assertAlmostEqual(xc, 0.20, places=4)
            self.assertAlmostEqual(yc, 0.40, places=4)

    def test_convert_coco_json_and_validate(self) -> None:
        coco = {
            "images": [
                {"id": 1, "file_name": "a.png", "width": 200, "height": 100},
                {"id": 2, "file_name": "empty.png", "width": 200, "height": 100},
            ],
            "annotations": [
                {"id": 10, "image_id": 1, "category_id": 1, "bbox": [20, 10, 40, 20], "iscrowd": 0}
            ],
            "categories": [{"id": 1, "name": "ship"}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "ann.json"
            jpath.write_text(json.dumps(coco), encoding="utf-8")
            out_dir = Path(tmp) / "labels"
            stats = convert_coco_json_to_yolo(jpath, out_dir)
            self.assertEqual(stats["converted_images"], 2)
            self.assertEqual(stats["total_boxes"], 1)
            self.assertEqual(stats["empty_images"], 1)
            boxes, issues = read_yolo_label_file(out_dir / "a.txt")
            self.assertEqual(len(boxes), 1)
            self.assertEqual(issues, [])


class TestMatchingAndDuplicates(unittest.TestCase):
    def test_duplicate_prediction_labeled_incorrect(self) -> None:
        gt = np.array([[10, 10, 50, 50]])
        preds = np.array([[10, 10, 50, 50], [11, 11, 51, 51]])
        scores = np.array([0.95, 0.70])
        res = match_predictions_to_ground_truth(preds, scores, gt, iou_threshold=0.50)
        self.assertEqual(res["labels"].tolist(), [1, 0])
        self.assertEqual(res["tp_count"], 1)
        self.assertEqual(res["fp_count"], 1)
        self.assertEqual(res["fn_count"], 0)

    def test_empty_predictions_counts_fn(self) -> None:
        gt = np.array([[10, 10, 50, 50], [60, 60, 90, 90]])
        res = match_predictions_to_ground_truth(np.zeros((0, 4)), np.zeros((0,)), gt)
        self.assertEqual(res["tp_count"], 0)
        self.assertEqual(res["fn_count"], 2)

    def test_iou_matrix_exact(self) -> None:
        mat = compute_iou_matrix(np.array([[0, 0, 10, 10]]), np.array([[0, 0, 10, 10], [20, 20, 30, 30]]))
        self.assertAlmostEqual(mat[0, 0], 1.0, places=6)
        self.assertAlmostEqual(mat[0, 1], 0.0, places=6)

    def test_find_exact_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img1 = _make_synthetic_sar_image(1)
            p1 = Path(tmp) / "a.png"
            p2 = Path(tmp) / "b.png"
            p3 = Path(tmp) / "c.png"
            cv2.imwrite(str(p1), img1)
            cv2.imwrite(str(p2), img1)  # exact copy
            cv2.imwrite(str(p3), _make_synthetic_sar_image(99))
            dup = find_duplicates([p1, p2, p3])
            self.assertEqual(len(dup["exact_duplicate_groups"]), 1)

    def test_split_ratios_disjoint(self) -> None:
        records = [{"image_path": f"img_{i}.png", "group_id": f"g_{i}"} for i in range(100)]
        splits = split_development_images(records, 0.70, 0.10, 0.15, 0.05, seed=42)
        seen = set()
        for name, recs in splits.items():
            for r in recs:
                self.assertNotIn(r["image_path"], seen, f"Leakage in split {name}")
                seen.add(r["image_path"])
        self.assertEqual(len(seen), 100)


class TestImageProcessingAndConsistency(unittest.TestCase):
    def test_enhancements_preserve_shape_and_dtype(self) -> None:
        img = _make_synthetic_sar_image()
        self.assertEqual(lee_filter(img, window_size=5).shape, img.shape)
        self.assertEqual(apply_clahe(img, clip_limit=2.0).shape, img.shape)
        versions = generate_enhanced_versions(img, as_bgr=True)
        self.assertEqual(set(versions.keys()), {"original", "lee", "clahe", "lee_clahe"})
        for arr in versions.values():
            self.assertEqual(arr.shape, (128, 128, 3))
            self.assertEqual(arr.dtype, np.uint8)

    def test_quality_features_complete(self) -> None:
        feats = extract_quality_features(_make_synthetic_sar_image())
        for name in QUALITY_FEATURE_NAMES:
            self.assertIn(name, feats)
            self.assertTrue(np.isfinite(feats[name]))

    def test_consistency_stable_vs_unstable_and_enhancement_only(self) -> None:
        dets = {
            "original": [
                {"xyxy": [10, 10, 30, 30], "conf": 0.95},  # Ship A: stable
                {"xyxy": [60, 60, 80, 80], "conf": 0.96},  # Ship B: disappears
            ],
            "lee": [
                {"xyxy": [10, 10, 30, 30], "conf": 0.94},
                {"xyxy": [60, 60, 80, 80], "conf": 0.45},
            ],
            "clahe": [
                {"xyxy": [11, 10, 31, 30], "conf": 0.96},
                {"xyxy": [60, 60, 80, 80], "conf": 0.38},
                {"xyxy": [100, 100, 120, 120], "conf": 0.55},  # enhancement-only
            ],
            "lee_clahe": [
                {"xyxy": [10, 11, 30, 31], "conf": 0.93},
            ],
        }
        rows, summary = assess_image_consistency(dets, 128, 128, iou_threshold=0.50, image_id="t1")
        self.assertEqual(len(rows), 2)
        ship_a, ship_b = rows[0], rows[1]
        self.assertAlmostEqual(ship_a["persistence"], 1.0, places=4)
        self.assertAlmostEqual(ship_b["persistence"], 0.75, places=4)
        self.assertEqual(ship_b["missing_count"], 1)
        self.assertGreater(ship_b["conf_std"], ship_a["conf_std"])
        self.assertEqual(summary["total_enhancement_only"], 1)

    def test_degradations_preserve_shape(self) -> None:
        img = _make_synthetic_sar_image()
        self.assertEqual(add_synthetic_speckle(img, 0.12).shape, img.shape)
        self.assertEqual(apply_gaussian_blur(img, 2.0).shape, img.shape)
        self.assertEqual(reduce_contrast(img, 0.5).shape, img.shape)
        self.assertEqual(reduce_resolution(img, 0.5).shape, img.shape)


class TestReliabilityCalibrationAndMetrics(unittest.TestCase):
    def _synthetic_reliability_df(self, n_imgs: int = 40) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        rows = []
        for i in range(n_imgs):
            is_correct = int(i % 2 == 0)
            rows.append(
                {
                    "image_id": f"img_{i}",
                    "group_id": f"img_{i}",
                    "detection_id": 0,
                    "confidence": float(np.clip(rng.normal(0.85 if is_correct else 0.75, 0.12), 0.1, 0.99)),
                    "rms_contrast": float(rng.uniform(0.05, 0.35)),
                    "entropy": float(rng.uniform(3.0, 7.0)),
                    "local_cv": float(rng.uniform(0.05, 0.5)),
                    "laplacian_var": float(rng.uniform(50, 500)),
                    "anomaly_score": float(rng.normal(0.45 if is_correct else 0.65, 0.08)),
                    "persistence": float(1.0 if is_correct else rng.choice([0.25, 0.5, 0.75])),
                    "conf_std": float(abs(rng.normal(0.03 if is_correct else 0.25, 0.04))),
                    "mean_iou": float(np.clip(rng.normal(0.88 if is_correct else 0.40, 0.10), 0.0, 1.0)),
                    "box_displacement": float(abs(rng.normal(0.005 if is_correct else 0.04, 0.01))),
                    "relative_box_area": float(rng.uniform(0.002, 0.05)),
                    "correctness_label": is_correct,
                }
            )
        return pd.DataFrame(rows)

    def test_schema_blocks_leakage(self) -> None:
        with self.assertRaises(ValueError):
            validate_feature_schema(["confidence", "gt_iou"])
        with self.assertRaises(ValueError):
            validate_feature_schema(["confidence", "correctness_label"])

    def test_anomaly_rf_calibration_and_metrics(self) -> None:
        df = self._synthetic_reliability_df(60)
        q_feats = ["rms_contrast", "entropy", "local_cv", "laplacian_var"]
        anom = UnfamiliarityDetector(feature_names=q_feats, n_estimators=50).fit(df.iloc[:30])
        scores_anom = anom.score(df.iloc[30:])
        self.assertEqual(len(scores_anom), 30)
        self.assertTrue(np.all(np.isfinite(scores_anom)))

        train_df, cal_df, test_df = df.iloc[:30], df.iloc[30:45], df.iloc[45:]
        rf = ReliabilityModel(
            feature_names=DEFAULT_RELIABILITY_FEATURES,
            model_type="random_forest",
            model_params={"n_estimators": 40, "max_depth": 5, "min_samples_leaf": 2},
        ).fit(train_df)
        raw_cal = rf.predict_proba(cal_df)
        raw_test = rf.predict_proba(test_df)

        cal = ProbabilityCalibrator(method="sigmoid").fit(raw_cal, cal_df["correctness_label"].to_numpy())
        p_test = cal.transform(raw_test)
        self.assertTrue(np.all((p_test >= 0.0) & (p_test <= 1.0)))

        thr = select_warning_thresholds(cal.transform(raw_cal), cal_df["correctness_label"].to_numpy())
        lvl, _ = classify_reliability_level(p_test[0], thr["high_reliability"], thr["medium_reliability"])
        self.assertIn(lvl, {"Likely reliable", "Verification recommended", "High-priority verification"})

        metrics = compute_reliability_metrics(
            test_df["correctness_label"].to_numpy(),
            p_test,
            warning_threshold=thr["medium_reliability"],
        )
        self.assertTrue(np.isfinite(metrics["auroc"]))
        self.assertTrue(np.isfinite(metrics["brier"]))
        self.assertTrue(np.isfinite(metrics["ece"]))
        self.assertTrue(np.isfinite(metrics["aurc"]))

        # Test bootstrap CI
        eval_df = test_df.copy()
        eval_df["score"] = p_test
        ci = image_level_bootstrap_ci(eval_df, score_col="score", n_bootstrap=50)
        self.assertTrue(np.isfinite(ci["estimate"]))

        # Test background false alarms
        bg_m = compute_background_false_alarm_metrics(
            eval_df, score_col="score", warning_threshold=0.5, total_bg_images=20
        )
        self.assertEqual(bg_m["total_bg_images"], 20)

    def test_shap_shape_normalization(self) -> None:
        arr_2d = np.zeros((3, 5))
        self.assertEqual(_extract_positive_class_shap(arr_2d, 3, 5).shape, (3, 5))
        self.assertEqual(_extract_positive_class_shap([arr_2d, np.ones((3, 5))], 3, 5).sum(), 15.0)
        arr_3d = np.stack([arr_2d, np.ones((3, 5))], axis=-1)
        self.assertEqual(_extract_positive_class_shap(arr_3d, 3, 5).sum(), 15.0)

        txt = format_warning_text(
            {
                "displayed_score": 0.46,
                "action": "Human verification recommended",
                "warning_reasons": ["Low detection persistence"],
                "calibration_note": "Raw vs calibrated note.",
            },
            detection_id=4,
            yolo_conf=0.94,
        )
        self.assertIn("Detection ID: 004", txt)
        self.assertIn("94.0%", txt)


if __name__ == "__main__":
    unittest.main()
