"""Run Experiments 2, 3, 5, 6 (and optional synthetic degradation) on frozen held-out splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.calibration import ProbabilityCalibrator
from src.evaluation import (
    compute_background_false_alarm_metrics,
    compute_detection_counts_and_prf,
    compute_reliability_metrics,
    image_level_bootstrap_ci,
)
from src.preprocessing import load_gt_boxes_xyxy
from src.reliability import ReliabilityModel
from src.utils import ensure_dir, get_logger, load_config, load_json, resolve_path, save_json

logger = get_logger("run_experiments")


def _score_all_models(df: pd.DataFrame, models_dir: Path) -> Dict[str, np.ndarray]:
    scores: Dict[str, np.ndarray] = {
        "M1_raw_conf": df["confidence"].to_numpy(dtype=np.float64),
    }
    cal_m2 = models_dir / "calibrator_M2_conf.pkl"
    if cal_m2.exists():
        scores["M2_cal_conf"] = ProbabilityCalibrator.load(cal_m2).transform(scores["M1_raw_conf"])

    for name in ("M3_quality", "M4_quality_iforest", "M5_quality_consistency", "M6_full"):
        mpath = models_dir / f"reliability_{name}.pkl"
        cpath = models_dir / f"calibrator_{name}.pkl"
        if mpath.exists() and cpath.exists():
            raw = ReliabilityModel.load(mpath).predict_proba(df)
            scores[name] = ProbabilityCalibrator.load(cpath).transform(raw)

    lr_m = models_dir / "reliability_logreg.pkl"
    lr_c = models_dir / "calibrator_logreg.pkl"
    if lr_m.exists() and lr_c.exists():
        scores["LogReg_M6"] = ProbabilityCalibrator.load(lr_c).transform(
            ReliabilityModel.load(lr_m).predict_proba(df)
        )
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible evaluation experiments.")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tables_dir = resolve_path(cfg["paths"]["tables_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    metrics_dir = ensure_dir(resolve_path(cfg["paths"]["metrics_dir"]))
    pred_dir = resolve_path(cfg["paths"]["predictions_dir"])
    n_bins = int(cfg["reliability"]["calibration"]["n_bins"])

    thresholds = load_json(models_dir / "thresholds.json")
    med_thr = float(thresholds["medium_reliability"])

    # ------------------------------------------------------------------
    # Experiment 2: Image enhancement detection comparison on SSDD test
    # ------------------------------------------------------------------
    test_lbl_dir = resolve_path(cfg["paths"]["processed_dir"]) / "SSDD" / "test" / "labels"
    test_pred_dir = pred_dir / "test"
    if test_lbl_dir.exists() and test_pred_dir.exists():
        enh_rows = []
        for ver in cfg["enhancement"]["versions"]:
            pfile = test_pred_dir / f"preds_{ver}.json"
            if not pfile.exists():
                continue
            preds = load_json(pfile)
            gt_by_img = {
                iid: load_gt_boxes_xyxy(test_lbl_dir / f"{iid}.txt", d["width"], d["height"])
                for iid, d in preds.items()
                if (test_lbl_dir / f"{iid}.txt").exists()
            }
            m = compute_detection_counts_and_prf(preds, gt_by_img, iou_threshold=float(cfg["matching"]["ground_truth_iou_threshold"]))
            enh_rows.append({"version": ver, **m})
        if enh_rows:
            pd.DataFrame(enh_rows).to_csv(tables_dir / "exp2_enhancement_comparison.csv", index=False)
            logger.info("Saved Experiment 2 enhancement table.")

    # ------------------------------------------------------------------
    # Experiment 3: Reliability ablation comparison on SSDD test
    # ------------------------------------------------------------------
    test_csv = tables_dir / "reliability_test.csv"
    if test_csv.exists():
        test_df = pd.read_csv(test_csv)
        model_scores = _score_all_models(test_df, models_dir)
        y_true = test_df["correctness_label"].to_numpy(dtype=np.int32)

        ablation_rows = []
        score_dump = test_df[["image_id", "detection_id", "group_id", "correctness_label", "confidence"]].copy()
        for mname, sc in model_scores.items():
            score_dump[f"score_{mname}"] = sc
            metrics = compute_reliability_metrics(y_true, sc, n_bins=n_bins, warning_threshold=med_thr)
            ci = image_level_bootstrap_ci(
                score_dump,
                score_col=f"score_{mname}",
                n_bootstrap=int(cfg["evaluation"]["bootstrap_iterations"]),
                confidence_level=float(cfg["evaluation"]["confidence_level"]),
                seed=int(cfg["project"]["seed"]),
            )
            ablation_rows.append(
                {
                    "model": mname,
                    **metrics,
                    "auroc_ci_low": ci["ci_low"],
                    "auroc_ci_high": ci["ci_high"],
                }
            )
        ablation_df = pd.DataFrame(ablation_rows)
        ablation_df.to_csv(tables_dir / "exp3_reliability_ablation.csv", index=False)
        score_dump.to_csv(tables_dir / "exp3_test_scores.csv", index=False)
        logger.info("Saved Experiment 3 ablation results to %s", tables_dir / "exp3_reliability_ablation.csv")

    # ------------------------------------------------------------------
    # Experiment 5: External HRSID generalization
    # ------------------------------------------------------------------
    hrsid_csv = tables_dir / "reliability_hrsid.csv"
    if hrsid_csv.exists():
        hrsid_df = pd.read_csv(hrsid_csv)
        if not hrsid_df.empty and "correctness_label" in hrsid_df.columns:
            hrsid_scores = _score_all_models(hrsid_df, models_dir)
            y_h = hrsid_df["correctness_label"].to_numpy(dtype=np.int32)
            rows_h = [
                {"model": mname, **compute_reliability_metrics(y_h, sc, n_bins=n_bins, warning_threshold=med_thr)}
                for mname, sc in hrsid_scores.items()
            ]
            pd.DataFrame(rows_h).to_csv(tables_dir / "exp5_hrsid_external.csv", index=False)
            logger.info("Saved Experiment 5 HRSID external evaluation.")

    # ------------------------------------------------------------------
    # Experiment 6: 400 ship-free background false alarms
    # ------------------------------------------------------------------
    bg_csv = tables_dir / "reliability_background.csv"
    bg_q_csv = tables_dir / "quality_background.csv"
    if bg_csv.exists():
        bg_df = pd.read_csv(bg_csv)
        total_bg = len(pd.read_csv(bg_q_csv)) if bg_q_csv.exists() else None
        if not bg_df.empty:
            bg_scores = _score_all_models(bg_df, models_dir)
            for mname, sc in bg_scores.items():
                bg_df[f"score_{mname}"] = sc
            bg_rows = [
                {
                    "model": mname,
                    **compute_background_false_alarm_metrics(
                        bg_df, score_col=f"score_{mname}", warning_threshold=med_thr, total_bg_images=total_bg
                    ),
                }
                for mname in bg_scores
            ]
        else:
            bg_rows = [
                {
                    "model": "M6_full",
                    **compute_background_false_alarm_metrics(
                        bg_df, score_col="confidence", warning_threshold=med_thr, total_bg_images=total_bg
                    ),
                }
            ]
        pd.DataFrame(bg_rows).to_csv(tables_dir / "exp6_background_false_alarms.csv", index=False)
        save_json({"background_metrics": bg_rows}, metrics_dir / "exp6_background_summary.json")
        logger.info("Saved Experiment 6 background false alarm analysis.")


if __name__ == "__main__":
    main()
