"""Train M1–M6 reliability models, calibrate probabilities, and select warning thresholds.

Uses ONLY:
- ``reliability_train`` CSV for model training
- ``reliability_cal``   CSV for probability calibration and threshold selection
Final test data is NEVER touched here.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.calibration import (
    ProbabilityCalibrator,
    compare_calibration_methods,
    select_warning_thresholds,
)
from src.explainability import ReliabilityExplainer
from src.reliability import ReliabilityModel, train_ablation_models
from src.utils import ensure_dir, get_logger, load_config, resolve_path, save_json, set_seed

logger = get_logger("train_reliability")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and calibrate reliability models.")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["project"]["seed"]))

    tables_dir = resolve_path(cfg["paths"]["tables_dir"])
    models_dir = ensure_dir(resolve_path(cfg["paths"]["models_dir"]))
    metrics_dir = ensure_dir(resolve_path(cfg["paths"]["metrics_dir"]))

    train_csv = tables_dir / "reliability_reliability_train.csv"
    cal_csv = tables_dir / "reliability_reliability_cal.csv"
    if not train_csv.exists() or not cal_csv.exists():
        raise FileNotFoundError(
            "Reliability train/cal CSVs not found. Run scripts/extract_features_and_consistency.py first."
        )

    train_df = pd.read_csv(train_csv)
    cal_df = pd.read_csv(cal_csv)
    logger.info(
        "Loaded reliability_train=%d rows (errors=%d) | reliability_cal=%d rows (errors=%d)",
        len(train_df),
        int((train_df["correctness_label"] == 0).sum()),
        len(cal_df),
        int((cal_df["correctness_label"] == 0).sum()),
    )

    # 1. Train ablation Random Forest models (M3, M4, M5, M6)
    ablation_sets = cfg["reliability"]["ablation_sets"]
    rf_params = cfg["reliability"]["random_forest"]
    rf_models = train_ablation_models(train_df, ablation_sets, rf_params=rf_params)

    for name, mdl in rf_models.items():
        mdl.save(models_dir / f"reliability_{name}.pkl")

    # Save primary M6 model as models/reliability.pkl for dashboard
    full_model = rf_models["M6_full"]
    full_model.save(models_dir / "reliability.pkl")

    # Also train Logistic Regression baseline on M6 features
    logreg_model = ReliabilityModel(
        feature_names=cfg["reliability"]["features_m6"],
        model_type="logistic_regression",
        model_params=cfg["reliability"]["logistic_regression"],
    ).fit(train_df)
    logreg_model.save(models_dir / "reliability_logreg.pkl")

    # 2. Calibrate primary M6 model and baseline YOLO confidence (M2) strictly on calibration split
    cal_y = cal_df["correctness_label"].to_numpy()
    cal_raw_m6 = full_model.predict_proba(cal_df)
    cal_method = cfg["reliability"]["calibration"]["method"]
    n_bins = int(cfg["reliability"]["calibration"]["n_bins"])

    cal_comparison = compare_calibration_methods(cal_raw_m6, cal_y, n_bins=n_bins)
    cal_m6 = ProbabilityCalibrator(method=cal_method).fit(cal_raw_m6, cal_y)
    cal_m6.save(models_dir / "calibrator.pkl")

    # Save per-model calibrators for fair ablation comparison
    for name, mdl in rf_models.items():
        cal_raw = mdl.predict_proba(cal_df)
        cal_obj = ProbabilityCalibrator(method=cal_method).fit(cal_raw, cal_y)
        cal_obj.save(models_dir / f"calibrator_{name}.pkl")

    cal_conf = ProbabilityCalibrator(method=cal_method).fit(cal_df["confidence"].to_numpy(), cal_y)
    cal_conf.save(models_dir / "calibrator_M2_conf.pkl")

    cal_lr = ProbabilityCalibrator(method=cal_method).fit(logreg_model.predict_proba(cal_df), cal_y)
    cal_lr.save(models_dir / "calibrator_logreg.pkl")

    # 3. Select warning thresholds strictly on calibration split
    cal_probs_m6 = cal_m6.transform(cal_raw_m6)
    thresholds = select_warning_thresholds(
        cal_probs_m6,
        cal_y,
        target_error_recall=float(cfg["evaluation"]["target_warning_recall"]),
    )
    save_json(thresholds, models_dir / "thresholds.json")
    save_json({"calibration_comparison_on_cal_split": cal_comparison, "thresholds": thresholds}, metrics_dir / "calibration_summary.json")

    # 4. Generate global SHAP plots on calibration split (optional if shap installed)
    try:
        explainer = ReliabilityExplainer(full_model)
        shap_paths = explainer.save_global_plots(
            cal_df,
            output_dir=resolve_path(cfg["paths"]["graphs_dir"]),
            prefix="shap_m6_cal",
            dpi=int(cfg["evaluation"]["figure_dpi"]),
        )
        logger.info("Saved global SHAP plots: %s", {k: str(v) for k, v in shap_paths.items()})
    except Exception as exc:
        logger.warning("Skipping SHAP plots (%s).", exc)

    logger.info("Reliability training complete. Thresholds saved: %s", thresholds)


if __name__ == "__main__":
    main()
