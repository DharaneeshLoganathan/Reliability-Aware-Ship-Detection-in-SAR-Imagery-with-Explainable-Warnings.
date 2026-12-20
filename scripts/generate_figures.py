"""Generate all publication-quality figures (300 DPI PNG + vector PDF) from saved CSV results."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation import (
    plot_ablation_bar,
    plot_calibration_diagrams,
    plot_risk_coverage,
    plot_roc_pr_curves,
)
from src.utils import get_logger, load_config, resolve_path

logger = get_logger("generate_figures")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate journal figures from experiment CSVs.")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tables_dir = resolve_path(cfg["paths"]["tables_dir"])
    graphs_dir = resolve_path(cfg["paths"]["graphs_dir"])
    dpi = int(cfg["evaluation"]["figure_dpi"])
    n_bins = int(cfg["reliability"]["calibration"]["n_bins"])

    score_csv = tables_dir / "exp3_test_scores.csv"
    ablation_csv = tables_dir / "exp3_reliability_ablation.csv"

    if not score_csv.exists():
        logger.warning("Missing %s — run scripts/run_experiments.py first.", score_csv)
        return

    score_df = pd.read_csv(score_csv)
    y_true = score_df["correctness_label"].to_numpy()
    score_cols = [c for c in score_df.columns if c.startswith("score_")]
    model_scores = {c.replace("score_", ""): score_df[c].to_numpy() for c in score_cols}

    plot_roc_pr_curves(y_true, model_scores, graphs_dir, dpi=dpi)
    plot_calibration_diagrams(y_true, model_scores, graphs_dir, n_bins=n_bins, dpi=dpi)
    plot_risk_coverage(y_true, model_scores, graphs_dir, dpi=dpi)
    if ablation_csv.exists():
        plot_ablation_bar(pd.read_csv(ablation_csv), graphs_dir, dpi=dpi)

    logger.info("Generated publication figures in %s", graphs_dir)


if __name__ == "__main__":
    main()
