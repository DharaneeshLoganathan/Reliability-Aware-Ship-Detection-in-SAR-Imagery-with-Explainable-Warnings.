
from pathlib import Path

import json
import re
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

FINAL = ROOT / "results" / "final_evaluation"

OUTPUT = ROOT / "results" / "journal_analysis"

OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)

N_BOOTSTRAP = 5000

SEED = 42


def group_name(filename, dataset):

    filename = str(filename).replace(
        "\\", "/"
    ).split("/")[-1]

    if dataset == "HRSID":

        match = re.match(
            r"(P\d+)_",
            filename
        )

        if match:

            return match.group(1)

    return filename


def divide(a, b):

    return a / b if b > 0 else np.nan


def calculate_group_metrics(totals):

    (

        n,

        correct,

        errors,

        ground_truth,

        yolo_brier,

        proposed_brier,

        yolo_error_warnings,

        proposed_error_warnings,

        yolo_correct_warnings,

        proposed_correct_warnings

    ) = totals

    yolo_warnings = (

        yolo_error_warnings

        + yolo_correct_warnings
    )

    proposed_warnings = (

        proposed_error_warnings

        + proposed_correct_warnings
    )

    return {

        "brier_score": (

            divide(yolo_brier, n),

            divide(proposed_brier, n)
        ),

        "error_recall": (

            divide(
                yolo_error_warnings,
                errors
            ),

            divide(
                proposed_error_warnings,
                errors
            )
        ),

        "false_warning_rate": (

            divide(
                yolo_correct_warnings,
                correct
            ),

            divide(
                proposed_correct_warnings,
                correct
            )
        ),

        "coverage": (

            divide(
                n - yolo_warnings,
                n
            ),

            divide(
                n - proposed_warnings,
                n
            )
        ),

        "accepted_precision": (

            divide(

                correct - yolo_correct_warnings,

                n - yolo_warnings
            ),

            divide(

                correct - proposed_correct_warnings,

                n - proposed_warnings
            )
        ),

        "accepted_ship_recall": (

            divide(

                correct - yolo_correct_warnings,

                ground_truth
            ),

            divide(

                correct - proposed_correct_warnings,

                ground_truth
            )
        )
    }


def prepare_groups(dataset):

    folder = FINAL / dataset

    detections = pd.read_csv(

        folder / "detection_predictions.csv"
    )

    images = pd.read_csv(

        folder / "image_summary.csv"
    )

    detections["group"] = detections[
        "image"
    ].map(

        lambda name: group_name(
            name,
            dataset
        )
    )

    images["group"] = images[
        "image"
    ].map(

        lambda name: group_name(
            name,
            dataset
        )
    )

    y = detections[
        "correct_detection"
    ].to_numpy()

    yolo_scores = detections[
        "calibrated_yolo_score"
    ].to_numpy()

    proposed_scores = detections[
        "proposed_rf_plus_anomaly_score"
    ].to_numpy()

    yolo_warning = detections[
        "calibrated_yolo_warning"
    ].to_numpy()

    proposed_warning = detections[
        "proposed_rf_plus_anomaly_warning"
    ].to_numpy()

    detections["n"] = 1

    detections["correct"] = y

    detections["errors"] = 1 - y

    detections["yolo_brier"] = (

        yolo_scores - y

    ) ** 2

    detections["proposed_brier"] = (

        proposed_scores - y

    ) ** 2

    detections["yolo_error_warnings"] = (

        yolo_warning * (1 - y)
    )

    detections["proposed_error_warnings"] = (

        proposed_warning * (1 - y)
    )

    detections["yolo_correct_warnings"] = (

        yolo_warning * y
    )

    detections["proposed_correct_warnings"] = (

        proposed_warning * y
    )

    columns = [

        "n",

        "correct",

        "errors",

        "yolo_brier",

        "proposed_brier",

        "yolo_error_warnings",

        "proposed_error_warnings",

        "yolo_correct_warnings",

        "proposed_correct_warnings"
    ]

    groups = detections.groupby(
        "group"
    )[columns].sum()

    gt_groups = images.groupby(
        "group"
    )["ground_truth"].sum()

    groups = groups.join(

        gt_groups,

        how="outer"
    ).fillna(0)

    ordered_columns = [

        "n",

        "correct",

        "errors",

        "ground_truth",

        "yolo_brier",

        "proposed_brier",

        "yolo_error_warnings",

        "proposed_error_warnings",

        "yolo_correct_warnings",

        "proposed_correct_warnings"
    ]

    return groups[
        ordered_columns
    ].to_numpy(dtype=float)


def paired_bootstrap(dataset):

    grouped = prepare_groups(
        dataset
    )

    n_groups = len(grouped)

    print(

        f"\n{dataset}: "

        f"{n_groups} resampling groups"
    )

    if n_groups < 2:

        raise RuntimeError(
            "Insufficient resampling groups"
        )

    original_metrics = (

        calculate_group_metrics(

            grouped.sum(axis=0)
        )
    )

    differences = {

        metric: []

        for metric in original_metrics
    }

    rng = np.random.default_rng(SEED)

    for _ in range(N_BOOTSTRAP):

        indices = rng.integers(

            0,

            n_groups,

            size=n_groups
        )

        totals = grouped[
            indices
        ].sum(axis=0)

        metrics = calculate_group_metrics(
            totals
        )

        for metric, (yolo, proposed) in metrics.items():

            difference = proposed - yolo

            if np.isfinite(difference):

                differences[metric].append(
                    difference
                )

    rows = []

    for metric, (yolo, proposed) in original_metrics.items():

        values = np.asarray(
            differences[metric]
        )

        if values.size == 0:

            continue

        lower, upper = np.percentile(

            values,

            [2.5, 97.5]
        )

        difference = proposed - yolo

        if lower > 0:

            interpretation = (
                "Interval entirely above zero"
            )

        elif upper < 0:

            interpretation = (
                "Interval entirely below zero"
            )

        else:

            interpretation = (
                "Interval includes zero"
            )

        row = {

            "dataset": dataset,

            "metric": metric,

            "calibrated_yolo": float(yolo),

            "proposed": float(proposed),

            "difference": float(difference),

            "ci_lower": float(lower),

            "ci_upper": float(upper),

            "resampling_groups": n_groups,

            "valid_bootstrap_samples": len(
                values
            ),

            "interpretation": interpretation
        }

        rows.append(row)

        print(

            json.dumps(

                row,

                indent=4
            )
        )

    return rows


def make_plot(dataframe, metric, filename):

    selected = dataframe[

        dataframe["metric"] == metric

    ].copy()

    x = np.arange(len(selected))

    differences = selected[
        "difference"
    ].to_numpy()

    lower = selected[
        "ci_lower"
    ].to_numpy()

    upper = selected[
        "ci_upper"
    ].to_numpy()

    fig, ax = plt.subplots(
        figsize=(7, 4)
    )

    ax.hlines(

        x,

        lower,

        upper,

        color="#315A91",

        linewidth=2
    )

    ax.scatter(

        differences,

        x,

        color="#A64842",

        s=55,

        zorder=3
    )

    ax.axvline(

        0,

        color="black",

        linestyle="--"
    )

    ax.set_yticks(x)

    ax.set_yticklabels(
        selected["dataset"]
    )

    ax.set_xlabel(
        "Proposed minus calibrated YOLO"
    )

    ax.set_title(

        metric.replace(
            "_", " "
        ).title()

        + " — 95% bootstrap intervals"
    )

    ax.grid(

        axis="x",

        alpha=0.2
    )

    fig.tight_layout()

    fig.savefig(

        OUTPUT / f"{filename}.png",

        dpi=300,

        bbox_inches="tight"
    )

    fig.savefig(

        OUTPUT / f"{filename}.pdf",

        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    rows = []

    for dataset in [
        "SSDD",
        "HRSID"
    ]:

        rows.extend(

            paired_bootstrap(
                dataset
            )
        )

    dataframe = pd.DataFrame(rows)

    dataframe.to_csv(

        OUTPUT / "table_statistical_analysis.csv",

        index=False
    )

    with open(

        OUTPUT / "statistical_report.json",

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(

            rows,

            f,

            indent=4
        )

    make_plot(

        dataframe,

        "brier_score",

        "fig08_brier_confidence_intervals"
    )

    make_plot(

        dataframe,

        "error_recall",

        "fig09_warning_confidence_intervals"
    )

    make_plot(

        dataframe,

        "coverage",

        "fig10_coverage_confidence_intervals"
    )

    print("\nSTATISTICAL ANALYSIS COMPLETED")

    print("Results saved at:", OUTPUT)


if __name__ == "__main__":

    main()
