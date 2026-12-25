
from pathlib import Path

import json
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"

FINAL = RESULTS / "final_evaluation"

OUTPUT = RESULTS / "journal_analysis"

OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)


plt.rcParams.update({

    "font.family": "DejaVu Sans",

    "font.size": 11,

    "axes.titlesize": 13,

    "axes.labelsize": 11,

    "figure.dpi": 150,

    "savefig.dpi": 300
})


COLORS = [

    "#315A91",

    "#A64842",

    "#51918A",

    "#D49642"
]


def load_json(path):

    with open(

        path,

        encoding="utf-8"

    ) as f:

        return json.load(f)


def save_figure(fig, name):

    fig.tight_layout()

    fig.savefig(

        OUTPUT / f"{name}.png",

        dpi=300,

        bbox_inches="tight"
    )

    fig.savefig(

        OUTPUT / f"{name}.pdf",

        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", name)


def grouped_bars(
    labels,
    first,
    second,
    names,
    ylabel,
    title,
    filename,
    ylim=None
):

    x = np.arange(len(labels))

    width = 0.36

    fig, ax = plt.subplots(

        figsize=(9, 5)
    )

    bars1 = ax.bar(

        x - width / 2,

        first,

        width,

        label=names[0],

        color=COLORS[0]
    )

    bars2 = ax.bar(

        x + width / 2,

        second,

        width,

        label=names[1],

        color=COLORS[1]
    )

    ax.set_xticks(x)

    ax.set_xticklabels(labels)

    ax.set_ylabel(ylabel)

    ax.set_title(title)

    ax.legend()

    ax.grid(

        axis="y",

        alpha=0.2
    )

    if ylim is not None:

        ax.set_ylim(ylim)

    ax.bar_label(

        bars1,

        fmt="%.3f",

        padding=3,

        fontsize=9
    )

    ax.bar_label(

        bars2,

        fmt="%.3f",

        padding=3,

        fontsize=9
    )

    save_figure(
        fig,
        filename
    )


def main():

    ssdd = load_json(

        FINAL / "SSDD"

        / "final_ssdd_report.json"
    )

    hrsid = load_json(

        FINAL / "HRSID"

        / "final_hrsid_report.json"
    )

    background = load_json(

        FINAL / "BACKGROUND"

        / "background_report.json"
    )

    degradation = pd.read_csv(

        FINAL / "DEGRADATION"

        / "degradation_comparison.csv"
    )

    enhancement = pd.read_csv(

        RESULTS / "detection_consistency"

        / "method_comparison.csv"
    )

    datasets = {

        "SSDD": ssdd,

        "HRSID": hrsid
    }

    # =============================================
    # TABLE 1: DETECTION PERFORMANCE
    # =============================================

    detection_rows = []

    for name, report in datasets.items():

        detection_rows.append({

            "dataset": name,

            **report["yolo_detection_metrics"]
        })

    detection_table = pd.DataFrame(
        detection_rows
    )

    detection_table.to_csv(

        OUTPUT / "table_detection_performance.csv",

        index=False
    )

    keys = [

        "precision",

        "recall",

        "mAP50",

        "mAP50_95"
    ]

    grouped_bars(

        ["Precision", "Recall", "mAP50", "mAP50–95"],

        [

            ssdd["yolo_detection_metrics"][k]

            for k in keys
        ],

        [

            hrsid["yolo_detection_metrics"][k]

            for k in keys
        ],

        ["SSDD", "HRSID"],

        "Score",

        "Detection performance across datasets",

        "fig01_detection_performance",

        (0, 1.12)
    )

    # =============================================
    # TABLE 2: RELIABILITY RESULTS
    # =============================================

    methods = [

        "raw_yolo",

        "calibrated_yolo",

        "random_forest",

        "calibrated_rf"
    ]

    reliability_rows = []

    for dataset_name, report in datasets.items():

        for method in methods:

            reliability_rows.append({

                "dataset": dataset_name,

                "method": method,

                **report[
                    "reliability_metrics"
                ][method]
            })

    pd.DataFrame(
        reliability_rows
    ).to_csv(

        OUTPUT / "table_reliability_metrics.csv",

        index=False
    )

    grouped_bars(

        [

            "YOLO",

            "Calibrated YOLO",

            "RF",

            "Calibrated RF"
        ],

        [

            ssdd["reliability_metrics"][m][
                "brier_score"
            ]

            for m in methods
        ],

        [

            hrsid["reliability_metrics"][m][
                "brier_score"
            ]

            for m in methods
        ],

        ["SSDD", "HRSID"],

        "Brier score (lower is better)",

        "Reliability probability estimation",

        "fig02_brier_comparison"
    )

    # =============================================
    # TABLE 3: REVIEW POLICY RESULTS
    # =============================================

    review_rows = []

    for dataset_name, report in datasets.items():

        for method, metrics in report[
            "review_policy_metrics"
        ].items():

            review_rows.append({

                "dataset": dataset_name,

                "method": method,

                **metrics
            })

    pd.DataFrame(
        review_rows
    ).to_csv(

        OUTPUT / "table_review_policy_metrics.csv",

        index=False
    )

    review_keys = [

        "error_recall",

        "false_warning_rate",

        "coverage",

        "accepted_precision"
    ]

    for name, report in datasets.items():

        conventional = report[
            "review_policy_metrics"
        ]["calibrated_yolo"]

        proposed = report[
            "review_policy_metrics"
        ]["proposed_rf_plus_anomaly"]

        grouped_bars(

            [

                "Error recall",

                "False warning rate",

                "Coverage",

                "Accepted precision"
            ],

            [

                conventional[k]

                for k in review_keys
            ],

            [

                proposed[k]

                for k in review_keys
            ],

            [

                "Calibrated YOLO",

                "Proposed policy"
            ],

            "Score",

            f"Review policy comparison: {name}",

            f"fig03_review_policy_{name}",

            (0, 1.12)
        )

    # =============================================
    # TABLE 4: ABLATION STUDY
    # =============================================

    ablation_rows = []

    for dataset_name, report in datasets.items():

        for name, metrics in report[
            "ablation_results"
        ].items():

            ablation_rows.append({

                "dataset": dataset_name,

                "model": name,

                "feature_count":
                    metrics["feature_count"],

                **metrics[
                    "calibrated_metrics"
                ]
            })

    pd.DataFrame(
        ablation_rows
    ).to_csv(

        OUTPUT / "table_ablation_results.csv",

        index=False
    )

    grouped_bars(

        ["A", "B", "C", "D"],

        [

            row["calibrated_metrics"][
                "brier_score"
            ]

            for row in ssdd[
                "ablation_results"
            ].values()
        ],

        [

            row["calibrated_metrics"][
                "brier_score"
            ]

            for row in hrsid[
                "ablation_results"
            ].values()
        ],

        ["SSDD", "HRSID"],

        "Brier score",

        "Feature-group ablation study",

        "fig04_ablation_brier"
    )

    # =============================================
    # TABLE 5: BACKGROUND ANALYSIS
    # =============================================

    bg_rows = []

    for method, metrics in background[
        "review_policy_results"
    ].items():

        bg_rows.append({

            "method": method,

            **metrics
        })

    pd.DataFrame(bg_rows).to_csv(

        OUTPUT / "table_background_results.csv",

        index=False
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    policy_data = background[
        "review_policy_results"
    ]

    values = [

        background[
            "image_false_alarm_rate"
        ] * 100,

        policy_data["calibrated_yolo"][

            "unflagged_image_false_alarm_rate"

        ] * 100,

        policy_data["proposed_rf_plus_anomaly"][

            "unflagged_image_false_alarm_rate"

        ] * 100
    ]

    bars = ax.bar(

        [

            "Before review",

            "YOLO review",

            "Proposed review"
        ],

        values,

        color=COLORS[:3]
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3
    )

    ax.set_ylabel(
        "Images with unflagged false detections (%)"
    )

    ax.set_title(
        "Pure background false alarm analysis"
    )

    ax.set_ylim(
        0, max(values) * 1.2
    )

    save_figure(
        fig,
        "fig05_background_false_alarms"
    )

    # =============================================
    # TABLE 6: DEGRADATION EXPERIMENT
    # =============================================

    degradation.to_csv(

        OUTPUT / "table_degradation_results.csv",

        index=False
    )

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    x = np.arange(
        len(degradation)
    )

    ax.plot(

        x,

        degradation["recall"] * 100,

        marker="o",

        linewidth=2,

        label="Detection recall",

        color=COLORS[0]
    )

    ax.plot(

        x,

        degradation["image_warning_rate"] * 100,

        marker="s",

        linewidth=2,

        label="Image anomaly warning rate",

        color=COLORS[1]
    )

    ax.set_xticks(x)

    ax.set_xticklabels(

        degradation["condition"].str.replace(
            "_", " "
        ),

        rotation=25,

        ha="right"
    )

    ax.set_ylabel("Percentage (%)")

    ax.set_ylim(0, 105)

    ax.set_title(
        "Detection and unfamiliarity under image degradation"
    )

    ax.grid(
        alpha=0.2
    )

    ax.legend()

    save_figure(
        fig,
        "fig06_degradation_analysis"
    )

    # =============================================
    # TABLE 7: IMAGE ENHANCEMENT COMPARISON
    # =============================================

    enhancement.to_csv(

        OUTPUT / "table_enhancement_results.csv",

        index=False
    )

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    enhancement.set_index(
        "method"
    )[

        [
            "precision",
            "recall",
            "f1_score"
        ]

    ].plot(

        kind="bar",

        ax=ax,

        color=COLORS[:3]
    )

    ax.set_xticklabels(

        enhancement["method"],

        rotation=15,

        ha="right"
    )

    ax.set_ylabel("Score")

    ax.set_xlabel("")

    ax.set_ylim(0, 1.1)

    ax.set_title(
        "Image enhancement validation comparison"
    )

    ax.legend(

        [
            "Precision",
            "Recall",
            "F1-score"
        ]
    )

    save_figure(

        fig,

        "fig07_enhancement_comparison"
    )

    print("\nJOURNAL RESULTS GENERATED")

    print("Output:", OUTPUT)


if __name__ == "__main__":

    main()
