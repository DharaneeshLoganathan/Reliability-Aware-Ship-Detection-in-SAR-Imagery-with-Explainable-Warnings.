
from pathlib import Path
import sys
import json

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import joblib
import torch

from ultralytics import YOLO


# =====================================================
# PROJECT CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from image_enhancement import (
    generate_variants,
    calculate_quality
)

from unfamiliar_detection import check_unfamiliar

from train_reliability import (
    extract_detection_features,
    logit
)


st.set_page_config(
    page_title="Reliability-Aware SAR Detection",
    page_icon="📡",
    layout="wide"
)


# =====================================================
# LOAD TRAINED MODELS
# =====================================================

@st.cache_resource
def load_models():

    detector = YOLO(
        str(
            ROOT / "models"
            / "baseline_yolov8n.pt"
        )
    )

    isolation = joblib.load(
        ROOT / "models"
        / "isolation_forest.pkl"
    )

    reliability = joblib.load(
        ROOT / "models"
        / "reliability_model.pkl"
    )

    confidence_calibrator = joblib.load(
        ROOT / "models"
        / "confidence_calibrator.pkl"
    )

    explainer = shap.TreeExplainer(
        reliability["model"]
    )

    return (
        detector,
        isolation,
        reliability,
        confidence_calibrator,
        explainer
    )


# =====================================================
# LOAD FIXED REVIEW POLICY
# =====================================================

def load_review_policy():

    policy_path = (
        ROOT / "results"
        / "review_policy"
        / "review_policy.json"
    )

    with open(
        policy_path,
        encoding="utf-8"
    ) as f:

        policy = json.load(f)

    threshold = float(

        policy["policies"][
            "proposed_rf_plus_anomaly"
        ]["threshold"]
    )

    if not 0 <= threshold <= 1:

        raise ValueError(
            "Invalid reliability threshold"
        )

    return threshold, policy


# =====================================================
# CALCULATE RELIABILITY
# =====================================================

def calculate_reliability(artifact, x):

    model = artifact["model"]

    positive_index = list(
        model.classes_
    ).index(1)

    scores = model.predict_proba(
        x
    )[:, positive_index]

    calibrator = artifact["calibrator"]

    if calibrator is not None:

        calibrated = calibrator.predict_proba(
            logit(scores)
        )[:, 1]

    else:

        calibrated = scores

    return scores, calibrated


# =====================================================
# SHAP EXPLANATION
# =====================================================

def calculate_shap(explainer, model, x):

    values = explainer.shap_values(x)

    positive_index = list(
        model.classes_
    ).index(1)

    if isinstance(values, list):

        values = values[positive_index]

    elif np.asarray(values).ndim == 3:

        values = values[:, :, positive_index]

    else:

        raise ValueError(
            "Unexpected SHAP output format"
        )

    base_value = float(

        np.asarray(
            explainer.expected_value
        ).reshape(-1)[positive_index]
    )

    predicted = model.predict_proba(
        x
    )[:, positive_index]

    reconstructed = (
        base_value + values.sum(axis=1)
    )

    if not np.allclose(
        predicted,
        reconstructed,
        atol=1e-5
    ):

        raise ValueError(
            "SHAP additivity check failed"
        )

    return values, base_value


# =====================================================
# MAIN DASHBOARD
# =====================================================

def main():

    st.title(
        "Reliability-Aware Ship Detection "
        "in SAR Imagery"
    )

    st.caption(
        "YOLOv8 | Adaptive Image Enhancement | "
        "Isolation Forest | Random Forest | SHAP"
    )

    # -------------------------------------------------
    # SIDEBAR
    # -------------------------------------------------

    st.sidebar.header("System information")

    try:

        threshold, policy = load_review_policy()

    except Exception as error:

        st.error(
            f"Unable to load review policy: {error}"
        )

        st.stop()

    st.sidebar.metric(
        "Fixed review threshold",
        f"{threshold * 100:.2f}%"
    )

    st.sidebar.write(
        "YOLO confidence threshold: 0.25"
    )

    st.sidebar.write(
        "Detection matching IoU: 0.50"
    )

    st.sidebar.write(
        "GPU available:",
        "Yes" if torch.cuda.is_available() else "No"
    )

    if torch.cuda.is_available():

        st.sidebar.write(
            torch.cuda.get_device_name(0)
        )

    else:

        st.error(
            "CUDA GPU is required by the "
            "current detection pipeline."
        )

        st.stop()

    st.sidebar.caption(
        "Review threshold selected from the "
        "calibration dataset."
    )

    # -------------------------------------------------
    # IMAGE UPLOAD
    # -------------------------------------------------

    uploaded_file = st.file_uploader(

        "Upload SAR image",

        type=["jpg", "jpeg", "png"]
    )

    st.info(
        "Research prototype: reliability estimates "
        "are not guarantees of correct detections. "
        "Missed ships may still be present."
    )

    if uploaded_file is None:

        st.stop()

    image_bytes = np.frombuffer(
        uploaded_file.getvalue(),
        dtype=np.uint8
    )

    original = cv2.imdecode(
        image_bytes,
        cv2.IMREAD_UNCHANGED
    )

    if original is None:

        st.error("Unable to read the image.")

        st.stop()

    if original.dtype != np.uint8:

        st.error(
            "Please upload an 8-bit rendered SAR image."
        )

        st.stop()

    if original.ndim == 2:

        original = cv2.cvtColor(
            original,
            cv2.COLOR_GRAY2BGR
        )

    elif original.ndim == 3:

        if original.shape[2] == 4:

            original = cv2.cvtColor(
                original,
                cv2.COLOR_BGRA2BGR
            )

        elif original.shape[2] != 3:

            st.error("Unsupported image format.")

            st.stop()

    else:

        st.error("Unsupported image dimensions.")

        st.stop()

    gray = cv2.cvtColor(
        original,
        cv2.COLOR_BGR2GRAY
    )

    # -------------------------------------------------
    # LOAD ALL MODELS
    # -------------------------------------------------

    try:

        with st.spinner(
            "Loading trained AI models..."
        ):

            (
                detector,
                isolation,
                reliability,
                confidence_calibrator,
                explainer

            ) = load_models()

    except Exception as error:

        st.error(
            f"Model loading failed: {error}"
        )

        st.stop()

    # -------------------------------------------------
    # IMAGE QUALITY AND UNFAMILIARITY
    # -------------------------------------------------

    quality = calculate_quality(gray)

    unfamiliar = check_unfamiliar(
        gray,
        isolation
    )

    # -------------------------------------------------
    # ADAPTIVE ENHANCEMENT RULE
    # -------------------------------------------------

    rule_path = (
        ROOT / "results"
        / "adaptive_enhancement"
        / "enhancement_rule.json"
    )

    with open(
        rule_path,
        encoding="utf-8"
    ) as f:

        rule = json.load(f)

    if rule["method"] != "Original":

        st.error(
            "The trained reliability pipeline "
            "expects original-image detections."
        )

        st.stop()

    # -------------------------------------------------
    # SHIP DETECTION AND CONSISTENCY
    # -------------------------------------------------

    with st.spinner(
        "Analyzing SAR image and detection consistency..."
    ):

        raw, rows = extract_detection_features(

            detector,

            original,

            isolation
        )

    annotated = original.copy()

    table = []

    shap_values = None

    # -------------------------------------------------
    # RELIABILITY PREDICTION
    # -------------------------------------------------

    if rows:

        features = reliability["features"]

        x = np.asarray([

            [row[feature] for feature in features]

            for row in rows

        ], dtype=np.float64)

        rf_scores, reliability_scores = (
            calculate_reliability(
                reliability,
                x
            )
        )

        calibrated_yolo_scores = (

            confidence_calibrator.predict_proba(
                logit(x[:, 0])
            )[:, 1]
        )

        shap_values, base_value = calculate_shap(

            explainer,

            reliability["model"],

            x
        )

        # ---------------------------------------------
        # DRAW BOUNDING BOXES
        # ---------------------------------------------

        for index, box in enumerate(raw):

            x1, y1, x2, y2 = map(
                int, box[:4]
            )

            score = float(
                reliability_scores[index]
            )

            # Fixed data-driven review policy

            low_reliability = (
                score <= threshold
            )

            unusual_image = (
                unfamiliar["unfamiliar"]
            )

            needs_review = (
                low_reliability
                or unusual_image
            )

            reasons = []

            if low_reliability:

                reasons.append(
                    "Low reliability estimate"
                )

            if unusual_image:

                reasons.append(
                    "Unfamiliar image characteristics"
                )

            color = (

                (0, 165, 255)

                if needs_review

                else (0, 200, 0)
            )

            cv2.rectangle(

                annotated,

                (x1, y1),

                (x2, y2),

                color,

                2
            )

            label = (
                f"#{index + 1} "
                f"R:{score * 100:.1f}%"
            )

            cv2.putText(

                annotated,

                label,

                (x1, max(15, y1 - 5)),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.45,

                color,

                1,

                cv2.LINE_AA
            )

            table.append({

                "Detection": index + 1,

                "YOLO confidence (%)": round(
                    float(box[4]) * 100,
                    2
                ),

                "Calibrated YOLO (%)": round(

                    float(
                        calibrated_yolo_scores[index]
                    ) * 100,

                    2
                ),

                "RF reliability (%)": round(
                    score * 100,
                    2
                ),

                "Persistence": (

                    f"{round(rows[index]['persistence'] * 4)}/4"
                ),

                "Mean matching IoU": round(

                    rows[index]["mean_matching_iou"],

                    3
                ),

                "Anomaly score": round(

                    unfamiliar["anomaly_score"],

                    4
                ),

                "Status": (

                    "Review required"

                    if needs_review

                    else "No warning at threshold"
                ),

                "Warning reason": (

                    "; ".join(reasons)

                    if reasons

                    else "None"
                )
            })

    # -------------------------------------------------
    # DASHBOARD SUMMARY
    # -------------------------------------------------

    warning_count = sum(

        row["Status"] == "Review required"

        for row in table
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Detected objects",
        len(raw)
    )

    col2.metric(
        "Review warnings",
        warning_count
    )

    col3.metric(

        "No-warning detections",

        len(raw) - warning_count
    )

    col4.metric(

        "Image condition",

        "Unfamiliar"

        if unfamiliar["unfamiliar"]

        else "Familiar"
    )

    if unfamiliar["unfamiliar"]:

        st.warning(
            "Unfamiliar image characteristics detected. "
            "Review all predictions."
        )

    st.caption(

        f"Anomaly score: "
        f"{unfamiliar['anomaly_score']:.4f}"

        f" | Anomaly threshold: "
        f"{isolation['threshold']:.4f}"

        f" | Reliability threshold: "
        f"{threshold * 100:.2f}%"
    )

    # -------------------------------------------------
    # DISPLAY INPUT AND OUTPUT IMAGES
    # -------------------------------------------------

    left, right = st.columns(2)

    with left:

        st.subheader("Original SAR image")

        st.image(

            cv2.cvtColor(

                original,

                cv2.COLOR_BGR2RGB
            )
        )

    with right:

        st.subheader("Ship detection results")

        st.image(

            cv2.cvtColor(

                annotated,

                cv2.COLOR_BGR2RGB
            )
        )

        st.caption(
            "Green: No warning at threshold. "
            "Orange: Review required."
        )

    # -------------------------------------------------
    # IMAGE ENHANCEMENT COMPARISON
    # -------------------------------------------------

    st.divider()

    st.subheader("Adaptive image enhancement")

    st.write(
        "Selected detection method:",
        rule["method"]
    )

    variants = generate_variants(gray)

    columns = st.columns(4)

    for col, (name, image) in zip(

        columns,

        variants.items()
    ):

        col.image(
            image,
            caption=name
        )

    # -------------------------------------------------
    # IMAGE QUALITY REPORT
    # -------------------------------------------------

    with st.expander("Image quality indicators"):

        quality_table = pd.DataFrame({

            "Feature": list(
                quality.keys()
            ),

            "Value": list(
                quality.values()
            )
        })

        st.dataframe(

            quality_table,

            hide_index=True
        )

    # -------------------------------------------------
    # HANDLE NO DETECTIONS
    # -------------------------------------------------

    if not table:

        st.warning(
            "No objects were detected at the "
            "current confidence threshold. "
            "This does not establish that no "
            "ships are present."
        )

        st.stop()

    # -------------------------------------------------
    # DETECTION RELIABILITY TABLE
    # -------------------------------------------------

    st.divider()

    st.subheader("Detection reliability report")

    dataframe = pd.DataFrame(table)

    st.dataframe(

        dataframe,

        hide_index=True
    )

    st.download_button(

        label="Download detection report",

        data=dataframe.to_csv(
            index=False
        ).encode("utf-8"),

        file_name="sar_detection_report.csv",

        mime="text/csv"
    )

    # -------------------------------------------------
    # SHAP EXPLAINABLE WARNINGS
    # -------------------------------------------------

    st.divider()

    st.subheader("Explainable detection assessment")

    selected = st.selectbox(

        "Select a detection to explain",

        list(

            range(
                1,
                len(raw) + 1
            )
        )
    )

    index = selected - 1

    selected_row = table[index]

    a, b, c = st.columns(3)

    a.metric(

        "YOLO confidence",

        f"{selected_row['YOLO confidence (%)']:.2f}%"
    )

    b.metric(

        "RF reliability estimate",

        f"{selected_row['RF reliability (%)']:.2f}%"
    )

    c.metric(

        "Detection persistence",

        selected_row["Persistence"]
    )

    if selected_row["Status"] == "Review required":

        st.warning(
            selected_row["Warning reason"]
        )

    else:

        st.info(
            "No warning generated under "
            "the current review policy."
        )

    explanation = shap.Explanation(

        values=shap_values[index],

        base_values=base_value,

        data=x[index],

        feature_names=reliability["features"]
    )

    shap.plots.waterfall(

        explanation,

        max_display=10,

        show=False
    )

    figure = plt.gcf()

    st.pyplot(figure)

    plt.close(figure)

    # -------------------------------------------------
    # NEGATIVE FEATURE CONTRIBUTIONS
    # -------------------------------------------------

    negative_indices = [

        i for i in np.argsort(
            shap_values[index]
        )

        if shap_values[index][i] < 0

    ][:3]

    st.write(
        "Major factors reducing the RF estimate:"
    )

    if negative_indices:

        for i in negative_indices:

            st.write(

                f"- {reliability['features'][i]}: "

                f"{shap_values[index][i]:.4f}"
            )

    else:

        st.write(
            "No negative feature contributions "
            "in this explanation."
        )

    st.caption(
        "SHAP explains the Random Forest probability "
        "before calibration. "
        "Feature contributions describe model behavior, "
        "not proven physical causes."
    )


if __name__ == "__main__":

    main()
