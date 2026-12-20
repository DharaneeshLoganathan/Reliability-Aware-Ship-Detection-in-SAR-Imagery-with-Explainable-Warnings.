"""Streamlit demonstration dashboard for Reliability-Aware Ship Detection in SAR Imagery.

Run with:
    streamlit run app.py

Integrity safeguards:
- Checks for actual trained artifacts under ``models/`` and NEVER fabricates
  reliability predictions or detections when models are missing.
- Explicitly notes that zero detections do NOT prove no ships are present.
- Clearly documents the difference between raw Random Forest output explained
  by SHAP and post-hoc calibrated reliability probabilities.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.anomaly import UnfamiliarityDetector
from src.calibration import ProbabilityCalibrator, classify_reliability_level
from src.consistency import assess_image_consistency
from src.detector import load_yolo_model, predict_single_image
from src.explainability import ReliabilityExplainer, format_warning_text
from src.lee_filter import generate_enhanced_versions
from src.quality import extract_quality_features
from src.reliability import ReliabilityModel
from src.utils import load_config, load_json, resolve_path

st.set_page_config(
    page_title="Reliability-Aware SAR Ship Detection",
    page_icon="🛰️",
    layout="wide",
)


def _draw_boxes(image_bgr: np.ndarray, detections: List[Dict[str, Any]], scores: List[float] | None = None) -> np.ndarray:
    canvas = image_bgr.copy()
    for i, det in enumerate(detections):
        x1, y1, x2, y2 = [int(round(v)) for v in det["xyxy"]]
        if scores is not None and i < len(scores):
            s = scores[i]
            color = (0, 200, 100) if s >= 0.80 else ((0, 180, 255) if s >= 0.50 else (0, 60, 255))
            label = f"#{i:02d} c={det['conf']:.2f} r={s:.2f}"
        else:
            color = (0, 255, 140)
            label = f"#{i:02d} {det['conf']:.2f}"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas,
            label,
            (x1, max(16, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


@st.cache_resource
def load_artifacts(models_dir_str: str) -> Dict[str, Any]:
    models_dir = Path(models_dir_str)
    status: Dict[str, Any] = {
        "yolo": None,
        "anomaly": None,
        "reliability": None,
        "calibrator": None,
        "thresholds": {"high_reliability": 0.80, "medium_reliability": 0.50, "source": "default_illustrative"},
        "missing": [],
    }
    yolo_path = models_dir / "best.pt"
    if yolo_path.exists():
        status["yolo"] = load_yolo_model(yolo_path)
    else:
        status["missing"].append(str(yolo_path))

    anom_path = models_dir / "isolation_forest.pkl"
    if anom_path.exists():
        status["anomaly"] = UnfamiliarityDetector.load(anom_path)
    else:
        status["missing"].append(str(anom_path))

    rel_path = models_dir / "reliability.pkl"
    if rel_path.exists():
        status["reliability"] = ReliabilityModel.load(rel_path)
    else:
        status["missing"].append(str(rel_path))

    cal_path = models_dir / "calibrator.pkl"
    if cal_path.exists():
        status["calibrator"] = ProbabilityCalibrator.load(cal_path)
    else:
        status["missing"].append(str(cal_path))

    thr_path = models_dir / "thresholds.json"
    if thr_path.exists():
        data = load_json(thr_path)
        data["source"] = "calibration_split"
        status["thresholds"] = data

    return status


def main() -> None:
    st.title("🛰️ Reliability-Aware Ship Detection in SAR Imagery")
    st.caption(
        "Enhancement-aware detection consistency assessment with Isolation Forest unfamiliarity scoring, "
        "calibrated Random Forest reliability, and SHAP explainable warnings."
    )

    cfg = load_config("config.yaml")
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    artifacts = load_artifacts(str(models_dir))

    with st.sidebar:
        st.header("System Status")
        if artifacts["missing"]:
            st.warning("Some trained model artifacts are not yet present:")
            for mp in artifacts["missing"]:
                st.code(mp, language=None)
            st.info(
                "Train the models using the pipeline scripts in `scripts/` (no fabricated predictions "
                "are shown while artifacts are missing). Image enhancement and quality indicators still work."
            )
        else:
            st.success("All trained models loaded.")

        conf_thr = st.slider("YOLOv8 confidence threshold", 0.05, 0.90, float(cfg["yolo"]["conf_threshold"]), 0.05)
        iou_match = st.slider("Consistency IoU threshold", 0.20, 0.80, float(cfg["matching"]["iou_threshold"]), 0.05)
        st.markdown("---")
        st.markdown(
            f"**Warning Thresholds** (`{artifacts['thresholds']['source']}`)\n"
            f"- Likely reliable: `≥ {artifacts['thresholds']['high_reliability']:.2f}`\n"
            f"- Verification recommended: `≥ {artifacts['thresholds']['medium_reliability']:.2f}`\n"
            f"- High-priority verification: `< {artifacts['thresholds']['medium_reliability']:.2f}`"
        )

    uploaded = st.file_uploader("Upload a SAR image (PNG, JPG, TIFF, BMP)", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"])
    if uploaded is None:
        st.info("Upload a SAR image to inspect enhancements, quality indicators, and (when trained) reliability-aware detections.")
        return

    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_UNCHANGED)
    if img_bgr is None:
        st.error("Could not decode the uploaded image.")
        return

    enh_cfg = cfg["enhancement"]
    versions = generate_enhanced_versions(
        img_bgr,
        lee_window_size=int(enh_cfg["lee"]["window_size"]),
        lee_noise_variance=enh_cfg["lee"]["noise_variance"],
        clahe_clip_limit=float(enh_cfg["clahe"]["clip_limit"]),
        clahe_tile_grid_size=tuple(enh_cfg["clahe"]["tile_grid_size"]),
        as_bgr=True,
    )
    quality = extract_quality_features(
        img_bgr,
        entropy_bins=int(cfg["quality"]["entropy_bins"]),
        local_window_size=int(cfg["quality"]["local_window_size"]),
    )

    st.subheader("1. Original and Enhanced SAR Views")
    cols = st.columns(4)
    titles = {
        "original": "Original SAR",
        "lee": "Lee Filter (5×5)",
        "clahe": "CLAHE (clip=2.0)",
        "lee_clahe": "Lee + CLAHE",
    }
    for col, key in zip(cols, ("original", "lee", "clahe", "lee_clahe")):
        col.image(cv2.cvtColor(versions[key], cv2.COLOR_BGR2RGB), caption=titles[key], use_container_width=True)

    st.subheader("2. Image Quality Indicators & Unfamiliarity")
    st.caption(
        "Note: These statistics are image quality indicators on the input display representation; "
        "they do not directly measure calibrated physical radar speckle noise."
    )
    q_cols = st.columns(4)
    q_cols[0].metric("Mean Intensity", f"{quality['mean_intensity']:.1f}")
    q_cols[1].metric("RMS Contrast", f"{quality['rms_contrast']:.3f}")
    q_cols[2].metric("Entropy (bits)", f"{quality['entropy']:.2f}")
    q_cols[3].metric("Sharpness (Lap. Var.)", f"{quality['laplacian_var']:.1f}")

    anom_score = None
    if artifacts["anomaly"] is not None:
        anom_score = artifacts["anomaly"].score_dict(quality)
        st.metric("Isolation Forest Unfamiliarity Score (higher = more unusual)", f"{anom_score:.4f}")
    else:
        st.caption("Unfamiliarity score unavailable: `models/isolation_forest.pkl` not trained yet.")

    if artifacts["yolo"] is None:
        st.warning("Detection skipped because `models/best.pt` is not present. Train YOLOv8 first to enable detections.")
        return

    st.subheader("3. Four-Version YOLOv8 Detection & Consistency Assessment")
    dets_by_ver: Dict[str, List[Dict[str, Any]]] = {}
    img_h, img_w = versions["original"].shape[:2]
    for key in ("original", "lee", "clahe", "lee_clahe"):
        pred = predict_single_image(
            artifacts["yolo"],
            versions[key],
            conf_threshold=conf_thr,
            iou_nms_threshold=float(cfg["yolo"]["iou_nms_threshold"]),
            imgsz=int(cfg["yolo"]["imgsz"]),
        )
        dets_by_ver[key] = pred["detections"]

    orig_dets = dets_by_ver["original"]
    cons_rows, summary = assess_image_consistency(
        dets_by_ver,
        image_width=img_w,
        image_height=img_h,
        iou_threshold=iou_match,
        image_id=uploaded.name,
    )

    st.write(
        f"**Detected ships (original image):** `{len(orig_dets)}`  |  "
        f"**Enhancement-only detections (tracked separately):** `{summary['total_enhancement_only']}`"
    )
    if len(orig_dets) == 0:
        st.info(
            "Zero ships detected on the original image. **Important:** Zero detections do NOT prove "
            "that no ships are present (missed ships / false negatives can still occur)."
        )
        st.image(cv2.cvtColor(versions["original"], cv2.COLOR_BGR2RGB), caption="Original image (0 detections)", use_container_width=True)
        return

    # Reliability scoring if trained
    rel_scores: List[float] | None = None
    explanations: List[Dict[str, Any]] = []
    high_thr = float(artifacts["thresholds"]["high_reliability"])
    med_thr = float(artifacts["thresholds"]["medium_reliability"])

    if artifacts["reliability"] is not None and anom_score is not None:
        rel_model: ReliabilityModel = artifacts["reliability"]
        cal: ProbabilityCalibrator | None = artifacts["calibrator"]
        explainer = ReliabilityExplainer(rel_model) if rel_model.model_type == "random_forest" else None

        rel_scores = []
        for row in cons_rows:
            feat_row = {**quality, **row, "anomaly_score": anom_score}
            raw_p = rel_model.predict_single(feat_row)
            disp_p = float(cal.transform(np.array([raw_p]))[0]) if cal is not None else raw_p
            rel_scores.append(disp_p)
            lvl, action = classify_reliability_level(disp_p, high_thr, med_thr)
            row["raw_reliability"] = raw_p
            row["estimated_reliability"] = disp_p
            row["anomaly_score"] = anom_score
            row["warning_level"] = lvl
            row["recommended_action"] = action
            if explainer is not None:
                try:
                    explanations.append(
                        explainer.explain_single(
                            feat_row,
                            raw_score=raw_p,
                            calibrated_score=disp_p if cal is not None else None,
                            high_threshold=high_thr,
                            medium_threshold=med_thr,
                        )
                    )
                except Exception as exc:
                    explanations.append({"error": str(exc)})
    else:
        st.caption(
            "Reliability scores unavailable: requires `models/reliability.pkl` and `models/isolation_forest.pkl`."
        )

    st.image(
        _draw_boxes(versions["original"], orig_dets, rel_scores),
        caption="Detected ships (color-coded by reliability when available)",
        use_container_width=True,
    )

    df_out = pd.DataFrame(cons_rows)
    display_cols = [
        c
        for c in [
            "detection_id",
            "confidence",
            "estimated_reliability",
            "warning_level",
            "persistence",
            "conf_std",
            "mean_iou",
            "box_displacement",
            "missing_count",
            "anomaly_score",
        ]
        if c in df_out.columns
    ]
    st.dataframe(df_out[display_cols], use_container_width=True)

    # SHAP Warnings
    if explanations:
        st.subheader("4. Explainable Warnings (SHAP TreeExplainer)")
        for det_row, exp in zip(cons_rows, explanations):
            if "error" in exp:
                st.warning(f"Detection #{det_row['detection_id']}: SHAP unavailable ({exp['error']})")
                continue
            with st.expander(
                f"Detection #{det_row['detection_id']:03d} — "
                f"YOLO: {det_row['confidence']:.1%} | Reliability: {exp['displayed_score']:.1%} ({exp['level']})"
            ):
                st.text(format_warning_text(exp, int(det_row["detection_id"]), float(det_row["confidence"])))
                contrib_df = pd.DataFrame(exp["all_contributions"]).sort_values("shap_value")
                fig, ax = plt.subplots(figsize=(6.5, 3.4))
                colors = ["#d9534f" if v < 0 else "#2ecc71" for v in contrib_df["shap_value"]]
                ax.barh(contrib_df["feature"], contrib_df["shap_value"], color=colors)
                ax.axvline(0.0, color="black", linewidth=0.8)
                ax.set_xlabel("SHAP contribution (raw RF score)")
                ax.set_title(f"Detection #{det_row['detection_id']:03d} Feature Contributions")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

    # CSV Download
    csv_buf = io.StringIO()
    df_out.to_csv(csv_buf, index=False)
    st.download_button(
        label="Download Analysis Results (CSV)",
        data=csv_buf.getvalue(),
        file_name=f"{Path(uploaded.name).stem}_reliability_analysis.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
