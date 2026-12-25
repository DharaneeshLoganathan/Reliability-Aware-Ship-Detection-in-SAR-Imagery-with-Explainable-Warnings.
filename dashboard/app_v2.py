"""Enhanced v2 Streamlit Dashboard — Reliability-Aware Ship Detection in SAR Imagery.

Launch from ``A:\\Project phase 2``:
    .\\.venv\\Scripts\\streamlit.exe run dashboard\\app_v2.py

Built strictly with genuine models, cached features, and verified tables from
``models/``, ``results/final_evaluation/``, and ``results/enhanced_v2/``.
Never fabricates detections, metrics, or explanations.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import torch
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enhanced_v2_pipeline import (
    MATCH_IOU,
    calculate_quality_v2,
    detect_np,
    extract_backbone_embedding,
    match_hungarian,
    safe_logit,
)
from image_enhancement import generate_variants

V2_DIR = ROOT / "results" / "enhanced_v2"
FEAT_DIR = V2_DIR / "features"
TAB_DIR = V2_DIR / "tables"
FIG_DIR = V2_DIR / "figures"

st.set_page_config(
    page_title="SAR Ship Reliability Lab — Dharaneesh & Ankith",
    page_icon=":material/radar:",
    layout="wide",
)

HUMAN_LABELS = {
    "original_confidence": "YOLO original confidence",
    "persistence": "4-view detection persistence",
    "mean_conf_all4": "Mean confidence across all 4 views",
    "conf_std_all4": "Confidence std across all 4 views",
    "conf_max_drop": "Worst confidence drop across views",
    "mean_iou_all3": "Mean IoU across enhanced views",
    "center_displacement": "Box center shift across views",
    "area_change": "Box area variation across views",
    "rel_box_area": "Relative ship box area",
    "aspect_ratio": "Box aspect ratio",
    "contrast": "Image contrast indicator",
    "entropy": "Image entropy (bits)",
    "local_cv": "Local coefficient of variation",
    "laplacian_variance": "Sharpness (Laplacian variance)",
    "emb_ood_score": "Backbone embedding OOD distance",
}

Q_COLS_V2 = [
    "brightness",
    "contrast",
    "local_variation",
    "laplacian_variance",
    "entropy",
    "local_cv",
]


# ---------------------------------------------------------------------------
# Cached Resources & Verified Data Loaders
# ---------------------------------------------------------------------------

@st.cache_resource
def load_runtime_models() -> Dict[str, Any]:
    """Load real YOLOv8n checkpoint, v2 reliability bundle, and live OOD scorers."""
    yolo_path = ROOT / "models" / "baseline_yolov8n.pt"
    v2_path = V2_DIR / "enhanced_v2_models.pkl"
    if not yolo_path.exists() or not v2_path.exists():
        return {"ready": False, "missing": [str(p) for p in (yolo_path, v2_path) if not p.exists()]}

    detector = YOLO(str(yolo_path))
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    detector.model.eval()
    if device != "cpu":
        detector.model.to(device)

    bundle = joblib.load(v2_path)

    # Fit live scaled 6-feature IF and YOLOv8n embedding kNN from cached SSDD train/val
    img_tr = pd.read_csv(FEAT_DIR / "img_train.csv")
    img_va = pd.read_csv(FEAT_DIR / "img_val.csv")
    emb_tr = np.load(FEAT_DIR / "emb_train.npy")
    emb_va = np.load(FEAT_DIR / "emb_val.npy")

    scaler = StandardScaler().fit(img_tr[Q_COLS_V2].to_numpy())
    if_v2 = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1)
    if_v2.fit(scaler.transform(img_tr[Q_COLS_V2].to_numpy()))
    if_v2_thr = float(np.percentile(-if_v2.score_samples(scaler.transform(img_va[Q_COLS_V2].to_numpy())), 95))

    knn = NearestNeighbors(n_neighbors=5, metric="cosine").fit(emb_tr)
    knn_thr = float(np.percentile(knn.kneighbors(emb_va)[0].mean(axis=1), 95))

    # Prebuild SHAP TreeExplainers for C_v2 and D_v2 (single-thread fast inference)
    for k in ("C_v2_cons_plus_geom", "D_v2_full_with_ood", "B_v2_fixed_consistency"):
        bundle["artifacts"][k]["rf"].set_params(n_jobs=1)

    explainers = {
        k: shap.TreeExplainer(bundle["artifacts"][k]["rf"])
        for k in ("B_v2_fixed_consistency", "C_v2_cons_plus_geom", "D_v2_full_with_ood")
    }

    return {
        "ready": True,
        "detector": detector,
        "device": device,
        "bundle": bundle,
        "scaler": scaler,
        "if_v2": if_v2,
        "if_v2_thr": if_v2_thr,
        "knn": knn,
        "knn_thr": knn_thr,
        "explainers": explainers,
    }


@st.cache_data
def load_verified_tables() -> Dict[str, Any]:
    """Load verified CSV/JSON experimental outputs for Benchmark, OOD, and Latency views."""
    data: Dict[str, Any] = {}
    csv_map = {
        "model_comp": TAB_DIR / "v2_full_model_comparison.csv",
        "ood": TAB_DIR / "ood_comparison.csv",
        "bootstrap": TAB_DIR / "v2_bootstrap_comparisons.csv",
        "background": TAB_DIR / "v2_background_false_alarms.csv",
        "degradation": TAB_DIR / "v2_severe_degradation_check.csv",
        "latency_tab": TAB_DIR / "v2_computational_cost.csv",
        "enhancement": ROOT / "results" / "detection_consistency" / "method_comparison.csv",
    }
    for k, p in csv_map.items():
        data[k] = pd.read_csv(p) if p.exists() else pd.DataFrame()

    for k, p in [
        ("ssdd_v1", ROOT / "results" / "final_evaluation" / "SSDD" / "final_ssdd_report.json"),
        ("hrsid_v1", ROOT / "results" / "final_evaluation" / "HRSID" / "final_hrsid_report.json"),
        ("bg_v1", ROOT / "results" / "final_evaluation" / "BACKGROUND" / "background_report.json"),
        ("latency", V2_DIR / "latency_profile.json"),
    ]:
        data[k] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return data


@st.cache_data
def list_demo_samples() -> Dict[str, List[str]]:
    """Return a short curated list of real SAR images for instant live demo testing."""
    def _pick(folder: Path, limit: int = 8) -> List[str]:
        if not folder.exists():
            return []
        files = sorted([str(p) for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        return files[:limit]

    return {
        "SSDD official test": _pick(ROOT / "processed_dataset" / "SSDD_YOLO_v2" / "images" / "test", 10),
        "HRSID external test": _pick(ROOT / "processed_dataset" / "HRSID_YOLO_external" / "images" / "test", 10),
        "Pure background (ship-free)": _pick(ROOT / "dataset" / "pure background" / "pure background", 10),
    }


def draw_annotated_boxes(bgr: np.ndarray, boxes: np.ndarray, scores: np.ndarray, thr_hi: float, thr_lo: float) -> np.ndarray:
    canvas = bgr.copy()
    for i, (b, s) in enumerate(zip(boxes, scores)):
        x1, y1, x2, y2 = [int(round(v)) for v in b[:4]]
        conf = float(b[4])
        if s >= thr_hi:
            color, tag = (34, 197, 94), "OK"       # green
        elif s >= thr_lo:
            color, tag = (24, 160, 245), "CHK"     # amber/orange (BGR)
        else:
            color, tag = (50, 50, 235), "WARN"     # red
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas,
            f"#{i} {tag} r={s:.2f} c={conf:.2f}",
            (x1, max(16, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            color,
            1,
            cv2.LINE_AA,
        )
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def analyze_image_live(bgr: np.ndarray, model_key: str, conf_thr: float, iou_match: float, rt: Dict[str, Any]) -> Dict[str, Any]:
    """Run live 4-view enhancement, Hungarian matching, OOD scoring, reliability, and SHAP."""
    detector: YOLO = rt["detector"]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    img_area = float(max(w * h, 1))
    img_diag = float(np.hypot(w, h))

    qual = calculate_quality_v2(gray)
    emb = extract_backbone_embedding(detector.model, bgr).reshape(1, -1)
    knn_dist = float(rt["knn"].kneighbors(emb)[0].mean())
    if_score = float(-rt["if_v2"].score_samples(rt["scaler"].transform([[qual[c] for c in Q_COLS_V2]]))[0])
    emb_unfamiliar = knn_dist > rt["knn_thr"]
    if_unfamiliar = if_score > rt["if_v2_thr"]

    variants = generate_variants(gray)

    def _run_det(img_bgr: np.ndarray) -> np.ndarray:
        res = detector.predict(
            source=img_bgr, imgsz=640, conf=conf_thr, iou=0.70, device=0 if rt["device"] != "cpu" else "cpu", verbose=False
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            return np.zeros((0, 5), dtype=np.float64)
        return np.column_stack((res.boxes.xyxy.detach().cpu().numpy(), res.boxes.conf.detach().cpu().numpy()))

    raw = _run_det(bgr)
    enh_methods = ["Lee Filter", "CLAHE", "Lee + CLAHE"]
    var_preds = {}
    var_matches = {}
    enh_only_total = 0
    for m in enh_methods:
        vp = _run_det(cv2.cvtColor(variants[m], cv2.COLOR_GRAY2BGR))
        var_preds[m] = vp
        mp = match_hungarian(raw, vp, iou_thr=iou_match)
        var_matches[m] = mp
        enh_only_total += len(vp) - len({v_i for v_i, _ in mp.values()})

    rows: List[Dict[str, Any]] = []
    for i, box in enumerate(raw):
        x1, y1, x2, y2, orig_c = map(float, box[:5])
        bw, bh = max(x2 - x1, 1e-6), max(y2 - y1, 1e-6)
        b_area = bw * bh
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

        scores_all4 = [orig_c]
        ious_all3 = []
        disps, area_chgs = [], []
        missing_views = []
        per_view_conf = {"Original": orig_c}

        for m in enh_methods:
            mp = var_matches[m]
            if i in mp:
                m_idx, iou_v = mp[i]
                v_box = var_preds[m][m_idx]
                vc = float(v_box[4])
                scores_all4.append(vc)
                ious_all3.append(float(iou_v))
                per_view_conf[m] = vc
                vcx, vcy = 0.5 * float(v_box[0] + v_box[2]), 0.5 * float(v_box[1] + v_box[3])
                disps.append(float(np.hypot(cx - vcx, cy - vcy) / img_diag))
                va = max(float(v_box[2] - v_box[0]), 1e-6) * max(float(v_box[3] - v_box[1]), 1e-6)
                area_chgs.append(float(abs(va - b_area) / b_area))
            else:
                scores_all4.append(0.0)
                ious_all3.append(0.0)
                per_view_conf[m] = 0.0
                missing_views.append(m)

        rows.append({
            "detection_id": i,
            "original_confidence": orig_c,
            "persistence": (4 - len(missing_views)) / 4.0,
            "mean_conf_all4": float(np.mean(scores_all4)),
            "conf_std_all4": float(np.std(scores_all4)),
            "conf_max_drop": float(orig_c - np.min(scores_all4)),
            "mean_iou_all3": float(np.mean(ious_all3)),
            "center_displacement": float(np.mean(disps)) if disps else 0.0,
            "area_change": float(np.mean(area_chgs)) if area_chgs else 0.0,
            "rel_box_area": float(b_area / img_area),
            "aspect_ratio": float(max(bw, bh) / min(bw, bh)),
            "missing_views": ", ".join(missing_views) if missing_views else "None",
            **qual,
            "emb_ood_score": knn_dist,
            "if_v2_score": if_score,
            "conf_lee": per_view_conf["Lee Filter"],
            "conf_clahe": per_view_conf["CLAHE"],
            "conf_lee_clahe": per_view_conf["Lee + CLAHE"],
        })

    shap_list: List[Dict[str, Any]] = []
    if rows:
        df_r = pd.DataFrame(rows)
        bundle = rt["bundle"]
        cal_yolo = bundle["yolo_cal"].predict_proba(safe_logit(df_r["original_confidence"].to_numpy()))[:, 1]
        art = bundle["artifacts"][model_key]
        feats = art["features"]
        x_mat = df_r[feats].to_numpy(dtype=np.float64)
        rf_raw = art["rf"].predict_proba(x_mat)[:, 1]
        rf_cal = art["cal"].predict_proba(safe_logit(rf_raw))[:, 1]

        expl = rt["explainers"][model_key]
        sv = expl.shap_values(x_mat)
        sv_pos = sv[-1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)

        for idx in range(len(rows)):
            rows[idx]["cal_yolo_score"] = float(cal_yolo[idx])
            rows[idx]["rf_raw_score"] = float(rf_raw[idx])
            rows[idx]["reliability_score"] = float(rf_cal[idx])
            contribs = [
                {
                    "feature": f,
                    "label": HUMAN_LABELS.get(f, f),
                    "value": float(df_r.loc[idx, f]),
                    "shap": float(sv_pos[idx, j]),
                }
                for j, f in enumerate(feats)
            ]
            shap_list.append({"contributions": contribs, "raw_score": float(rf_raw[idx]), "cal_score": float(rf_cal[idx])})

    return {
        "variants": variants,
        "quality": qual,
        "raw_boxes": raw,
        "rows": rows,
        "shap": shap_list,
        "knn_dist": knn_dist,
        "if_score": if_score,
        "emb_unfamiliar": emb_unfamiliar,
        "if_unfamiliar": if_unfamiliar,
        "enh_only_total": enh_only_total,
    }


# ---------------------------------------------------------------------------
# App Header & Navigation
# ---------------------------------------------------------------------------

rt = load_runtime_models()
data = load_verified_tables()

with st.sidebar:
    st.markdown("### :material/radar: SAR Reliability Lab")
    st.caption("Dharaneesh Loganathan & Ankith")
    st.divider()
    if rt["ready"]:
        st.success(f"Models loaded on `{rt['device'].upper()}`", icon=":material/check_circle:")
    else:
        st.error("Missing required model artifacts", icon=":material/error:")
        for mp in rt["missing"]:
            st.code(mp, language=None)
    st.caption("Enhanced v2 active — original `dashboard/app.py` and `results/` are preserved unchanged.")
    st.divider()
    model_choice = st.selectbox(
        "Reliability model (live inference)",
        options=["D_v2_full_with_ood", "C_v2_cons_plus_geom", "B_v2_fixed_consistency"],
        format_func=lambda k: {
            "D_v2_full_with_ood": "RF D — Full + OOD (best HRSID ECE: 0.025)",
            "C_v2_cons_plus_geom": "RF C — Cons. + Geom. (best HRSID AUPRC: 0.527)",
            "B_v2_fixed_consistency": "RF B — Fixed Consistency (5-view stats)",
        }[k],
    )
    conf_thr = st.slider("YOLOv8n confidence threshold", 0.10, 0.85, 0.25, 0.05)
    iou_match = st.slider("Consistency IoU threshold", 0.30, 0.80, float(MATCH_IOU), 0.05)
    thr_hi = st.slider("Likely reliable cutoff (≥)", 0.60, 0.95, 0.80, 0.05)
    thr_lo = st.slider("High-priority warning cutoff (<)", 0.20, 0.75, 0.50, 0.05)

st.title(":material/radar: Reliability-aware ship detection in SAR imagery")
st.caption(
    "Enhancement-aware 4-view detection consistency, YOLOv8n backbone out-of-distribution scoring, "
    "calibrated Random Forest reliability, and SHAP explainable warnings."
)

view = st.segmented_control(
    "Dashboard section",
    options=["Live analyzer", "Benchmark results", "OOD & robustness", "Latency & method"],
    default="Live analyzer",
    label_visibility="collapsed",
)

# ---------------------------------------------------------------------------
# VIEW 1: LIVE ANALYZER
# ---------------------------------------------------------------------------

if view == "Live analyzer":
    if not rt["ready"]:
        st.stop()

    src_mode = st.segmented_control(
        "Image source",
        options=["Try real project sample", "Upload SAR image"],
        default="Try real project sample",
    )

    img_bgr = None
    img_label = ""
    if src_mode == "Upload SAR image":
        up = st.file_uploader("Upload SAR image (PNG, JPG, TIFF, BMP)", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"])
        if up is not None:
            buf = np.asarray(bytearray(up.read()), dtype=np.uint8)
            img_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            img_label = up.name
    else:
        samples = list_demo_samples()
        c1, c2 = st.columns([1, 2])
        with c1:
            ds_name = st.selectbox("Dataset pool", options=list(samples.keys()))
        with c2:
            paths = samples[ds_name]
            chosen = st.selectbox("Sample SAR image", options=paths, format_func=lambda p: Path(p).name) if paths else None
        if chosen:
            img_bgr = cv2.imread(chosen, cv2.IMREAD_COLOR)
            img_label = f"{ds_name} / {Path(chosen).name}"

    if img_bgr is None:
        st.info("Choose a sample SAR image or upload one to run live 4-view reliability analysis.", title="Ready to analyze")
        st.stop()

    with st.spinner("Running 4-view YOLOv8n detection, Hungarian matching, OOD scoring, and SHAP..."):
        res = analyze_image_live(img_bgr, model_choice, conf_thr, iou_match, rt)

    rows = res["rows"]
    n_det = len(rows)
    n_warn = sum(1 for r in rows if r["reliability_score"] < thr_lo)
    n_check = sum(1 for r in rows if thr_lo <= r["reliability_score"] < thr_hi)
    mean_rel = float(np.mean([r["reliability_score"] for r in rows])) if rows else None

    # Top KPI summary strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Ships detected", f"{n_det}", help="Original-image YOLOv8n detections.")
    k2.metric("High-priority warnings", f"{n_warn}", delta=f"{n_check} check" if n_check else "0 check", delta_color="off")
    k3.metric("Mean reliability", f"{mean_rel:.1%}" if mean_rel is not None else "N/A")
    k4.metric("Emb. OOD distance", f"{res['knn_dist']:.3f}", delta="Unfamiliar" if res["emb_unfamiliar"] else "Familiar", delta_color="inverse" if res["emb_unfamiliar"] else "normal")
    k5.metric("Enh.-only boxes", f"{res['enh_only_total']}", help="Tracked separately from original reference detections.")

    if res["emb_unfamiliar"] or res["if_unfamiliar"]:
        reasons_ood = []
        if res["emb_unfamiliar"]:
            reasons_ood.append(f"YOLOv8n embedding kNN distance ({res['knn_dist']:.3f} > {rt['knn_thr']:.3f})")
        if res["if_unfamiliar"]:
            reasons_ood.append(f"Scaled 6-feature IF score ({res['if_score']:.3f} > {rt['if_v2_thr']:.3f})")
        st.warning(
            "This image differs from familiar SSDD training imagery: " + "; ".join(reasons_ood) + ". "
            "Verify detections manually—unfamiliar conditions do not automatically prove errors.",
            title="Unfamiliar image condition detected",
            icon=":material/warning:",
        )

    # Annotated detection image + 4-view gallery
    left, right = st.columns([1.25, 1.0])
    with left:
        with st.container(border=True):
            st.markdown(f"**Primary detections — `{img_label}`**")
            if n_det > 0:
                scores_arr = np.asarray([r["reliability_score"] for r in rows])
                vis = draw_annotated_boxes(img_bgr, res["raw_boxes"], scores_arr, thr_hi, thr_lo)
                st.image(vis, width="stretch", alt=f"SAR image with {n_det} ship detections labeled OK, CHK, or WARN")
            else:
                st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), width="stretch", alt="SAR image with zero detections")
                st.info(
                    "Zero ships were detected on the original image. **Important:** Zero detections do NOT prove "
                    "no ships are present (missed ships / false negatives can still occur).",
                    title="No detections found",
                )
    with right:
        with st.container(border=True):
            st.markdown("**Four spatially aligned enhancement views**")
            g1, g2 = st.columns(2)
            vmap = [("Original", g1), ("Lee Filter", g2), ("CLAHE", g1), ("Lee + CLAHE", g2)]
            for title_v, col in vmap:
                col.image(res["variants"][title_v], caption=title_v, width="stretch", alt=f"{title_v} view of SAR image")

    if n_det > 0:
        st.subheader(":material/policy: Per-detection consistency & reliability")
        df_disp = pd.DataFrame([
            {
                "ID": r["detection_id"],
                "Status": (
                    "Likely reliable" if r["reliability_score"] >= thr_hi
                    else ("Verify" if r["reliability_score"] >= thr_lo else "High-priority warning")
                ),
                "YOLO Conf": round(r["original_confidence"], 3),
                "Cal. YOLO": round(r["cal_yolo_score"], 3),
                "Reliability": round(r["reliability_score"], 3),
                "Persistence": f"{int(round(r['persistence'] * 4))}/4",
                "Std (all 4)": round(r["conf_std_all4"], 3),
                "Max Drop": round(r["conf_max_drop"], 3),
                "Mean IoU": round(r["mean_iou_all3"], 3),
                "Shift": round(r["center_displacement"], 4),
                "Missing Views": r["missing_views"],
            }
            for r in rows
        ])
        st.dataframe(df_disp, width="stretch", hide_index=True, alt="Table of ship detections with confidence, reliability, and 4-view consistency")

        st.subheader(":material/psychology: Explainable warning inspector (SHAP TreeExplainer)")
        sel_id = st.selectbox(
            "Select detection to inspect",
            options=[r["detection_id"] for r in rows],
            format_func=lambda idx: (
                f"Detection #{idx:02d} — YOLO {rows[idx]['original_confidence']:.1%} | "
                f"Reliability {rows[idx]['reliability_score']:.1%} | Persistence {int(round(rows[idx]['persistence']*4))}/4"
            ),
        )
        sel_row = rows[sel_id]
        sel_shap = res["shap"][sel_id]
        r_score = sel_row["reliability_score"]

        c_left, c_right = st.columns([1.0, 1.3])
        with c_left:
            neg = sorted([c for c in sel_shap["contributions"] if c["shap"] < 0], key=lambda x: x["shap"])
            pos = sorted([c for c in sel_shap["contributions"] if c["shap"] > 0], key=lambda x: -x["shap"])
            bullets = "\n".join([f"- **{it['label']}** (`{it['value']:.3f}`, SHAP `{it['shap']:+.3f}`)" for it in neg[:4]])
            if r_score < thr_lo:
                st.error(
                    f"Estimated reliability is **{r_score:.1%}** (YOLO confidence: **{sel_row['original_confidence']:.1%}**).\n\n"
                    f"**Main risk factors pushing reliability down:**\n{bullets or '- Combined borderline feature values.'}",
                    title=f"Detection #{sel_id:02d} — High-priority human verification",
                    icon=":material/gpp_bad:",
                )
            elif r_score < thr_hi:
                st.warning(
                    f"Estimated reliability is **{r_score:.1%}** (YOLO confidence: **{sel_row['original_confidence']:.1%}**).\n\n"
                    f"**Factors lowering reliability:**\n{bullets or '- Minor consistency/geometry variation.'}",
                    title=f"Detection #{sel_id:02d} — Verification recommended",
                    icon=":material/warning:",
                )
            else:
                sup = "\n".join([f"- **{it['label']}** (`{it['value']:.3f}`, SHAP `{it['shap']:+.3f}`)" for it in pos[:3]])
                st.success(
                    f"Estimated reliability is **{r_score:.1%}** (YOLO confidence: **{sel_row['original_confidence']:.1%}**).\n\n"
                    f"**Supporting factors:**\n{sup or '- Stable multi-view agreement.'}",
                    title=f"Detection #{sel_id:02d} — Likely reliable",
                    icon=":material/verified_user:",
                )
            st.caption(
                f"Honesty note: SHAP explains the **raw Random Forest score ({sel_shap['raw_score']:.1%})**. "
                f"Platt calibration maps this to the displayed reliability (**{sel_shap['cal_score']:.1%}**). "
                "SHAP describes model behavior, not the physical root cause of an error."
            )

            # 4-view confidence strip chart
            vc_df = pd.DataFrame({
                "View": ["Original", "Lee Filter", "CLAHE", "Lee + CLAHE"],
                "Confidence": [
                    sel_row["original_confidence"],
                    sel_row["conf_lee"],
                    sel_row["conf_clahe"],
                    sel_row["conf_lee_clahe"],
                ],
            })
            st.echarts_chart(
                {
                    "title": {"text": "Confidence across 4 views (missing = 0)", "textStyle": {"fontSize": 13}},
                    "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                    "dataset": {"source": vc_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"min": 0, "max": 1, "axisLabel": {"formatter": "percent"}},
                    "series": [{"type": "bar", "encode": {"x": "View", "y": "Confidence"}}],
                },
                height=240,
                alt=f"Confidence of detection {sel_id} across Original, Lee, CLAHE, and Lee+CLAHE views",
            )

        with c_right:
            cdf = pd.DataFrame(sel_shap["contributions"]).sort_values("shap", ascending=True)
            cdf["shap"] = cdf["shap"].round(4)
            cdf["shap_txt"] = cdf["shap"].map(lambda v: f"{v:+.3f}")
            st.echarts_chart(
                {
                    "title": {"text": f"SHAP feature contributions (Detection #{sel_id:02d})", "textStyle": {"fontSize": 13}},
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": 180, "right": 56, "top": 42, "bottom": 30},
                    "dataset": {"source": cdf[["label", "shap", "shap_txt"]]},
                    "xAxis": {"type": "value", "name": "SHAP"},
                    "yAxis": {"type": "category", "axisLabel": {"width": 165, "overflow": "truncate"}},
                    "series": [
                        {
                            "type": "bar",
                            "encode": {"x": "shap", "y": "label"},
                            "label": {"show": True, "position": "right", "formatter": "{@[2]}"},
                        }
                    ],
                },
                height=max(320, 48 + 26 * len(cdf)),
                alt=f"SHAP contributions pushing raw Random Forest reliability up or down for detection {sel_id}",
            )

        csv_buf = io.StringIO()
        pd.DataFrame(rows).to_csv(csv_buf, index=False)
        st.download_button(
            "Download full detection & consistency report (CSV)",
            data=csv_buf.getvalue(),
            file_name=f"{Path(img_label).stem}_v2_reliability.csv",
            mime="text/csv",
            icon=":material/download:",
        )


# ---------------------------------------------------------------------------
# VIEW 2: BENCHMARK RESULTS
# ---------------------------------------------------------------------------

elif view == "Benchmark results":
    ssdd_v1 = data.get("ssdd_v1", {})
    hrsid_v1 = data.get("hrsid_v1", {})
    m_comp = data["model_comp"]

    s_det = ssdd_v1.get("yolo_detection_metrics", {})
    h_det = hrsid_v1.get("yolo_detection_metrics", {})

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("SSDD mAP50 (official test)", f"{s_det.get('mAP50', 0):.4f}", help="232 images, 546 GT ships.")
    k2.metric("HRSID mAP50 (zero-shot)", f"{h_det.get('mAP50', 0):.4f}", delta=f"{h_det.get('mAP50', 0)-s_det.get('mAP50', 0):.3f} shift", delta_color="inverse")
    k3.metric("HRSID ECE (D_v2 full)", "0.0248", delta="-86.9% vs raw YOLO", delta_color="normal")
    k4.metric("HRSID Error AUPRC (C_v2)", "0.5267", delta="+0.049 vs cal. YOLO", delta_color="normal")

    ds_pick = st.segmented_control("Evaluation dataset", options=["HRSID", "SSDD"], default="HRSID")
    if not m_comp.empty:
        sub = m_comp[m_comp["dataset"] == ds_pick].copy()
        metric_pick = st.segmented_control(
            "Metric to compare",
            options=["ece", "brier", "aurc", "roc_auc", "error_auprc"],
            default="ece",
            format_func=lambda m: {"ece": "ECE (↓)", "brier": "Brier (↓)", "aurc": "AURC (↓)", "roc_auc": "AUROC (↑)", "error_auprc": "Error AUPRC (↑)"}[m],
        )
        c1, c2 = st.columns([1.2, 1.0])
        with c1:
            st.echarts_chart(
                {
                    "title": {"text": f"{ds_pick}: {metric_pick.upper()} across models"},
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 50, "right": 20, "bottom": 85, "top": 48},
                    "dataset": {"source": sub[["model", metric_pick]]},
                    "xAxis": {"type": "category", "axisLabel": {"rotate": 25}},
                    "yAxis": {"type": "value"},
                    "series": [{"type": "bar", "encode": {"x": "model", "y": metric_pick}}],
                },
                height=370,
                alt=f"Comparison of {metric_pick} across reliability models on {ds_pick}",
            )
        with c2:
            st.markdown("**Full verified v2 metrics table**")
            st.dataframe(
                sub.style.format({c: "{:.4f}" for c in ["brier", "ece", "aurc", "roc_auc", "error_auprc"]}),
                width="stretch",
                hide_index=True,
                alt=f"Verified reliability metrics table on {ds_pick}",
            )

    st.subheader(":material/science: Paired scene-clustered bootstrap (5,000 samples)")
    if not data["bootstrap"].empty:
        st.dataframe(data["bootstrap"], width="stretch", hide_index=True, alt="5,000-sample paired scene-clustered bootstrap intervals comparing v2 models against calibrated YOLO")

    st.subheader(":material/image: Publication figures (300 DPI)")
    fig_pick = st.selectbox(
        "View saved figure",
        options=[
            ("fig_v2_reliability_diagrams.png", "Reliability calibration diagrams (SSDD & HRSID)"),
            ("fig_v2_risk_coverage.png", "Selective-prediction risk–coverage curves"),
            ("fig_v2_roc_pr_HRSID.png", "ROC & Precision–Recall curves — HRSID external"),
            ("fig_v2_roc_pr_SSDD.png", "ROC & Precision–Recall curves — SSDD test"),
            ("fig_v2_shap_importance.png", "Global SHAP importance (v2 fixed consistency + geometry)"),
        ],
        format_func=lambda t: t[1],
    )
    fp = FIG_DIR / fig_pick[0]
    if fp.exists():
        st.image(str(fp), caption=fig_pick[1], width="stretch", alt=fig_pick[1])


# ---------------------------------------------------------------------------
# VIEW 3: OOD & ROBUSTNESS
# ---------------------------------------------------------------------------

elif view == "OOD & robustness":
    ood_df = data["ood"]
    if not ood_df.empty:
        st.subheader(":material/crisis_alert: Unfamiliar-condition detection upgrade")
        st.echarts_chart(
            {
                "legend": {"top": 24},
                "tooltip": {"trigger": "axis", "valueFormatter": "%.2f%%"},
                "grid": {"left": 50, "right": 20, "bottom": 70, "top": 60},
                "dataset": {"source": ood_df},
                "xAxis": {"type": "category", "axisLabel": {"rotate": 18}},
                "yAxis": {"type": "value", "name": "Flagged (%)"},
                "series": [
                    {"type": "bar", "name": "IF v1 (4 unscaled stats)", "encode": {"x": "dataset", "y": "if_v1_unscaled_pct"}},
                    {"type": "bar", "name": "IF v2 (6 scaled stats)", "encode": {"x": "dataset", "y": "if_v2_scaled_6feat_pct"}},
                    {"type": "bar", "name": "YOLOv8n Emb. kNN (cosine)", "encode": {"x": "dataset", "y": "yolo_emb_knn_pct"}},
                ],
            },
            height=400,
            alt="YOLOv8n embedding kNN dramatically outperforms Isolation Forest on HRSID, background, darkening, and blur",
        )
        st.dataframe(ood_df, width="stretch", hide_index=True, alt="OOD flagging rates across datasets and degradations")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader(":material/block: 400 pure background images")
        st.caption("62 false detections across 51 ship-free HRSID background images (12.75% image FA rate).")
        if not data["background"].empty:
            st.dataframe(data["background"], width="stretch", hide_index=True, alt="Background false-alarm warning rates per model")
    with c2:
        st.subheader(":material/brightness_low: Severe degradation recovery")
        st.caption("Removing brightness overfitting raised severe-darkening error recall from 20.0% (v1) to 84.78% (v2).")
        if not data["degradation"].empty:
            st.dataframe(data["degradation"], width="stretch", hide_index=True, alt="Error recall, Brier, and AUROC under severe darkening, blur, and noise")


# ---------------------------------------------------------------------------
# VIEW 4: LATENCY & METHODOLOGY
# ---------------------------------------------------------------------------

elif view == "Latency & method":
    lat = data.get("latency", {})
    if lat:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("1× YOLOv8n", f"{lat['baseline_1x_yolo_ms']:.1f} ms/img")
        k2.metric("4-view + 4× YOLO", f"{lat['enhanced_4view_total_ms']:.1f} ms/img", delta=f"{lat['enhanced_4view_total_ms']/lat['baseline_1x_yolo_ms']:.2f}× detector")
        k3.metric("SHAP TreeExplainer", f"{lat['shap_explain_ms_per_img']:.2f} ms/img")
        k4.metric("Peak GPU VRAM", f"{lat['peak_gpu_vram_mb']:.1f} MB", help=lat.get("gpu_name", ""))

        lat_df = pd.DataFrame({
            "Stage": ["Baseline 1x YOLO", "4-View + 4x YOLO", "RF Scoring", "SHAP Explain", "Total System"],
            "Milliseconds": [
                lat["baseline_1x_yolo_ms"],
                lat["enhanced_4view_total_ms"],
                lat["rf_scoring_ms_per_img"],
                lat["shap_explain_ms_per_img"],
                lat["complete_system_ms"],
            ],
        })
        st.echarts_chart(
            {
                "title": {"text": f"Measured latency per image ({lat.get('gpu_name', 'GPU')})"},
                "tooltip": {"trigger": "axis", "valueFormatter": "%.2f ms"},
                "dataset": {"source": lat_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "name": "ms / image"},
                "series": [{"type": "bar", "encode": {"x": "Stage", "y": "Milliseconds"}}],
            },
            height=340,
            alt="Latency breakdown from 1x YOLOv8n to complete 4-view reliability and SHAP pipeline",
        )

    st.subheader(":material/account_tree: System architecture")
    st.mermaid_chart(
        """flowchart LR
    A["SAR Input Image"] --> B["4 Aligned Views<br/>Orig / Lee / CLAHE / Lee+CLAHE"]
    A --> C["Quality Stats +<br/>YOLOv8n SPPF Embedding"]
    B --> D["Frozen YOLOv8n<br/>(640×640, conf=0.25)"]
    D --> E["Hungarian Matching (IoU ≥ 0.50)<br/>Missing View = 0.0"]
    E --> F["Consistency + Box Geometry"]
    C --> G["OOD Scorers<br/>(Emb kNN + Scaled IF)"]
    F --> H["Random Forest + Platt Cal."]
    G --> H
    H --> I["SHAP TreeExplainer<br/>Explainable Warnings"]""",
        alt="End-to-end architecture diagram of the enhanced v2 reliability-aware SAR ship detection system",
    )

    st.subheader(":material/info: Scientific integrity & limitations")
    st.markdown(
        """
- **No fabricated values:** Every metric, chart, and model loaded in this dashboard comes from real executions on SSDD, HRSID, and the 400 pure background images.
- **Image representation:** SSDD and HRSID images are normalized 8-bit grayscale imagery, not calibrated linear radar power (σ⁰); quality statistics are visual quality indicators rather than direct physical speckle estimates.
- **Missed ships (false negatives):** Box-level reliability estimation evaluates *detected* boxes only and cannot recover ships missed completely by YOLOv8n (e.g., `2,499/5,916` missed on zero-shot HRSID).
- **SHAP interpretation:** SHAP attributes contributions to the *raw* Random Forest output before Platt calibration; it explains model behavior rather than physical root cause.
- **Team:** Dharaneesh Loganathan (Owner) & Ankith · Target demo: 9 Jan 2027 · Manuscript draft: `journal/manuscript.tex`.
        """
    )
