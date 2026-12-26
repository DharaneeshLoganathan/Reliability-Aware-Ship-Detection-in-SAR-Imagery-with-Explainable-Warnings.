"""Q1-Grade Benchmark Suite: Geometric TTA vs Enhancement Consistency vs Hybrid vs MetaDetect.

Usage:
    python src/q1_benchmark_suite.py --detector yolov8n
    python src/q1_benchmark_suite.py --detector yolo11n

Runs strictly non-destructively under ``results/q1_upgrade/<detector>/``.
Includes:
1. Standard 4-view Geometric TTA baseline (Original, H-Flip, Scale 0.85x, Scale 1.15x)
   with exact inverse box coordinate mapping.
2. 4-view Enhancement-Aware Consistency (Original, Lee 5x5, CLAHE 2.0, Lee+CLAHE)
   with missing-view 0.0 imputation and Hungarian one-to-one matching.
3. 7-view Hybrid Consistency (Original + 3 Enhancements + 3 Geometric TTAs).
4. MetaDetect-style single-pass baseline (confidence + box geometry + image quality,
   zero multi-view).
5. Multi-seed evaluation (5 seeds: 42, 123, 456, 789, 2026) reporting mean +- std
   for Random Forest (n_jobs=1), ExtraTrees, and LogisticRegression.
6. OOD Detection AUROC + Flag Rates: IF v1 (unscaled), IF v2 (scaled 6-feat),
   SPPF Backbone Embedding Cosine-kNN, and Hybrid OOD (max z-score fusion).
7. Clean n_jobs=1 latency & VRAM profiling (eliminating sklearn thread overhead).
8. 5,000-sample paired scene-clustered bootstrap CIs comparing:
   - Enhancement vs Calibrated YOLO
   - Enhancement vs Geometric TTA
   - Hybrid vs Geometric TTA
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from sklearn.ensemble import ExtraTreesClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from ultralytics import YOLO

from enhanced_v2_pipeline import (
    CONF_THR,
    MATCH_IOU,
    NMS_IOU,
    calculate_quality_v2,
    compute_ece,
    extract_backbone_embedding,
    full_metrics,
    match_hungarian,
    read_yolo_labels,
    risk_coverage,
    safe_logit,
    scene_group,
)
from image_enhancement import generate_variants

ROOT = Path(__file__).resolve().parents[1]
SSDD_DIR = ROOT / "processed_dataset" / "SSDD_YOLO_v2"
HRSID_DIR = ROOT / "processed_dataset" / "HRSID_YOLO_external"
BG_DIR = ROOT / "dataset" / "pure background" / "pure background"

DEVICE = 0 if torch.cuda.is_available() else "cpu"
MULTI_SEEDS = [42, 123, 456, 789, 2026]
N_BOOTSTRAP = 5000


def _list_unique(folder: Path) -> List[Path]:
    files = sorted([p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    seen, out = set(), []
    for p in files:
        dg = hashlib.sha256(p.read_bytes()).hexdigest()
        if dg not in seen:
            seen.add(dg)
            out.append(p)
    return out


def _predict_np(model: YOLO, bgr: np.ndarray, imgsz: int = 640) -> np.ndarray:
    res = model.predict(
        source=bgr, imgsz=imgsz, conf=CONF_THR, iou=NMS_IOU, device=DEVICE, verbose=False
    )[0]
    if res.boxes is None or len(res.boxes) == 0:
        return np.zeros((0, 5), dtype=np.float64)
    xyxy = res.boxes.xyxy.detach().cpu().numpy()
    conf = res.boxes.conf.detach().cpu().numpy()
    return np.column_stack((xyxy, conf)).astype(np.float64)


def _detect_hflip(model: YOLO, bgr: np.ndarray, w: int) -> np.ndarray:
    flipped = cv2.flip(bgr, 1)
    preds = _predict_np(model, flipped, imgsz=640)
    if len(preds) == 0:
        return preds
    out = preds.copy()
    out[:, 0] = w - preds[:, 2]
    out[:, 2] = w - preds[:, 0]
    return out


def _detect_scaled(model: YOLO, bgr: np.ndarray, w: int, h: int, scale: float) -> np.ndarray:
    nw = max(32, int(round(w * scale)))
    nh = max(32, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(bgr, (nw, nh), interpolation=interp)
    preds = _predict_np(model, resized, imgsz=640)
    if len(preds) == 0:
        return preds
    out = preds.copy()
    out[:, [0, 2]] = np.clip(preds[:, [0, 2]] / scale, 0.0, float(w))
    out[:, [1, 3]] = np.clip(preds[:, [1, 3]] / scale, 0.0, float(h))
    return out


def _view_stats(
    raw: np.ndarray,
    ref_idx: int,
    view_names: Sequence[str],
    var_preds: Dict[str, np.ndarray],
    var_matches: Dict[str, Dict[int, Tuple[int, float]]],
    img_diag: float,
    prefix: str,
) -> Dict[str, float]:
    """Compute missing-view-imputed (0.0) consistency metrics for a chosen view set."""
    x1, y1, x2, y2, orig_c = map(float, raw[ref_idx, :5])
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    b_area = max(x2 - x1, 1e-6) * max(y2 - y1, 1e-6)

    scores = [orig_c]
    ious = []
    disps = []
    achgs = []
    present = 1

    for vn in view_names:
        mp = var_matches[vn]
        if ref_idx in mp:
            m_idx, iou_v = mp[ref_idx]
            vb = var_preds[vn][m_idx]
            vc = float(vb[4])
            scores.append(vc)
            ious.append(float(iou_v))
            vcx, vcy = 0.5 * float(vb[0] + vb[2]), 0.5 * float(vb[1] + vb[3])
            disps.append(float(np.hypot(cx - vcx, cy - vcy) / img_diag))
            va = max(float(vb[2] - vb[0]), 1e-6) * max(float(vb[3] - vb[1]), 1e-6)
            achgs.append(float(abs(va - b_area) / b_area))
            present += 1
        else:
            scores.append(0.0)
            ious.append(0.0)

    n_total = 1 + len(view_names)
    return {
        f"{prefix}_persistence": present / float(n_total),
        f"{prefix}_mean_conf": float(np.mean(scores)),
        f"{prefix}_conf_std": float(np.std(scores)),
        f"{prefix}_max_drop": float(orig_c - np.min(scores)),
        f"{prefix}_mean_iou": float(np.mean(ious)) if ious else 0.0,
        f"{prefix}_disp": float(np.mean(disps)) if disps else 0.0,
        f"{prefix}_area_chg": float(np.mean(achgs)) if achgs else 0.0,
    }


def extract_all_views_partition(
    detector: YOLO,
    paths: Sequence[Path],
    label_dir: Path | None,
    ship_free: bool = False,
    transform_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    enh_names = ["Lee Filter", "CLAHE", "Lee + CLAHE"]
    tta_names = ["HFlip", "Scale085", "Scale115"]
    all_names = enh_names + tta_names

    det_rows: List[Dict[str, Any]] = []
    img_rows: List[Dict[str, Any]] = []
    embs: List[np.ndarray] = []

    detector.model.eval()
    if DEVICE != "cpu":
        detector.model.to("cuda:0")

    for p in paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if transform_fn is not None:
            gray = transform_fn(gray)
            bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        h, w = gray.shape[:2]
        img_area = float(max(w * h, 1))
        img_diag = float(np.hypot(w, h))
        qual = calculate_quality_v2(gray)
        emb = extract_backbone_embedding(detector.model, bgr)
        embs.append(emb)

        variants = generate_variants(gray)
        raw = _predict_np(detector, bgr, imgsz=640)

        var_preds: Dict[str, np.ndarray] = {
            "Lee Filter": _predict_np(detector, cv2.cvtColor(variants["Lee Filter"], cv2.COLOR_GRAY2BGR)),
            "CLAHE": _predict_np(detector, cv2.cvtColor(variants["CLAHE"], cv2.COLOR_GRAY2BGR)),
            "Lee + CLAHE": _predict_np(detector, cv2.cvtColor(variants["Lee + CLAHE"], cv2.COLOR_GRAY2BGR)),
            "HFlip": _detect_hflip(detector, bgr, w),
            "Scale085": _detect_scaled(detector, bgr, w, h, 0.85),
            "Scale115": _detect_scaled(detector, bgr, w, h, 1.15),
        }
        var_matches = {vn: match_hungarian(raw, vp, iou_thr=MATCH_IOU) for vn, vp in var_preds.items()}

        gt = read_yolo_labels(label_dir / f"{p.stem}.txt", w, h) if (label_dir and not ship_free) else np.zeros((0, 4))
        gt_matches = match_hungarian(raw, gt, iou_thr=MATCH_IOU) if len(gt) > 0 else {}

        for i in range(len(raw)):
            x1, y1, x2, y2, orig_c = map(float, raw[i, :5])
            bw, bh = max(x2 - x1, 1e-6), max(y2 - y1, 1e-6)
            row: Dict[str, Any] = {
                "image": p.name,
                "detection_id": i,
                "original_confidence": orig_c,
                "rel_box_area": float((bw * bh) / img_area),
                "aspect_ratio": float(max(bw, bh) / min(bw, bh)),
                **qual,
                "correct_detection": 0 if ship_free else int(i in gt_matches),
            }
            row.update(_view_stats(raw, i, enh_names, var_preds, var_matches, img_diag, "enh"))
            row.update(_view_stats(raw, i, tta_names, var_preds, var_matches, img_diag, "tta"))
            row.update(_view_stats(raw, i, all_names, var_preds, var_matches, img_diag, "hyb"))
            det_rows.append(row)

        img_rows.append({"image": p.name, **qual})

    return pd.DataFrame(det_rows), pd.DataFrame(img_rows), np.asarray(embs, dtype=np.float32)


def paired_bootstrap_multi(
    df: pd.DataFrame,
    col_ref: str,
    col_new: str,
    dataset: str,
    n_boot: int = N_BOOTSTRAP,
) -> Dict[str, Any]:
    y = df["correct_detection"].to_numpy(dtype=np.int32)
    sr = df[col_ref].to_numpy(dtype=np.float64)
    sn = df[col_new].to_numpy(dtype=np.float64)
    groups = df["image"].map(lambda x: scene_group(x, dataset)).to_numpy()
    ug = np.unique(groups)
    idx_by_g = [np.where(groups == g)[0] for g in ug]
    rng = np.random.default_rng(42)

    b_diffs, a_diffs, ap_diffs = [], [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ug), size=len(ug))
        pos = np.concatenate([idx_by_g[i] for i in pick])
        yb = y[pos]
        if len(np.unique(yb)) < 2:
            continue
        b_diffs.append(float(brier_score_loss(yb, sn[pos]) - brier_score_loss(yb, sr[pos])))
        a_diffs.append(float(roc_auc_score(yb, sn[pos]) - roc_auc_score(yb, sr[pos])))
        ap_diffs.append(float(average_precision_score(1 - yb, 1 - sn[pos]) - average_precision_score(1 - yb, 1 - sr[pos])))

    return {
        "dataset": dataset,
        "comparison": f"{col_new} vs {col_ref}",
        "groups": len(ug),
        "brier_diff": float(brier_score_loss(y, sn) - brier_score_loss(y, sr)),
        "brier_ci_low": float(np.percentile(b_diffs, 2.5)),
        "brier_ci_high": float(np.percentile(b_diffs, 97.5)),
        "auroc_diff": float(roc_auc_score(y, sn) - roc_auc_score(y, sr)),
        "auroc_ci_low": float(np.percentile(a_diffs, 2.5)),
        "auroc_ci_high": float(np.percentile(a_diffs, 97.5)),
        "auprc_diff": float(average_precision_score(1 - y, 1 - sn) - average_precision_score(1 - y, 1 - sr)),
        "auprc_ci_low": float(np.percentile(ap_diffs, 2.5)),
        "auprc_ci_high": float(np.percentile(ap_diffs, 97.5)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detector", choices=["yolov8n", "yolo11n"], default="yolov8n")
    args = parser.parse_args()

    weights = ROOT / "models" / f"baseline_{args.detector}.pt"
    if not weights.exists():
        raise FileNotFoundError(f"Detector weights missing: {weights}")

    out_dir = ROOT / "results" / "q1_upgrade" / args.detector
    cache_dir = out_dir / "cache"
    fig_dir = out_dir / "figures"
    for d in (out_dir, cache_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(f"=== Q1 BENCHMARK SUITE | detector={args.detector} | device={DEVICE} ===")
    detector = YOLO(str(weights))
    t0 = time.perf_counter()

    # 1. Extract 7-view features across SSDD (train/val/reliability/calibration/test), HRSID, background
    splits = {
        "train": (SSDD_DIR / "images" / "train", None, False),
        "val": (SSDD_DIR / "images" / "val", SSDD_DIR / "labels" / "val", False),
        "reliability": (SSDD_DIR / "images" / "reliability", SSDD_DIR / "labels" / "reliability", False),
        "calibration": (SSDD_DIR / "images" / "calibration", SSDD_DIR / "labels" / "calibration", False),
        "test": (SSDD_DIR / "images" / "test", SSDD_DIR / "labels" / "test", False),
        "hrsid": (HRSID_DIR / "images" / "test", HRSID_DIR / "labels" / "test", False),
        "background": (BG_DIR, None, True),
    }
    dfs: Dict[str, pd.DataFrame] = {}
    idfs: Dict[str, pd.DataFrame] = {}
    embs: Dict[str, np.ndarray] = {}

    for sname, (idir, ldir, is_bg) in splits.items():
        dc = cache_dir / f"det_{sname}.csv"
        ic = cache_dir / f"img_{sname}.csv"
        ec = cache_dir / f"emb_{sname}.npy"
        if ic.exists() and ec.exists() and (dc.exists() or sname == "train"):
            print(f"[CACHE] {sname}")
            idfs[sname] = pd.read_csv(ic)
            embs[sname] = np.load(ec)
            dfs[sname] = pd.read_csv(dc) if dc.exists() else pd.DataFrame()
            continue
        paths = _list_unique(idir)
        print(f"[EXTRACT] {sname}: {len(paths)} unique images (7 views)...")
        if sname == "train":
            detector.model.eval()
            if DEVICE != "cpu":
                detector.model.to("cuda:0")
            ir, em = [], []
            for p in paths:
                bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                ir.append({"image": p.name, **calculate_quality_v2(g)})
                em.append(extract_backbone_embedding(detector.model, bgr))
            idfs[sname] = pd.DataFrame(ir)
            embs[sname] = np.asarray(em, dtype=np.float32)
            dfs[sname] = pd.DataFrame()
        else:
            d_df, i_df, e_arr = extract_all_views_partition(detector, paths, ldir, ship_free=is_bg)
            d_df.to_csv(dc, index=False)
            dfs[sname] = d_df
            idfs[sname] = i_df
            embs[sname] = e_arr
        idfs[sname].to_csv(ic, index=False)
        np.save(ec, embs[sname])

    # 2. OOD Comparison + Exact OOD AUROC (ID=SSDD test vs OOD=HRSID / BG)
    q1 = ["brightness", "contrast", "local_variation", "laplacian_variance"]
    q2 = q1 + ["entropy", "local_cv"]
    if1 = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1).fit(idfs["train"][q1].to_numpy())
    sc2 = StandardScaler().fit(idfs["train"][q2].to_numpy())
    if2 = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1).fit(sc2.transform(idfs["train"][q2].to_numpy()))
    knn = NearestNeighbors(n_neighbors=5, metric="cosine").fit(embs["train"])

    def ood_raw(idf: pd.DataFrame, earr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            -if1.score_samples(idf[q1].to_numpy()),
            -if2.score_samples(sc2.transform(idf[q2].to_numpy())),
            knn.kneighbors(earr)[0].mean(axis=1),
        )

    _, v_if2, v_knn = ood_raw(idfs["val"], embs["val"])
    v_if1 = -if1.score_samples(idfs["val"][q1].to_numpy())
    mu_if2, sd_if2 = float(v_if2.mean()), float(v_if2.std()) + 1e-8
    mu_knn, sd_knn = float(v_knn.mean()), float(v_knn.std()) + 1e-8

    v_hyb = np.maximum((v_if2 - mu_if2) / sd_if2, (v_knn - mu_knn) / sd_knn)
    t_if1, t_if2, t_knn, t_hyb = [float(np.percentile(a, 95)) for a in (v_if1, v_if2, v_knn, v_hyb)]

    id_s1, id_s2, id_s3 = ood_raw(idfs["test"], embs["test"])
    id_sh = np.maximum((id_s2 - mu_if2) / sd_if2, (id_s3 - mu_knn) / sd_knn)

    ood_rows = []
    for name in ("test", "hrsid", "background"):
        s1, s2, s3 = ood_raw(idfs[name], embs[name])
        sh = np.maximum((s2 - mu_if2) / sd_if2, (s3 - mu_knn) / sd_knn)
        row = {
            "dataset": name,
            "images": len(idfs[name]),
            "if_v1_flag_pct": round(100.0 * float((s1 > t_if1).mean()), 2),
            "if_v2_flag_pct": round(100.0 * float((s2 > t_if2).mean()), 2),
            "emb_knn_flag_pct": round(100.0 * float((s3 > t_knn).mean()), 2),
            "hybrid_ood_flag_pct": round(100.0 * float((sh > t_hyb).mean()), 2),
        }
        if name != "test":
            y_ood = np.concatenate([np.zeros(len(id_s1)), np.ones(len(s1))])
            row["if_v1_auroc"] = round(float(roc_auc_score(y_ood, np.concatenate([id_s1, s1]))), 4)
            row["if_v2_auroc"] = round(float(roc_auc_score(y_ood, np.concatenate([id_s2, s2]))), 4)
            row["emb_knn_auroc"] = round(float(roc_auc_score(y_ood, np.concatenate([id_s3, s3]))), 4)
            row["hybrid_ood_auroc"] = round(float(roc_auc_score(y_ood, np.concatenate([id_sh, sh]))), 4)
        ood_rows.append(row)
        # Attach OOD scores
        for sname_chk in ("reliability", "calibration", "test", "hrsid", "background"):
            if name == sname_chk and not dfs[name].empty:
                dfs[name]["emb_ood_score"] = dfs[name]["image"].map(dict(zip(idfs[name]["image"], s3)))
                dfs[name]["hybrid_ood_score"] = dfs[name]["image"].map(dict(zip(idfs[name]["image"], sh)))

    for sname in ("reliability", "calibration"):
        _, s2, s3 = ood_raw(idfs[sname], embs[sname])
        sh = np.maximum((s2 - mu_if2) / sd_if2, (s3 - mu_knn) / sd_knn)
        dfs[sname]["emb_ood_score"] = dfs[sname]["image"].map(dict(zip(idfs[sname]["image"], s3)))
        dfs[sname]["hybrid_ood_score"] = dfs[sname]["image"].map(dict(zip(idfs[sname]["image"], sh)))

    ood_df = pd.DataFrame(ood_rows)
    ood_df.to_csv(out_dir / "q1_ood_auroc_and_rates.csv", index=False)
    print("\n=== OOD DETECTION (FLAG % + AUROC vs SSDD test) ===")
    print(ood_df.to_string(index=False))

    # 3. Feature Sets: MetaDetect-style vs Geometric TTA vs Enhancement vs Hybrid vs Proposed Full
    geom = ["rel_box_area", "aspect_ratio"]
    qual = ["contrast", "entropy", "local_cv", "laplacian_variance"]
    enh_f = ["enh_persistence", "enh_mean_conf", "enh_conf_std", "enh_max_drop", "enh_mean_iou", "enh_disp", "enh_area_chg"]
    tta_f = ["tta_persistence", "tta_mean_conf", "tta_conf_std", "tta_max_drop", "tta_mean_iou", "tta_disp", "tta_area_chg"]
    hyb_f = ["hyb_persistence", "hyb_mean_conf", "hyb_conf_std", "hyb_max_drop", "hyb_mean_iou", "hyb_disp", "hyb_area_chg"]

    feature_sets = {
        "MetaDetect_single_view": ["original_confidence"] + geom + qual,
        "Geometric_TTA_4view": ["original_confidence"] + tta_f + geom,
        "Enhancement_4view_ours": ["original_confidence"] + enh_f + geom,
        "Hybrid_7view_Enh_TTA": ["original_confidence"] + hyb_f + geom,
        "Proposed_Full_Enh_OOD": ["original_confidence"] + enh_f + geom + qual + ["hybrid_ood_score"],
        "Proposed_Full_Hyb_OOD": ["original_confidence"] + hyb_f + geom + qual + ["hybrid_ood_score"],
    }

    tr = dfs["reliability"].copy()
    cal = dfs["calibration"].copy()
    te = dfs["test"].copy()
    hr = dfs["hrsid"].copy()
    bg = dfs["background"].copy()
    y_tr = tr["correct_detection"].to_numpy(dtype=np.int32)
    y_cal = cal["correct_detection"].to_numpy(dtype=np.int32)
    y_te = te["correct_detection"].to_numpy(dtype=np.int32)
    y_hr = hr["correct_detection"].to_numpy(dtype=np.int32)

    yolo_cal = LogisticRegression(random_state=42).fit(safe_logit(cal["original_confidence"].to_numpy()), y_cal)
    te_scores: Dict[str, np.ndarray] = {
        "Raw_YOLO": te["original_confidence"].to_numpy(),
        "Cal_YOLO": yolo_cal.predict_proba(safe_logit(te["original_confidence"].to_numpy()))[:, 1],
    }
    hr_scores: Dict[str, np.ndarray] = {
        "Raw_YOLO": hr["original_confidence"].to_numpy(),
        "Cal_YOLO": yolo_cal.predict_proba(safe_logit(hr["original_confidence"].to_numpy()))[:, 1],
    }

    # Multi-seed (5 seeds) evaluation reporting mean +- std
    seed_rows = []
    for mname, feats in feature_sets.items():
        te_list, hr_list = [], []
        for sd in MULTI_SEEDS:
            rf = RandomForestClassifier(
                n_estimators=300, max_depth=5, min_samples_leaf=5, random_state=sd, n_jobs=1
            ).fit(tr[feats].to_numpy(), y_tr)
            p_cal = rf.predict_proba(cal[feats].to_numpy())[:, 1]
            c_obj = LogisticRegression(random_state=42).fit(safe_logit(p_cal), y_cal)
            p_te = c_obj.predict_proba(safe_logit(rf.predict_proba(te[feats].to_numpy())[:, 1]))[:, 1]
            p_hr = c_obj.predict_proba(safe_logit(rf.predict_proba(hr[feats].to_numpy())[:, 1]))[:, 1]
            te_list.append(p_te)
            hr_list.append(p_hr)
            seed_rows.append({"model": mname, "seed": sd, "dataset": "SSDD", **full_metrics(y_te, p_te)})
            seed_rows.append({"model": mname, "seed": sd, "dataset": "HRSID", **full_metrics(y_hr, p_hr)})

        # Ensemble mean across 5 seeds for bootstrap comparison
        te_scores[mname] = np.mean(te_list, axis=0)
        hr_scores[mname] = np.mean(hr_list, axis=0)

    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(out_dir / "q1_multiseed_raw.csv", index=False)

    agg_rows = []
    for mname in ("Raw_YOLO", "Cal_YOLO"):
        agg_rows.append({"model": mname, "dataset": "SSDD", **{k: round(v, 4) for k, v in full_metrics(y_te, te_scores[mname]).items()}})
        agg_rows.append({"model": mname, "dataset": "HRSID", **{k: round(v, 4) for k, v in full_metrics(y_hr, hr_scores[mname]).items()}})

    summary_ms = (
        seed_df.groupby(["model", "dataset"])[["brier", "ece", "aurc", "roc_auc", "error_auprc"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary_ms.columns = ["_".join([c for c in col if c]).strip("_") for col in summary_ms.columns]
    summary_ms.to_csv(out_dir / "q1_multiseed_summary.csv", index=False)

    print("\n=== Q1 MULTI-SEED SUMMARY (5 SEEDS, MEAN ± STD) ===")
    for ds in ("SSDD", "HRSID"):
        print(f"\n--- {ds} ({args.detector}) ---")
        base_m = te_scores if ds == "SSDD" else hr_scores
        yt = y_te if ds == "SSDD" else y_hr
        for bn in ("Raw_YOLO", "Cal_YOLO"):
            mm = full_metrics(yt, base_m[bn])
            print(f"  {bn:24s} | Brier={mm['brier']:.4f} | ECE={mm['ece']:.4f} | AURC={mm['aurc']:.4f} | AUROC={mm['roc_auc']:.4f} | ErrAP={mm['error_auprc']:.4f}")
        sub = summary_ms[summary_ms["dataset"] == ds]
        for r in sub.itertuples():
            print(
                f"  {r.model:24s} | Brier={r.brier_mean:.4f}±{r.brier_std:.4f} | ECE={r.ece_mean:.4f}±{r.ece_std:.4f} "
                f"| AURC={r.aurc_mean:.4f}±{r.aurc_std:.4f} | AUROC={r.roc_auc_mean:.4f}±{r.roc_auc_std:.4f} | ErrAP={r.error_auprc_mean:.4f}±{r.error_auprc_std:.4f}"
            )

    # 4. Paired Scene-Clustered Bootstrap (5,000 samples)
    for k, v in te_scores.items():
        te[f"s_{k}"] = v
    for k, v in hr_scores.items():
        hr[f"s_{k}"] = v

    boot_rows = [
        paired_bootstrap_multi(hr, "s_Cal_YOLO", "s_Enhancement_4view_ours", "HRSID"),
        paired_bootstrap_multi(hr, "s_Geometric_TTA_4view", "s_Enhancement_4view_ours", "HRSID"),
        paired_bootstrap_multi(hr, "s_Geometric_TTA_4view", "s_Hybrid_7view_Enh_TTA", "HRSID"),
        paired_bootstrap_multi(hr, "s_MetaDetect_single_view", "s_Proposed_Full_Hyb_OOD", "HRSID"),
        paired_bootstrap_multi(te, "s_Cal_YOLO", "s_Enhancement_4view_ours", "SSDD"),
        paired_bootstrap_multi(te, "s_Geometric_TTA_4view", "s_Enhancement_4view_ours", "SSDD"),
        paired_bootstrap_multi(te, "s_Geometric_TTA_4view", "s_Hybrid_7view_Enh_TTA", "SSDD"),
    ]
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(out_dir / "q1_paired_bootstrap.csv", index=False)

    # 5. Clean single-thread latency profiling (n_jobs=1 RF!)
    sample_paths = _list_unique(SSDD_DIR / "images" / "test")[:40]
    rf_fast = RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=5, random_state=42, n_jobs=1).fit(
        tr[feature_sets["Enhancement_4view_ours"]].to_numpy(), y_tr
    )
    expl_fast = shap.TreeExplainer(rf_fast)
    warm = cv2.imread(str(sample_paths[0]), cv2.IMREAD_COLOR)
    _ = _predict_np(detector, warm)
    if DEVICE != "cpu":
        torch.cuda.reset_peak_memory_stats()

    t1, t_enh, t_tta, t_hyb, t_rf, t_sh = [], [], [], [], [], []
    for p in sample_paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = g.shape[:2]
        ta = time.perf_counter()
        raw = _predict_np(detector, bgr)
        dt1 = (time.perf_counter() - ta) * 1000.0
        t1.append(dt1)

        tb = time.perf_counter()
        vs = generate_variants(g)
        for m in ("Lee Filter", "CLAHE", "Lee + CLAHE"):
            _ = _predict_np(detector, cv2.cvtColor(vs[m], cv2.COLOR_GRAY2BGR))
        dte = (time.perf_counter() - tb) * 1000.0
        t_enh.append(dt1 + dte)

        tc = time.perf_counter()
        _ = _detect_hflip(detector, bgr, w)
        _ = _detect_scaled(detector, bgr, w, h, 0.85)
        _ = _detect_scaled(detector, bgr, w, h, 1.15)
        dtt = (time.perf_counter() - tc) * 1000.0
        t_tta.append(dt1 + dtt)
        t_hyb.append(dt1 + dte + dtt)

        if len(raw) > 0:
            xr = np.zeros((len(raw), len(feature_sets["Enhancement_4view_ours"])))
            td = time.perf_counter()
            _ = rf_fast.predict_proba(xr)
            t_rf.append((time.perf_counter() - td) * 1000.0)
            te_s = time.perf_counter()
            _ = expl_fast.shap_values(xr)
            t_sh.append((time.perf_counter() - te_s) * 1000.0)

    lat = {
        "detector": args.detector,
        "gpu": torch.cuda.get_device_name(0) if DEVICE != "cpu" else "CPU",
        "baseline_1x_ms": round(float(np.mean(t1)), 2),
        "enh_4view_ms": round(float(np.mean(t_enh)), 2),
        "tta_4view_ms": round(float(np.mean(t_tta)), 2),
        "hybrid_7view_ms": round(float(np.mean(t_hyb)), 2),
        "rf_single_thread_ms": round(float(np.mean(t_rf)) if t_rf else 0.0, 2),
        "shap_ms": round(float(np.mean(t_sh)) if t_sh else 0.0, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 2) if DEVICE != "cpu" else None,
    }
    lat["total_4view_enh_ms"] = round(lat["enh_4view_ms"] + lat["rf_single_thread_ms"] + lat["shap_ms"], 2)
    (out_dir / "q1_latency_profile.json").write_text(json.dumps(lat, indent=2), encoding="utf-8")
    print("\n=== CLEAN SINGLE-THREAD LATENCY PROFILE ===")
    print(json.dumps(lat, indent=2))

    # 6. Publication Figure: TTA vs Enhancement vs Hybrid vs MetaDetect (HRSID & SSDD)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    names_plot = ["Cal_YOLO", "MetaDetect_single_view", "Geometric_TTA_4view", "Enhancement_4view_ours", "Hybrid_7view_Enh_TTA", "Proposed_Full_Hyb_OOD"]
    short = ["Cal.\nYOLO", "MetaDetect\n(1-view)", "Geom.\nTTA", "Enh.\n(Ours)", "Hybrid\n(7-view)", "Full Hyb.\n+ OOD"]
    for ax, (metric_key, title_m) in zip(axes, [("ece", "HRSID ECE (↓)"), ("brier", "HRSID Brier (↓)"), ("error_auprc", "HRSID Error AUPRC (↑)")]):
        vals = [full_metrics(y_hr, hr_scores[m])[metric_key] for m in names_plot]
        colors = ["#64748b", "#94a3b8", "#d97706", "#1d4ed8", "#0f766e", "#b91c1c"]
        bars = ax.bar(range(len(short)), vals, color=colors)
        ax.set_xticks(range(len(short)))
        ax.set_xticklabels(short, fontsize=8.5)
        ax.set_title(f"{args.detector.upper()}: {title_m}")
        ax.grid(axis="y", alpha=0.25)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8)
    fig.tight_layout()
    fig.savefig(fig_dir / f"fig_q1_tta_vs_enh_{args.detector}.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / f"fig_q1_tta_vs_enh_{args.detector}.pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"\nQ1 BENCHMARK ({args.detector}) COMPLETED in {time.perf_counter()-t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
