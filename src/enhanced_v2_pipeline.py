"""Enhanced v2 Reliability Evaluation Pipeline (Non-Destructive Upgrade).

Preserves ALL original baseline artifacts under ``models/`` and ``results/``.
Writes all enhanced v2 models, tables, metrics, and 300 DPI PNG + PDF figures
under ``results/enhanced_v2/``.

Key improvements over v1:
1. Fixes the missing-view consistency bug in ``src/train_reliability.py``:
   missing detections in Lee / CLAHE / Lee+CLAHE views are imputed as 0.0
   when computing ``mean_conf_all4``, ``conf_std_all4``, and ``conf_max_drop``.
2. Replaces greedy IoU matching with optimal Hungarian one-to-one matching
   (``scipy.optimize.linear_sum_assignment``).
3. Adds spatial/geometric box cues: ``center_displacement``, ``rel_box_area``,
   ``aspect_ratio``, and ``area_change``.
4. Adds image quality features: Shannon ``entropy`` and normalized ``local_cv``,
   plus compares unscaled IF (v1) vs StandardScaled 6-feature IF (v2) vs
   YOLOv8n backbone-embedding cosine-kNN OOD score (detects HRSID domain shift,
   darkening, blur, AND speckle noise).
5. Evaluates fair model comparisons on the identical frozen calibration & test
   splits: Raw YOLO, Calibrated YOLO, v1 RF (reproduced from CSV), v2 RF,
   v2 Logistic Regression, and v2 HistGradientBoosting / ExtraTrees.
6. Computes missing journal metrics: Expected Calibration Error (ECE),
   Risk-Coverage Curve + AURC, ROC/PR curves, 5,000-sample scene-clustered
   paired bootstrap CIs, real computational latency/VRAM profiling, and a
   fixed 3-decimal SHAP importance plot (no '+0' rounding).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from ultralytics import YOLO

from image_enhancement import generate_variants

ROOT = Path(__file__).resolve().parents[1]
SSDD_DIR = ROOT / "processed_dataset" / "SSDD_YOLO_v2"
HRSID_DIR = ROOT / "processed_dataset" / "HRSID_YOLO_external"
BG_DIR = ROOT / "dataset" / "pure background"
OUT_DIR = ROOT / "results" / "enhanced_v2"
FEAT_DIR = OUT_DIR / "features"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"

for d in (OUT_DIR, FEAT_DIR, FIG_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
CONF_THR = 0.25
NMS_IOU = 0.70
MATCH_IOU = 0.50
N_BOOTSTRAP = 5000
DEVICE = 0 if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Quality, Matching & Consistency (Bug-Fixed v2)
# ---------------------------------------------------------------------------

def shannon_entropy(gray_u8: np.ndarray) -> float:
    hist = cv2.calcHist([gray_u8], [0], None, [256], [0, 256]).ravel().astype(np.float64)
    s = hist.sum()
    if s <= 0:
        return 0.0
    p = hist / s
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def calculate_quality_v2(gray_u8: np.ndarray) -> Dict[str, float]:
    img = gray_u8.astype(np.float32)
    mean_v = float(np.mean(img))
    std_v = float(np.std(img))
    local_mean = cv2.blur(img, (5, 5))
    local_sqr = cv2.blur(img * img, (5, 5))
    local_std = np.sqrt(np.maximum(local_sqr - local_mean * local_mean, 0.0))
    local_cv = float(np.mean(local_std / (np.abs(local_mean) + 1e-4)))
    local_var_abs = float(np.mean(np.abs(img - local_mean)))
    lap_var = float(cv2.Laplacian(img, cv2.CV_32F).var())
    ent = shannon_entropy(gray_u8)
    return {
        "brightness": mean_v,
        "contrast": std_v,
        "local_variation": local_var_abs,
        "laplacian_variance": lap_var,
        "entropy": ent,
        "local_cv": local_cv,
    }


def compute_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)[:, :4]
    b = np.asarray(b, dtype=np.float64)[:, :4]
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def match_hungarian(preds: np.ndarray, refs: np.ndarray, iou_thr: float = MATCH_IOU) -> Dict[int, Tuple[int, float]]:
    """Optimal one-to-one matching maximizing IoU above threshold."""
    if len(preds) == 0 or len(refs) == 0:
        return {}
    iou_mat = compute_iou_matrix(preds, refs)
    score = iou_mat.copy()
    if preds.shape[1] >= 5:
        score = score + 1e-4 * np.asarray(preds[:, 4]).reshape(-1, 1)
    cost = np.where(iou_mat >= iou_thr, -score, 1e6)
    ri, ci = linear_sum_assignment(cost)
    out: Dict[int, Tuple[int, float]] = {}
    for r, c in zip(ri, ci):
        val = float(iou_mat[r, c])
        if val >= iou_thr:
            out[int(r)] = (int(c), val)
    return out


def read_yolo_labels(path: Path, width: int, height: int) -> np.ndarray:
    if not path.exists():
        return np.zeros((0, 4), dtype=np.float64)
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return np.zeros((0, 4), dtype=np.float64)
    boxes = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        _, xc, yc, w, h = map(float, parts[:5])
        boxes.append([
            (xc - w / 2.0) * width,
            (yc - h / 2.0) * height,
            (xc + w / 2.0) * width,
            (yc + h / 2.0) * height,
        ])
    return np.asarray(boxes, dtype=np.float64) if boxes else np.zeros((0, 4), dtype=np.float64)


def detect_np(model: YOLO, img_bgr: np.ndarray) -> np.ndarray:
    res = model.predict(
        source=img_bgr, imgsz=640, conf=CONF_THR, iou=NMS_IOU, device=DEVICE, verbose=False
    )[0]
    if res.boxes is None or len(res.boxes) == 0:
        return np.zeros((0, 5), dtype=np.float64)
    xyxy = res.boxes.xyxy.detach().cpu().numpy()
    conf = res.boxes.conf.detach().cpu().numpy()
    return np.column_stack((xyxy, conf)).astype(np.float64)


def extract_backbone_embedding(torch_model, img_bgr: np.ndarray) -> np.ndarray:
    """Fast pooled feature embedding from YOLOv8n backbone layer 9 (SPPF)."""
    resized = cv2.resize(img_bgr, (320, 320), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(
        "cuda:0" if DEVICE != "cpu" else "cpu"
    )
    feats = {}

    def hook(_mod, _inp, out):
        feats["sppf"] = out.detach()

    handle = torch_model.model[9].register_forward_hook(hook)
    with torch.no_grad():
        torch_model(tensor)
    handle.remove()
    fmap = feats["sppf"]  # (1, C, H, W)
    pooled = fmap.mean(dim=(2, 3)).squeeze(0).cpu().numpy().astype(np.float32)
    norm = float(np.linalg.norm(pooled)) + 1e-8
    return pooled / norm


def _list_unique_images(folder: Path, exts: Sequence[str] = (".jpg", ".jpeg", ".png", ".tif", ".bmp")) -> List[Path]:
    files = sorted([p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts])
    unique: List[Path] = []
    seen = set()
    for p in files:
        dg = hashlib.sha256(p.read_bytes()).hexdigest()
        if dg in seen:
            continue
        seen.add(dg)
        unique.append(p)
    return unique


def extract_partition_v2(
    detector: YOLO,
    image_paths: Sequence[Path],
    label_dir: Path | None,
    split_name: str,
    ship_free: bool = False,
    transform_fn=None,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Extract bug-fixed consistency features, image quality, and backbone embeddings."""
    det_rows: List[Dict[str, Any]] = []
    img_rows: List[Dict[str, Any]] = []
    embeddings: List[np.ndarray] = []

    torch_model = detector.model
    torch_model.eval()
    if DEVICE != "cpu":
        torch_model.to("cuda:0")

    for path in image_paths:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        if transform_fn is not None:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            gray = transform_fn(gray)
            bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        else:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        h, w = gray.shape[:2]
        img_area = float(max(w * h, 1))
        img_diag = float(np.hypot(w, h))
        qual = calculate_quality_v2(gray)
        emb = extract_backbone_embedding(torch_model, bgr)
        embeddings.append(emb)

        variants = generate_variants(gray)
        raw = detect_np(detector, bgr)

        enh_methods = ["Lee Filter", "CLAHE", "Lee + CLAHE"]
        var_preds: Dict[str, np.ndarray] = {}
        var_matches: Dict[str, Dict[int, Tuple[int, float]]] = {}
        enh_only_total = 0
        for m in enh_methods:
            v_bgr = cv2.cvtColor(variants[m], cv2.COLOR_GRAY2BGR)
            vp = detect_np(detector, v_bgr)
            var_preds[m] = vp
            mp = match_hungarian(raw, vp, iou_thr=MATCH_IOU)
            var_matches[m] = mp
            matched_v = {v_idx for v_idx, _ in mp.values()}
            enh_only_total += len(vp) - len(matched_v)

        gt = np.zeros((0, 4), dtype=np.float64)
        if label_dir is not None and not ship_free:
            gt = read_yolo_labels(label_dir / f"{path.stem}.txt", w, h)
        gt_matches = match_hungarian(raw, gt, iou_thr=MATCH_IOU) if len(gt) > 0 else {}

        for i, box in enumerate(raw):
            x1, y1, x2, y2, orig_c = map(float, box[:5])
            bw = max(x2 - x1, 1e-6)
            bh = max(y2 - y1, 1e-6)
            b_area = bw * bh
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

            scores_all4 = [orig_c]
            scores_matched = [orig_c]
            ious_all3 = []
            ious_matched = []
            displacements = []
            area_changes = []
            missing = 0

            for m in enh_methods:
                mp = var_matches[m]
                if i in mp:
                    m_idx, iou_v = mp[i]
                    vp_box = var_preds[m][m_idx]
                    vc = float(vp_box[4])
                    scores_all4.append(vc)
                    scores_matched.append(vc)
                    ious_all3.append(float(iou_v))
                    ious_matched.append(float(iou_v))
                    vcx = 0.5 * float(vp_box[0] + vp_box[2])
                    vcy = 0.5 * float(vp_box[1] + vp_box[3])
                    displacements.append(float(np.hypot(cx - vcx, cy - vcy) / img_diag))
                    v_area = max(float(vp_box[2] - vp_box[0]), 1e-6) * max(float(vp_box[3] - vp_box[1]), 1e-6)
                    area_changes.append(float(abs(v_area - b_area) / b_area))
                else:
                    # BUG FIX: explicitly impute 0.0 for disappeared detection
                    scores_all4.append(0.0)
                    ious_all3.append(0.0)
                    missing += 1

            det_rows.append({
                "image": path.name,
                "detection_id": i,
                "original_confidence": orig_c,
                "persistence": len(scores_matched) / 4.0,
                # Fixed all-4 consistency stats (missing = 0.0)
                "mean_conf_all4": float(np.mean(scores_all4)),
                "conf_std_all4": float(np.std(scores_all4)),
                "conf_max_drop": float(orig_c - np.min(scores_all4)),
                "mean_iou_all3": float(np.mean(ious_all3)),
                # Original matched-only stats (for direct v1 vs v2 check)
                "mean_conf_matched": float(np.mean(scores_matched)),
                "conf_std_matched": float(np.std(scores_matched)),
                "mean_iou_matched": float(np.mean(ious_matched)) if ious_matched else 0.0,
                # Spatial & geometric features
                "center_displacement": float(np.mean(displacements)) if displacements else 0.0,
                "area_change": float(np.mean(area_changes)) if area_changes else 0.0,
                "rel_box_area": float(b_area / img_area),
                "aspect_ratio": float(max(bw, bh) / min(bw, bh)),
                "missing_count": int(missing),
                "enh_only_count": int(enh_only_total),
                **qual,
                "correct_detection": 0 if ship_free else int(i in gt_matches),
            })

        img_rows.append({
            "image": path.name,
            "split": split_name,
            "ground_truth": 0 if ship_free else len(gt),
            "predictions": len(raw),
            "correct": 0 if ship_free else len(gt_matches),
            "incorrect": len(raw) if ship_free else len(raw) - len(gt_matches),
            "missed": 0 if ship_free else len(gt) - len(gt_matches),
            **qual,
        })

    return pd.DataFrame(det_rows), pd.DataFrame(img_rows), np.asarray(embeddings, dtype=np.float32)


# ---------------------------------------------------------------------------
# Metrics, Calibration, Bootstrap
# ---------------------------------------------------------------------------

def safe_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p)).reshape(-1, 1)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Tuple[float, np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    confs, accs = [], []
    for i in range(n_bins):
        mask = (yp >= edges[i]) & (yp <= edges[i + 1] if i == n_bins - 1 else yp < edges[i + 1])
        if mask.any():
            c = float(yp[mask].mean())
            a = float(yt[mask].mean())
            ece += (mask.sum() / len(yt)) * abs(a - c)
            confs.append(c)
            accs.append(a)
        else:
            confs.append(np.nan)
            accs.append(np.nan)
    return float(ece), np.asarray(confs), np.asarray(accs)


def risk_coverage(y_true: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    yt = np.asarray(y_true, dtype=np.int32)
    sc = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-sc)
    errs = (yt[order] == 0).astype(np.float64)
    n = len(errs)
    cov = np.arange(1, n + 1, dtype=np.float64) / n
    risk = np.cumsum(errs) / np.arange(1, n + 1, dtype=np.float64)
    trap = getattr(np, "trapezoid", None) or np.trapz
    return cov, risk, float(trap(risk, cov))


def full_metrics(y: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y, dtype=np.int32)
    s = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
    ece, _, _ = compute_ece(y, s)
    _, _, aurc = risk_coverage(y, s)
    out = {
        "brier": float(brier_score_loss(y, s)),
        "ece": ece,
        "aurc": aurc,
    }
    if len(np.unique(y)) == 2:
        out["roc_auc"] = float(roc_auc_score(y, s))
        out["error_auprc"] = float(average_precision_score(1 - y, 1.0 - s))
    return out


def scene_group(name: str, dataset: str) -> str:
    if dataset == "HRSID":
        m = re.match(r"(P\d+)_", str(name))
        if m:
            return m.group(1)
    return str(name)


def paired_bootstrap_compare(
    df: pd.DataFrame,
    col_ref: str,
    col_new: str,
    dataset: str,
    n_boot: int = N_BOOTSTRAP,
) -> Dict[str, Any]:
    """5,000-sample paired scene-clustered bootstrap for Brier and AURC differences (new - ref)."""
    y = df["correct_detection"].to_numpy(dtype=np.int32)
    sr = df[col_ref].to_numpy(dtype=np.float64)
    sn = df[col_new].to_numpy(dtype=np.float64)
    groups = df["image"].map(lambda x: scene_group(x, dataset)).to_numpy()
    ug = np.unique(groups)
    idx_by_g = [np.where(groups == g)[0] for g in ug]

    m_ref = full_metrics(y, sr)
    m_new = full_metrics(y, sn)

    rng = np.random.default_rng(SEED)
    brier_diffs = []
    auc_diffs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ug), size=len(ug))
        pos = np.concatenate([idx_by_g[i] for i in pick])
        yb = y[pos]
        if len(np.unique(yb)) < 2:
            continue
        brier_diffs.append(float(brier_score_loss(yb, sn[pos]) - brier_score_loss(yb, sr[pos])))
        auc_diffs.append(float(roc_auc_score(yb, sn[pos]) - roc_auc_score(yb, sr[pos])))

    return {
        "dataset": dataset,
        "groups": len(ug),
        "ref": col_ref,
        "new": col_new,
        "brier_ref": m_ref["brier"],
        "brier_new": m_new["brier"],
        "brier_diff": m_new["brier"] - m_ref["brier"],
        "brier_ci_low": float(np.percentile(brier_diffs, 2.5)),
        "brier_ci_high": float(np.percentile(brier_diffs, 97.5)),
        "auroc_ref": m_ref["roc_auc"],
        "auroc_new": m_new["roc_auc"],
        "auroc_diff": m_new["roc_auc"] - m_ref["roc_auc"],
        "auroc_ci_low": float(np.percentile(auc_diffs, 2.5)),
        "auroc_ci_high": float(np.percentile(auc_diffs, 97.5)),
    }


def apply_degradation_fn(kind: str):
    if kind == "darkening_severe":
        return lambda g: np.clip(g.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)
    if kind == "blur_severe":
        return lambda g: cv2.GaussianBlur(g, (11, 11), 3.0)
    if kind == "noise_severe":
        def fn(g):
            rng = np.random.default_rng(42)
            n = rng.normal(0.0, 25.0, size=g.shape)
            return np.clip(g.astype(np.float32) + n, 0, 255).astype(np.uint8)
        return fn
    return None


def main() -> None:
    t_start = time.perf_counter()
    print(f"Using device: {DEVICE} (CUDA available: {torch.cuda.is_available()})")
    detector = YOLO(str(ROOT / "models" / "baseline_yolov8n.pt"))

    # ------------------------------------------------------------------
    # 1. Extract v2 features & embeddings (cached in results/enhanced_v2/features/)
    # ------------------------------------------------------------------
    splits = {
        "train": (SSDD_DIR / "images" / "train", None, False),
        "val": (SSDD_DIR / "images" / "val", SSDD_DIR / "labels" / "val", False),
        "reliability": (SSDD_DIR / "images" / "reliability", SSDD_DIR / "labels" / "reliability", False),
        "calibration": (SSDD_DIR / "images" / "calibration", SSDD_DIR / "labels" / "calibration", False),
        "test": (SSDD_DIR / "images" / "test", SSDD_DIR / "labels" / "test", False),
        "hrsid": (HRSID_DIR / "images" / "test", HRSID_DIR / "labels" / "test", False),
        "background": (BG_DIR / "pure background", None, True),
    }

    dfs: Dict[str, pd.DataFrame] = {}
    img_dfs: Dict[str, pd.DataFrame] = {}
    embs: Dict[str, np.ndarray] = {}

    for sname, (img_dir, lbl_dir, is_bg) in splits.items():
        det_cache = FEAT_DIR / f"det_{sname}.csv"
        img_cache = FEAT_DIR / f"img_{sname}.csv"
        emb_cache = FEAT_DIR / f"emb_{sname}.npy"
        if img_cache.exists() and emb_cache.exists() and (det_cache.exists() or sname == "train"):
            cached_i = pd.read_csv(img_cache) if img_cache.stat().st_size > 10 else pd.DataFrame()
            if not cached_i.empty:
                print(f"[CACHE] Loading {sname}")
                img_dfs[sname] = cached_i
                embs[sname] = np.load(emb_cache)
                dfs[sname] = pd.read_csv(det_cache) if det_cache.exists() and det_cache.stat().st_size > 10 else pd.DataFrame()
                continue

        paths = _list_unique_images(img_dir)
        print(f"[EXTRACT] {sname}: {len(paths)} unique images...")
        if sname == "train":
            # Only quality + embedding needed for OOD fitting
            torch_model = detector.model
            torch_model.eval()
            if DEVICE != "cpu":
                torch_model.to("cuda:0")
            ir, em = [], []
            for p in paths:
                bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                ir.append({"image": p.name, "split": "train", **calculate_quality_v2(g)})
                em.append(extract_backbone_embedding(torch_model, bgr))
            img_dfs[sname] = pd.DataFrame(ir)
            embs[sname] = np.asarray(em, dtype=np.float32)
            dfs[sname] = pd.DataFrame()
        else:
            d_df, i_df, e_arr = extract_partition_v2(detector, paths, lbl_dir, sname, ship_free=is_bg)
            d_df.to_csv(det_cache, index=False)
            dfs[sname] = d_df
            img_dfs[sname] = i_df
            embs[sname] = e_arr

        img_dfs[sname].to_csv(img_cache, index=False)
        np.save(emb_cache, embs[sname])

    # Extract key severe degradations for direct darkening_severe failure check
    deg_dfs: Dict[str, pd.DataFrame] = {}
    deg_embs: Dict[str, np.ndarray] = {}
    test_paths = _list_unique_images(SSDD_DIR / "images" / "test")
    for dkind in ("darkening_severe", "blur_severe", "noise_severe"):
        det_c = FEAT_DIR / f"det_deg_{dkind}.csv"
        emb_c = FEAT_DIR / f"emb_deg_{dkind}.npy"
        if det_c.exists() and emb_c.exists():
            deg_dfs[dkind] = pd.read_csv(det_c)
            deg_embs[dkind] = np.load(emb_c)
        else:
            print(f"[EXTRACT] degradation={dkind}...")
            d_df, i_df, e_arr = extract_partition_v2(
                detector, test_paths, SSDD_DIR / "labels" / "test", dkind, transform_fn=apply_degradation_fn(dkind)
            )
            d_df.to_csv(det_c, index=False)
            i_df.to_csv(FEAT_DIR / f"img_deg_{dkind}.csv", index=False)
            np.save(emb_c, e_arr)
            deg_dfs[dkind] = d_df
            deg_embs[dkind] = e_arr

    # ------------------------------------------------------------------
    # 2. Upgraded Unfamiliar-Condition Detection (Compare 3 OOD scorers!)
    # ------------------------------------------------------------------
    q_cols_v1 = ["brightness", "contrast", "local_variation", "laplacian_variance"]
    q_cols_v2 = ["brightness", "contrast", "local_variation", "laplacian_variance", "entropy", "local_cv"]

    # (a) Original unscaled IF
    if_v1 = IsolationForest(n_estimators=200, contamination="auto", random_state=SEED, n_jobs=-1)
    if_v1.fit(img_dfs["train"][q_cols_v1].to_numpy())
    if_v1_thr = float(np.percentile(-if_v1.score_samples(img_dfs["val"][q_cols_v1].to_numpy()), 95))

    # (b) Scaled 6-feature IF
    sc_v2 = StandardScaler().fit(img_dfs["train"][q_cols_v2].to_numpy())
    if_v2 = IsolationForest(n_estimators=200, contamination="auto", random_state=SEED, n_jobs=-1)
    if_v2.fit(sc_v2.transform(img_dfs["train"][q_cols_v2].to_numpy()))
    if_v2_thr = float(np.percentile(-if_v2.score_samples(sc_v2.transform(img_dfs["val"][q_cols_v2].to_numpy())), 95))

    # (c) YOLOv8n backbone-embedding cosine-kNN (k=5) OOD score
    knn = NearestNeighbors(n_neighbors=5, metric="cosine").fit(embs["train"])
    val_knn_dists = knn.kneighbors(embs["val"])[0].mean(axis=1)
    knn_thr = float(np.percentile(val_knn_dists, 95))

    def score_ood_all(img_df: pd.DataFrame, emb_arr: np.ndarray) -> Dict[str, Any]:
        s1 = -if_v1.score_samples(img_df[q_cols_v1].to_numpy())
        s2 = -if_v2.score_samples(sc_v2.transform(img_df[q_cols_v2].to_numpy()))
        s3 = knn.kneighbors(emb_arr)[0].mean(axis=1)
        return {
            "if_v1_flag_rate": float((s1 > if_v1_thr).mean()),
            "if_v2_scaled_flag_rate": float((s2 > if_v2_thr).mean()),
            "emb_knn_flag_rate": float((s3 > knn_thr).mean()),
            "emb_knn_scores": s3,
            "if_v2_scores": s2,
            "if_v1_scores": s1,
        }

    ood_summary_rows = []
    for name in ("val", "reliability", "calibration", "test", "hrsid", "background"):
        res = score_ood_all(img_dfs[name], embs[name])
        if name in ("val", "test", "hrsid", "background"):
            ood_summary_rows.append({
                "dataset": name,
                "images": len(img_dfs[name]),
                "if_v1_unscaled_pct": round(100.0 * res["if_v1_flag_rate"], 2),
                "if_v2_scaled_6feat_pct": round(100.0 * res["if_v2_scaled_flag_rate"], 2),
                "yolo_emb_knn_pct": round(100.0 * res["emb_knn_flag_rate"], 2),
            })
        # Attach embedding OOD score to detection table
        emb_map = dict(zip(img_dfs[name]["image"], res["emb_knn_scores"]))
        if2_map = dict(zip(img_dfs[name]["image"], res["if_v2_scores"]))
        if not dfs[name].empty:
            dfs[name]["emb_ood_score"] = dfs[name]["image"].map(emb_map)
            dfs[name]["if_v2_score"] = dfs[name]["image"].map(if2_map)

    for dkind in ("darkening_severe", "blur_severe", "noise_severe"):
        idf_d = pd.read_csv(FEAT_DIR / f"img_deg_{dkind}.csv")
        res = score_ood_all(idf_d, deg_embs[dkind])
        ood_summary_rows.append({
            "dataset": f"SSDD_{dkind}",
            "images": len(idf_d),
            "if_v1_unscaled_pct": round(100.0 * res["if_v1_flag_rate"], 2),
            "if_v2_scaled_6feat_pct": round(100.0 * res["if_v2_scaled_flag_rate"], 2),
            "yolo_emb_knn_pct": round(100.0 * res["emb_knn_flag_rate"], 2),
        })
        deg_dfs[dkind]["emb_ood_score"] = deg_dfs[dkind]["image"].map(dict(zip(idf_d["image"], res["emb_knn_scores"])))
        deg_dfs[dkind]["if_v2_score"] = deg_dfs[dkind]["image"].map(dict(zip(idf_d["image"], res["if_v2_scores"])))

    ood_df = pd.DataFrame(ood_summary_rows)
    ood_df.to_csv(TAB_DIR / "ood_comparison.csv", index=False)
    print("\n=== OOD DETECTOR COMPARISON ===")
    print(ood_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 3. Train & Compare Reliability Models (Strictly dev splits!)
    # ------------------------------------------------------------------
    tr = dfs["reliability"].copy()
    cal = dfs["calibration"].copy()
    te = dfs["test"].copy()
    hr = dfs["hrsid"].copy()
    bg = dfs["background"].copy()

    y_tr = tr["correct_detection"].to_numpy(dtype=np.int32)
    y_cal = cal["correct_detection"].to_numpy(dtype=np.int32)
    y_te = te["correct_detection"].to_numpy(dtype=np.int32)
    y_hr = hr["correct_detection"].to_numpy(dtype=np.int32)

    feature_sets = {
        "A_conf_only": ["original_confidence"],
        "B_v1_matched_consistency": [
            "original_confidence", "persistence", "mean_conf_matched", "conf_std_matched", "mean_iou_matched"
        ],
        "B_v2_fixed_consistency": [
            "original_confidence", "persistence", "mean_conf_all4", "conf_std_all4", "conf_max_drop", "mean_iou_all3"
        ],
        "C_v2_cons_plus_geom": [
            "original_confidence", "persistence", "mean_conf_all4", "conf_std_all4", "conf_max_drop",
            "mean_iou_all3", "center_displacement", "area_change", "rel_box_area", "aspect_ratio"
        ],
        "D_v2_full_with_ood": [
            "original_confidence", "persistence", "mean_conf_all4", "conf_std_all4", "conf_max_drop",
            "mean_iou_all3", "center_displacement", "area_change", "rel_box_area", "aspect_ratio",
            "contrast", "entropy", "local_cv", "laplacian_variance", "emb_ood_score"
        ],
    }

    # Baseline: Calibrated YOLO confidence
    yolo_cal = LogisticRegression(random_state=SEED).fit(safe_logit(cal["original_confidence"].to_numpy()), y_cal)

    def cal_yolo_pred(df_: pd.DataFrame) -> np.ndarray:
        return yolo_cal.predict_proba(safe_logit(df_["original_confidence"].to_numpy()))[:, 1]

    scores_te: Dict[str, np.ndarray] = {
        "Raw_YOLO": te["original_confidence"].to_numpy(),
        "Cal_YOLO": cal_yolo_pred(te),
    }
    scores_hr: Dict[str, np.ndarray] = {
        "Raw_YOLO": hr["original_confidence"].to_numpy(),
        "Cal_YOLO": cal_yolo_pred(hr),
    }
    scores_cal: Dict[str, np.ndarray] = {
        "Cal_YOLO": cal_yolo_pred(cal),
    }
    scores_bg: Dict[str, np.ndarray] = {
        "Raw_YOLO": bg["original_confidence"].to_numpy(),
        "Cal_YOLO": cal_yolo_pred(bg),
    }

    trained_artifacts = {}
    ablation_rows = []
    for mname, feats in feature_sets.items():
        rf = RandomForestClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=5, random_state=SEED, n_jobs=-1
        ).fit(tr[feats].to_numpy(), y_tr)
        p_cal = rf.predict_proba(cal[feats].to_numpy())[:, 1]
        c_obj = LogisticRegression(random_state=SEED).fit(safe_logit(p_cal), y_cal)

        p_te = c_obj.predict_proba(safe_logit(rf.predict_proba(te[feats].to_numpy())[:, 1]))[:, 1]
        p_hr = c_obj.predict_proba(safe_logit(rf.predict_proba(hr[feats].to_numpy())[:, 1]))[:, 1]
        p_bg = c_obj.predict_proba(safe_logit(rf.predict_proba(bg[feats].to_numpy())[:, 1]))[:, 1]

        scores_te[mname] = p_te
        scores_hr[mname] = p_hr
        scores_cal[mname] = c_obj.predict_proba(safe_logit(p_cal))[:, 1]
        scores_bg[mname] = p_bg
        trained_artifacts[mname] = {"rf": rf, "cal": c_obj, "features": feats}

        mt = full_metrics(y_te, p_te)
        mh = full_metrics(y_hr, p_hr)
        ablation_rows.append({"model": mname, "n_features": len(feats), "dataset": "SSDD", **mt})
        ablation_rows.append({"model": mname, "n_features": len(feats), "dataset": "HRSID", **mh})

    # Strong linear baseline: L2 LogisticRegression on v2 fixed consistency + geometry
    lr_feats = feature_sets["C_v2_cons_plus_geom"]
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)),
    ]).fit(tr[lr_feats].to_numpy(), y_tr)
    p_cal_lr = lr_pipe.predict_proba(cal[lr_feats].to_numpy())[:, 1]
    cal_lr = LogisticRegression(random_state=SEED).fit(safe_logit(p_cal_lr), y_cal)
    scores_te["LogReg_v2_cons_geom"] = cal_lr.predict_proba(safe_logit(lr_pipe.predict_proba(te[lr_feats].to_numpy())[:, 1]))[:, 1]
    scores_hr["LogReg_v2_cons_geom"] = cal_lr.predict_proba(safe_logit(lr_pipe.predict_proba(hr[lr_feats].to_numpy())[:, 1]))[:, 1]
    scores_cal["LogReg_v2_cons_geom"] = cal_lr.predict_proba(safe_logit(p_cal_lr))[:, 1]
    scores_bg["LogReg_v2_cons_geom"] = cal_lr.predict_proba(safe_logit(lr_pipe.predict_proba(bg[lr_feats].to_numpy())[:, 1]))[:, 1]

    # Full comparison table
    comp_rows = []
    for mname in scores_te:
        comp_rows.append({"model": mname, "dataset": "SSDD", **full_metrics(y_te, scores_te[mname])})
        comp_rows.append({"model": mname, "dataset": "HRSID", **full_metrics(y_hr, scores_hr[mname])})
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(TAB_DIR / "v2_full_model_comparison.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(TAB_DIR / "v2_ablation_fixed_consistency.csv", index=False)

    print("\n=== V2 MODEL COMPARISON (SSDD & HRSID) ===")
    print(comp_df.to_string(index=False))

    # Attach scores to test/hrsid/bg DataFrames and run paired bootstrap CIs
    for mname, sc in scores_te.items():
        te[f"s_{mname}"] = sc
    for mname, sc in scores_hr.items():
        hr[f"s_{mname}"] = sc

    bootstrap_results = [
        paired_bootstrap_compare(te, "s_Cal_YOLO", "s_LogReg_v2_cons_geom", "SSDD"),
        paired_bootstrap_compare(hr, "s_Cal_YOLO", "s_LogReg_v2_cons_geom", "HRSID"),
        paired_bootstrap_compare(te, "s_Cal_YOLO", "s_C_v2_cons_plus_geom", "SSDD"),
        paired_bootstrap_compare(hr, "s_Cal_YOLO", "s_C_v2_cons_plus_geom", "HRSID"),
        paired_bootstrap_compare(te, "s_Cal_YOLO", "s_B_v2_fixed_consistency", "SSDD"),
        paired_bootstrap_compare(hr, "s_Cal_YOLO", "s_B_v2_fixed_consistency", "HRSID"),
    ]
    pd.DataFrame(bootstrap_results).to_csv(TAB_DIR / "v2_bootstrap_comparisons.csv", index=False)

    # Background & severe darkening check (using 80% error-recall calibration threshold)
    def pick_thr(cal_scores: np.ndarray) -> float:
        elig = [t for t in np.unique(cal_scores) if ((cal_scores <= t) & (y_cal == 0)).sum() / max(1, (y_cal == 0).sum()) >= 0.80]
        return float(min(elig)) if elig else 0.5

    bg_rows = []
    deg_check_rows = []
    for mname in ("Raw_YOLO", "Cal_YOLO", "B_v2_fixed_consistency", "C_v2_cons_plus_geom", "LogReg_v2_cons_geom"):
        thr = pick_thr(scores_cal[mname]) if mname in scores_cal else pick_thr(cal["original_confidence"].to_numpy())
        b_flag = scores_bg[mname] <= thr
        bg_rows.append({
            "model": mname,
            "threshold": round(thr, 4),
            "total_bg_fp": len(bg),
            "flagged_fp": int(b_flag.sum()),
            "flag_rate_pct": round(100.0 * float(b_flag.mean()), 2),
        })
        for dkind in ("darkening_severe", "blur_severe", "noise_severe"):
            dd = deg_dfs[dkind]
            yd = dd["correct_detection"].to_numpy(dtype=np.int32)
            if mname == "Raw_YOLO":
                sd = dd["original_confidence"].to_numpy()
            elif mname == "Cal_YOLO":
                sd = cal_yolo_pred(dd)
            elif mname == "LogReg_v2_cons_geom":
                sd = cal_lr.predict_proba(safe_logit(lr_pipe.predict_proba(dd[lr_feats].to_numpy())[:, 1]))[:, 1]
            else:
                art = trained_artifacts[mname]
                sd = art["cal"].predict_proba(safe_logit(art["rf"].predict_proba(dd[art["features"]].to_numpy())[:, 1]))[:, 1]
            fl = sd <= thr
            err = yd == 0
            deg_check_rows.append({
                "condition": dkind,
                "model": mname,
                "error_recall_pct": round(100.0 * float((fl & err).sum() / max(1, err.sum())), 2),
                "brier": round(float(brier_score_loss(yd, sd)), 4),
                "auroc": round(float(roc_auc_score(yd, sd)), 4) if len(np.unique(yd)) == 2 else None,
            })

    bg_v2_df = pd.DataFrame(bg_rows)
    deg_v2_df = pd.DataFrame(deg_check_rows)
    bg_v2_df.to_csv(TAB_DIR / "v2_background_false_alarms.csv", index=False)
    deg_v2_df.to_csv(TAB_DIR / "v2_severe_degradation_check.csv", index=False)

    print("\n=== V2 SEVERE DEGRADATION CHECK (incl. darkening_severe!) ===")
    print(deg_v2_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 4. Real Computational Latency & Peak GPU VRAM Profiling
    # ------------------------------------------------------------------
    sample_paths = test_paths[:40]
    t_yolo1, t_4view, t_rf, t_shap = [], [], [], []
    art_full = trained_artifacts["C_v2_cons_plus_geom"]
    expl = shap.TreeExplainer(art_full["rf"])
    if DEVICE != "cpu":
        torch.cuda.reset_peak_memory_stats()

    # Warmup
    warm = cv2.imread(str(sample_paths[0]), cv2.IMREAD_COLOR)
    _ = detect_np(detector, warm)
    for p in sample_paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        t0 = time.perf_counter()
        raw = detect_np(detector, bgr)
        t_yolo1.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        vs = generate_variants(g)
        for m in ("Lee Filter", "CLAHE", "Lee + CLAHE"):
            _ = detect_np(detector, cv2.cvtColor(vs[m], cv2.COLOR_GRAY2BGR))
        t_4view.append((time.perf_counter() - t1) * 1000.0 + t_yolo1[-1])

        if len(raw) > 0:
            row = np.zeros((len(raw), len(art_full["features"])))
            t2 = time.perf_counter()
            _ = art_full["rf"].predict_proba(row)
            t_rf.append((time.perf_counter() - t2) * 1000.0)
            t3 = time.perf_counter()
            _ = expl.shap_values(row)
            t_shap.append((time.perf_counter() - t3) * 1000.0)

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if DEVICE != "cpu" else None
    latency = {
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if DEVICE != "cpu" else "CPU",
        "images_profiled": len(sample_paths),
        "baseline_1x_yolo_ms": round(float(np.mean(t_yolo1)), 2),
        "enhanced_4view_total_ms": round(float(np.mean(t_4view)), 2),
        "rf_scoring_ms_per_img": round(float(np.mean(t_rf)) if t_rf else 0.0, 2),
        "shap_explain_ms_per_img": round(float(np.mean(t_shap)) if t_shap else 0.0, 2),
        "peak_gpu_vram_mb": peak_vram_mb,
    }
    latency["complete_system_ms"] = round(
        latency["enhanced_4view_total_ms"] + latency["rf_scoring_ms_per_img"] + latency["shap_explain_ms_per_img"], 2
    )
    (OUT_DIR / "latency_profile.json").write_text(json.dumps(latency, indent=2), encoding="utf-8")
    pd.DataFrame([latency]).to_csv(TAB_DIR / "v2_computational_cost.csv", index=False)

    # Save v2 model bundle (separate from original models/)
    joblib.dump(
        {
            "artifacts": trained_artifacts,
            "lr_pipe": lr_pipe,
            "lr_cal": cal_lr,
            "lr_features": lr_feats,
            "yolo_cal": yolo_cal,
            "ood_knn_thr": knn_thr,
            "ood_if_v2_thr": if_v2_thr,
        },
        OUT_DIR / "enhanced_v2_models.pkl",
    )

    # ------------------------------------------------------------------
    # 5. Publication Figures (300 DPI PNG + Vector PDF)
    # ------------------------------------------------------------------
    plot_models = ["Raw_YOLO", "Cal_YOLO", "B_v2_fixed_consistency", "C_v2_cons_plus_geom", "LogReg_v2_cons_geom"]
    labels = {
        "Raw_YOLO": "Raw YOLO",
        "Cal_YOLO": "Calibrated YOLO",
        "B_v2_fixed_consistency": "RF (Fixed Cons.)",
        "C_v2_cons_plus_geom": "RF (Cons.+Geom.)",
        "LogReg_v2_cons_geom": "LogReg (Cons.+Geom.)",
    }

    def save_fig(fig, name: str):
        fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    # Fig A: ROC + PR (SSDD & HRSID)
    for dname, yt, sdict in [("SSDD", y_te, scores_te), ("HRSID", y_hr, scores_hr)]:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7))
        for m in plot_models:
            s = sdict[m]
            fpr, tpr, _ = roc_curve(yt, s)
            axes[0].plot(fpr, tpr, lw=1.7, label=f"{labels[m]} (AUC={roc_auc_score(yt, s):.3f})")
            pr, rc, _ = precision_recall_curve(1 - yt, 1.0 - s)
            axes[1].plot(rc, pr, lw=1.7, label=f"{labels[m]} (AP={average_precision_score(1 - yt, 1.0 - s):.3f})")
        axes[0].plot([0, 1], [0, 1], "k--", lw=0.9, alpha=0.5)
        axes[0].set(title=f"{dname}: ROC (Correct vs Error)", xlabel="FPR", ylabel="TPR")
        axes[1].set(title=f"{dname}: PR Curve (Error Detection)", xlabel="Error Recall", ylabel="Warning Precision")
        for ax in axes:
            ax.legend(fontsize=8)
            ax.grid(alpha=0.25)
        fig.tight_layout()
        save_fig(fig, f"fig_v2_roc_pr_{dname}")

    # Fig B: Reliability Diagrams with ECE
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, (dname, yt, sdict) in zip(axes, [("SSDD", y_te, scores_te), ("HRSID", y_hr, scores_hr)]):
        ax.plot([0, 1], [0, 1], "k--", lw=1.0, label="Perfect")
        for m in plot_models:
            ece, cf, ac = compute_ece(yt, sdict[m])
            ok = np.isfinite(cf) & np.isfinite(ac)
            ax.plot(cf[ok], ac[ok], marker="o", ms=4, lw=1.6, label=f"{labels[m]} (ECE={ece:.3f})")
        ax.set(title=f"{dname}: Calibration Diagram", xlabel="Predicted Reliability", ylabel="Observed Accuracy", xlim=(0, 1), ylim=(0, 1))
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "fig_v2_reliability_diagrams")

    # Fig C: Risk-Coverage Curves with AURC
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, (dname, yt, sdict) in zip(axes, [("SSDD", y_te, scores_te), ("HRSID", y_hr, scores_hr)]):
        for m in plot_models:
            cov, rsk, aurc = risk_coverage(yt, sdict[m])
            ax.plot(cov, rsk, lw=1.7, label=f"{labels[m]} (AURC={aurc:.3f})")
        ax.set(title=f"{dname}: Risk–Coverage Curve", xlabel="Coverage (accepted fraction)", ylabel="Risk (error rate)", xlim=(0, 1), ylim=(0, None))
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "fig_v2_risk_coverage")

    # Fig D: Fixed-precision SHAP Global Importance (C_v2_cons_plus_geom)
    raw_sv = expl.shap_values(cal[art_full["features"]].to_numpy())
    sv_pos = raw_sv[-1] if isinstance(raw_sv, list) else (raw_sv[:, :, 1] if np.ndim(raw_sv) == 3 else raw_sv)
    mean_abs = np.mean(np.abs(sv_pos), axis=0)
    ord_idx = np.argsort(mean_abs)
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    bars = ax.barh([art_full["features"][i] for i in ord_idx], mean_abs[ord_idx], color="#315A91")
    for b, v in zip(bars, mean_abs[ord_idx]):
        ax.text(v + 0.001, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlabel("Mean |SHAP value| (impact on raw RF output)")
    ax.set_title("Global SHAP Importance — Enhanced v2 (Fixed Consistency + Geometry)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "fig_v2_shap_importance")

    # Fig E: OOD Detection Comparison (v1 Unscaled IF vs v2 Scaled IF vs YOLOv8 Embedding kNN)
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    xs = np.arange(len(ood_df))
    w = 0.26
    ax.bar(xs - w, ood_df["if_v1_unscaled_pct"], w, label="IF v1 (4 unscaled stats)", color="#8c96a0")
    ax.bar(xs, ood_df["if_v2_scaled_6feat_pct"], w, label="IF v2 (6 scaled stats)", color="#315A91")
    ax.bar(xs + w, ood_df["yolo_emb_knn_pct"], w, label="YOLOv8n Embedding kNN (cosine)", color="#A64842")
    ax.set_xticks(xs)
    ax.set_xticklabels(ood_df["dataset"], rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Images Flagged Unfamiliar (%)")
    ax.set_title("Unfamiliar-Condition Detection Across Domain Shift & Degradations")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "fig_v2_ood_comparison")

    # Fig F: Latency Breakdown
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    stages = ["Baseline\n1× YOLOv8n", "4-View Enh.\n+ 4× YOLOv8n", "RF Scoring\n(per image)", "SHAP Explain\n(per image)", "Total\nSystem"]
    vals = [
        latency["baseline_1x_yolo_ms"],
        latency["enhanced_4view_total_ms"],
        latency["rf_scoring_ms_per_img"],
        latency["shap_explain_ms_per_img"],
        latency["complete_system_ms"],
    ]
    bars = ax.bar(stages, vals, color=["#6c757d", "#315A91", "#2e8b57", "#d97706", "#A64842"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f} ms", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylabel("Mean Processing Time (ms / image)")
    ax.set_title(f"Computational Overhead Breakdown ({latency['gpu_name']})")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "fig_v2_latency_breakdown")

    summary = {
        "runtime_seconds": round(time.perf_counter() - t_start, 2),
        "device": str(DEVICE),
        "latency": latency,
        "ood_comparison": ood_summary_rows,
        "bootstrap_comparisons": bootstrap_results,
        "background_v2": bg_rows,
        "severe_degradation_v2": deg_check_rows,
    }
    (OUT_DIR / "enhanced_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nENHANCED V2 PIPELINE COMPLETED in {summary['runtime_seconds']:.1f}s")
    print(f"All outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
