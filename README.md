# Reliability-Aware Ship Detection in SAR Imagery with Explainable Warnings

**Team:** Dharaneesh Loganathan & Ankith  
**Target Demo:** 9 January 2027 | **Target Manuscript:** 10 January 2027  
**Environment:** Python + CUDA PyTorch `2.8.0+cu128` (`.venv\`) on NVIDIA GeForce RTX 3050 Laptop GPU

---

## Project Summary
An end-to-end, reproducible research prototype that detects ships in SAR imagery with **YOLOv8n**, measures **enhancement-aware 4-view detection consistency** (`Original`, `Lee Filter 5×5`, `CLAHE clip=2.0`, `Lee+CLAHE`), flags unfamiliar conditions (**Isolation Forest** + **YOLOv8n backbone-embedding cosine-kNN**), estimates calibrated detection reliability (**Random Forest** + **Platt scaling**), explains warnings with **SHAP TreeExplainer**, and serves an interactive **Streamlit dashboard**.

## Key Verified Results

### Baseline Detection (`models/baseline_yolov8n.pt`)
- **SSDD official test** (`232` images, `546` ships): **mAP50 = `0.9758`**, mAP50–95 = `0.6858`, Precision = `0.9399`, Recall = `0.9267`
- **HRSID external test** (`1,961` images, `5,916` ships, zero-shot): **mAP50 = `0.6898`**, mAP50–95 = `0.4528`, Precision = `0.8374`, Recall = `0.5759`
- **400 ship-free background images:** `62` false detections across `51` images (`12.75%` image FA rate)

### Enhanced v2 Pipeline Highlights (`results/enhanced_v2/`)
1. **Missing-view consistency fix + Hungarian matching + box geometry (`C_v2_cons_plus_geom` / `D_v2_full_with_ood`):**
   - **HRSID Calibration ECE:** `0.1890` (Raw YOLO) → `0.0637` (Cal YOLO) → **`0.0248`** (`D_v2_full_with_ood`)
   - **HRSID Brier Score:** `0.0901` (Cal YOLO) → **`0.0839`** (`D_v2_full_with_ood`; `C_v2`: `0.0857`, 95% scene-clustered bootstrap CI `[-0.0069, -0.0019]`)
   - **HRSID Error AUPRC:** `0.4775` (Cal YOLO) → **`0.5267`** (`C_v2_cons_plus_geom`)
   - **SSDD Calibration ECE:** `0.1285` (Raw YOLO) → `0.0373` (Cal YOLO) → **`0.0269`** (`C_v2_cons_plus_geom`)
   - **Severe darkening error recall:** fixed from `20.0%` (v1) → **`84.78%`** (v2)
   - **Background false-alarm flagging:** `72.58%` (YOLO) → **`82.26%`** (`LogReg_v2`) / **`75.81%`** (`B_v2`)
2. **Upgraded OOD Detection (YOLOv8n SPPF Embedding Cosine-kNN vs Isolation Forest):**
   - HRSID external: `0.00%` → **`52.42%`**
   - Pure background (400 imgs): `0.00%` → **`60.75%`**
   - Severe darkening: `0.00%` → **`46.55%`**
   - Severe blur: `0.43%` → **`55.60%`**
   - SSDD in-domain test FPR: **`6.03%`**
3. **Measured Latency (RTX 3050 Laptop GPU):**
   - 1× YOLOv8n: **`26.37 ms/img`** | 4-view + 4× YOLO: **`69.37 ms/img`** | SHAP: **`0.61 ms/img`** | Total: **`110.67 ms/img`** (`32.41 MB` peak GPU VRAM)

## Directory Overview
- `src/` — Original v1 pipeline scripts + `enhanced_v2_pipeline.py` (non-destructive upgrade)
- `dashboard/app.py` — Streamlit demonstration dashboard
- `models/` — Trained v1 checkpoints (`baseline_yolov8n.pt`, `isolation_forest.pkl`, `reliability_model.pkl`, `confidence_calibrator.pkl`, `ablation_models.pkl`)
- `results/` — Original v1 tables, reports, SHAP plots, and `fig01`–`fig10`
- `results/enhanced_v2/` — Enhanced v2 models, cached features, OOD/latency/bootstrap CSVs, and 300 DPI PNG + PDF figures
- `journal/` — IEEE-style LaTeX manuscript (`manuscript.tex`) and `references.bib` populated with verified real results

## Running Locally
```powershell
# Launch Streamlit dashboard (using the CUDA-enabled .venv)
& ".\.venv\Scripts\streamlit.exe" run dashboard\app.py

# Re-run enhanced v2 evaluation & figure generation (uses cached features)
& ".\.venv\Scripts\python.exe" src\enhanced_v2_pipeline.py
```
See `results/requirements_frozen.txt` for exact pinned library versions.

*(Note: `.venv-1`, `.venv-2`, and `results/training/baseline_full2` are redundant copies and can safely be deleted if you want to reclaim disk space.)*

## Q1 Upgrade Benchmark (`results/q1_upgrade/` — Dual-Architecture Proof)
- **Second detector (`YOLO11n`):** SSDD test **`mAP50 = 0.9827`, `mAP50-95 = 0.7179`**; HRSID zero-shot **`mAP50 = 0.7036`, `mAP50-95 = 0.4722`**
- **7-view benchmark (5 seeds, mean ± std + 5,000-sample paired scene-clustered bootstrap):** compares `Raw YOLO`, `Calibrated YOLO`, `MetaDetect (1-view)`, `Geometric TTA (4-view)`, `Enhancement (4-view, ours)`, `Hybrid (7-view)`, and `Full + OOD` across **both `YOLOv8n` and `YOLO11n`**
- **Key finding:** Enhancement 4-view achieves lowest cross-domain **ECE** (`0.0117` on YOLO11n HRSID vs `0.2011` Raw / `0.0491` Cal / `0.0203` TTA) and beats Calibrated YOLO significantly on Brier & AUROC/AUPRC; Geometric TTA leads cross-domain ranking (`AUROC 0.9043` / `0.8922`); **SPPF Embedding Cosine-kNN OOD** hits **`0.9663` AUROC** on 400 ship-free background images and **`0.8851` AUROC** on external HRSID (`0.8202` Hybrid OOD on YOLOv8n)
- **Clean single-thread latency (`n_jobs=1` RF):** YOLOv8n 4-view total **`65.34 ms/img` (`15.3 FPS`)**, SHAP **`0.56 ms`**, VRAM **`64.45 MB`**
- **Manuscript (`journal/`):** IEEE-format LaTeX manuscript (`manuscript.tex`) with **26 verified references** (`references.bib`, sourced from `Citation for phase 2.docx`)
