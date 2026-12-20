# Complete Step-by-Step Guide: Reliability-Aware Ship Detection in SAR Imagery with Explainable Warnings

**Project Title (University):** Reliability-Aware Ship Detection in SAR Imagery with Explainable Warnings  
**Proposed Journal Paper Title:** Enhancement-Aware Reliability Estimation for SAR Ship Detection Using Prediction Consistency and Explainable Machine Learning  
**Team Members:** Dharaneesh & Ankith  
**Start Date:** 20 December 2026  
**Project Demonstration:** 9 January 2027  
**Target Manuscript Completion:** 10 January 2027  
**Total Duration:** 22 Days

> **Honesty & Scientific Integrity Rule:** This repository contains verified code, unit tests, reproducible scripts, and templates. No model has been trained on real SAR data yet, and no experimental accuracy values are fabricated. Every unmeasured metric stays `TBD` until produced by genuine runs.

---

## Table of Contents
1. [Problem Statement — What We Are Building & Why](#1-problem-statement--what-we-are-building--why)
2. [Our Research Novelty (Enhancement-Aware Consistency)](#2-our-research-novelty-enhancement-aware-consistency)
3. [System Architecture](#3-system-architecture)
4. [Datasets We Will Use](#4-datasets-we-will-use)
5. [Hardware & Software Setup (From Scratch)](#5-hardware--software-setup-from-scratch)
6. [Step-by-Step Implementation Pipeline](#6-step-by-step-implementation-pipeline)
   - [Step 1: Verify Environment](#step-1-verify-environment)
   - [Step 2: Download & Inspect Datasets](#step-2-download--inspect-datasets)
   - [Step 3: Convert, Validate, Deduplicate & Split Datasets](#step-3-convert-validate-deduplicate--split-datasets)
   - [Step 4: Train Baseline YOLOv8n Detector](#step-4-train-baseline-yolov8n-detector)
   - [Step 5: Generate 4 Enhanced SAR Views & Quality Indicators](#step-5-generate-4-enhanced-sar-views--quality-indicators)
   - [Step 6: Unfamiliar-Condition Detection (Isolation Forest)](#step-6-unfamiliar-condition-detection-isolation-forest)
   - [Step 7: Four-Version Detection Consistency Assessment](#step-7-four-version-detection-consistency-assessment)
   - [Step 8: Build Reliability Labels & Train Random Forest (M1–M6)](#step-8-build-reliability-labels--train-random-forest-m1m6)
   - [Step 9: Probability Calibration & Threshold Selection](#step-9-probability-calibration--threshold-selection)
   - [Step 10: Explainable Warnings (SHAP TreeExplainer)](#step-10-explainable-warnings-shap-treeexplainer)
   - [Step 11: Run All Publication Experiments](#step-11-run-all-publication-experiments)
   - [Step 12: Generate 300 DPI Journal Figures](#step-12-generate-300-dpi-journal-figures)
   - [Step 13: Launch the Streamlit Demo Dashboard](#step-13-launch-the-streamlit-demo-dashboard)
7. [Journal Experiments & Evaluation Metrics](#7-journal-experiments--evaluation-metrics)
8. [File-by-File Codebase Map](#8-file-by-file-codebase-map)
9. [Day-by-Day Schedule (20 Dec 2026 – 10 Jan 2027)](#9-day-by-day-schedule-20-dec-2026--10-jan-2027)
10. [Team Work Distribution](#10-team-work-distribution)
11. [Journal Paper Writing Plan & Target Journals](#11-journal-paper-writing-plan--target-journals)
12. [Common Mistakes We Actively Prevent](#12-common-mistakes-we-actively-prevent)
13. [Testing & Reproducibility Checklist](#13-testing--reproducibility-checklist)

---

## 1. Problem Statement — What We Are Building & Why

Synthetic Aperture Radar (SAR) satellites capture maritime images day and night through clouds and storms. However, SAR images contain **speckle noise, sea/land clutter, and varying imaging conditions**. Standard deep-learning ship detectors (such as YOLOv8) can output **high-confidence false positives** (for example, predicting a ship with 94% confidence on coastal clutter or an empty sea image).

Our system performs **five core functions** plus **one testable research extension**:
1. Detect ships in SAR satellite images using **YOLOv8n**.
2. Create enhanced image views using **Lee Filter**, **CLAHE**, and **Lee + CLAHE**.
3. Detect unfamiliar image conditions using **Isolation Forest**.
4. Estimate how trustworthy each individual ship detection is using a **calibrated Random Forest classifier**.
5. Generate human-understandable warnings using **SHAP TreeExplainer** inside a **Streamlit dashboard**.
6. **Research Extension:** Measure **detection consistency across the 4 image versions** to check whether unstable detections are more likely to be incorrect.

---

## 2. Our Research Novelty (Enhancement-Aware Consistency)

### Research Question
> *Can detection consistency across different SAR image enhancement techniques improve the identification of incorrect ship detections compared with conventional confidence-based assessment?*

### How It Works
For every SAR input image, we create four **spatially aligned** versions (exact same height & width):

| Version Key | Processing Technique | Purpose |
|---|---|---|
| `original` | No enhancement | Primary detection reference |
| `lee` | Lee Filter (`5 × 5` window) | Adaptive speckle-smoothing view |
| `clahe` | CLAHE (`clipLimit=2.0`, `8×8` tiles) | Local contrast enhancement view |
| `lee_clahe` | Lee Filter → CLAHE | Combined despeckling + contrast view |

We run the **same frozen YOLOv8n model** with identical inference settings on all four versions, then match boxes **one-to-one** using the Hungarian algorithm (`IoU ≥ 0.50`).

### Illustrative Intuition (Hypothetical Example — Not Experimental Results)

| Parameter | Ship A (Stable) | Ship B (Unstable) |
|---|---|---|
| Original confidence | 95% | 96% |
| Lee Filter confidence | 94% | 45% |
| CLAHE confidence | 96% | 38% |
| Lee + CLAHE confidence | 93% | Undetected |
| Persistence ($P$) | 100% (4/4) | 75% (3/4) |
| Consistency | High | Low |
| Recommended Action | Lower review priority | Human verification |

### Key Equations
$$\mathrm{IoU}(A, B) = \frac{\mathrm{Area}(A \cap B)}{\mathrm{Area}(A \cup B)}, \qquad P = \frac{\text{Number of versions detecting the ship}}{4}$$

### Honest Scientific Positioning
Prior studies already cover parts of this pipeline:
- **MetaDetect** (Schubert et al., 2020) — post-hoc correctness estimation for object detection.
- **YOSDet** (2026) — localization quality & confidence calibration for SAR ship detection.
- **Chen et al.** (2025) — integrated SAR despeckling and ship detection.
- **Huseljic et al.** (2025) — systematic evaluation of uncertainty calibration under distribution shift.

Therefore, we do **not** claim "YOLO + Random Forest + SHAP" is novel by itself. Our testable hypothesis is specifically whether **enhancement-aware multi-view consistency** improves error detection, calibration, and selective prediction over confidence alone. Note that consistent detections can *still* be false positives (e.g., bright coastal structures).

---

## 3. System Architecture

```
                     SAR INPUT IMAGE
                            │
                Image Quality Assessment
         (mean, std, RMS contrast, entropy,
       local CV, Laplacian variance, grad mag)
                            │
      ┌───────────┬─────────┴─────────┬───────────┐
      │           │                   │           │
   Original   Lee Filter           CLAHE     Lee + CLAHE
      │        (5×5)            (clip=2.0)        │
      └───────────┴─────────┬─────────┴───────────┘
                            │
                 Trained YOLOv8n Model
             (identical inference settings)
                            │
              One-to-One IoU Matching (≥ 0.5)
                            │
          Enhancement Consistency Features
       (persistence, conf_std, mean_iou, shift,
       area change, missing & enh-only counts)
                            │
           ┌────────────────┴────────────────┐
           │                                 │
   Image Quality Features             Isolation Forest
    (contrast, entropy,            (trained on familiar
   local CV, sharpness)            detector_train only)
           │                                 │
           └────────────────┬────────────────┘
                            │
               Random Forest Classifier
                            │
               Post-hoc Calibration
           (fit on reliability_cal split)
                            │
                    Reliability Score
                            │
                    SHAP TreeExplainer
              (explains raw RF decision)
                            │
                  Explainable Warnings
                            │
                   Streamlit Dashboard
```

---

## 4. Datasets We Will Use

| Dataset | Images | Ships | Purpose | Format | Source |
|---|---|---|---|---|---|
| **SSDD** (Primary) | 1,160 | 2,456 | Training, validation, reliability, primary test | VOC XML / YOLO / COCO | [SSDD Paper](https://www.mdpi.com/2072-4292/13/18/3690) |
| **HRSID** (External) | 5,604 | 16,951 | External generalization test (**no retraining**) | COCO JSON | [HRSID GitHub](https://github.com/chaozhong2010/HRSID) |
| **HRSID Background** | 400 | 0 | Independent ship-free false-alarm test | Images only | [HRSID GitHub](https://github.com/chaozhong2010/HRSID) |

Place them locally inside:
- `datasets/SSDD/`
- `datasets/HRSID/`
- `datasets/background/`

*(Raw datasets are excluded from Git via `.gitignore` so the repository stays lightweight.)*

### Leakage-Safe Data Partition Strategy (SSDD)
- **Official SSDD test split:** Preserved untouched whenever detected.
- **Remaining development images:** Split by group/duplicate hash into:

| Split Name | % of Dev Data | Used For |
|---|---|---|
| `detector_train` | 70% | YOLOv8n training + **Isolation Forest fitting** |
| `detector_val` | 10% | YOLOv8n checkpoint selection / early stopping |
| `reliability_train` | 15% | Random Forest / LogReg reliability training |
| `reliability_cal` | 5% | Probability calibration & warning threshold selection |

**Zero-leakage rule:** `test`, `HRSID`, and `background` images are **never** used to train YOLO, fit Isolation Forest, train Random Forest, calibrate probabilities, or choose warning thresholds.

---

## 5. Hardware & Software Setup (From Scratch)

### Option A — Local Windows Laptop (Code, Tests, Preprocessing, Dashboard)
```powershell
# 1. Clone the repository
git clone https://github.com/DharaneeshLoganathan/Reliability-Aware-Ship-Detection-in-SAR-Imagery-with-Explainable-Warnings..git
cd Reliability-Aware-Ship-Detection-in-SAR-Imagery-with-Explainable-Warnings.

# 2. (Optional) Create virtual environment
python -m venv .venv
.venv\Scripts\activate

# 3. Install all dependencies
pip install -r requirements.txt

# 4. Run automated verification suite
pytest -v
# or with stdlib unittest:
python -m unittest discover -s tests -v
```

### Option B — Google Colab GPU (Recommended for Full 80-Epoch YOLOv8n Training)
1. Open `notebooks/02_yolo_training.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Mount Google Drive and copy/clone the repo & SSDD dataset.
4. Run the **2-epoch smoke test** first, then the **80-epoch training**.
5. Download `best.pt` and place it into `models/best.pt` locally (and back it up on Google Drive).

---

## 6. Step-by-Step Implementation Pipeline

### Step 1: Verify Environment
```powershell
python scripts/verify_environment.py
```
**Output:** Creates all folders and writes `results/metrics/environment_info.json` with Python, OS, GPU, and library versions.

### Step 2: Download & Inspect Datasets
After extracting SSDD, HRSID, and the 400 background images into `datasets/`:
```powershell
python scripts/inspect_datasets.py
```
**What it does:** Checks exact subfolders, extensions, XML/JSON/TXT counts, and sample filenames **without assuming a fixed folder layout**. Saves `results/metrics/dataset_inspection.json`.

### Step 3: Convert, Validate, Deduplicate & Split Datasets
```powershell
python scripts/prepare_datasets.py --config config.yaml
```
**What it does:**
1. Converts Pascal VOC XML or COCO JSON annotations into YOLO format (`0 x_center y_center width height`).
2. Checks for corrupt images, invalid/out-of-range boxes, empty labels, exact MD5 duplicates, and perceptual `dHash` near-duplicates (both within SSDD and across SSDD vs HRSID).
3. Preserves the official SSDD test split and groups duplicates together during splitting (`70/10/15/5`).
4. Creates `datasets/data.yaml`, `results/tables/ssdd_inventory.csv`, `datasets/processed/dataset_manifest.json`, and a 20-image ground-truth verification montage at `results/graphs/ssdd_sample_20_annotations.png`.

### Step 4: Train Baseline YOLOv8n Detector
```powershell
# Quick 2-epoch smoke test first:
python scripts/train_yolo.py --config config.yaml --epochs 2 --name smoke_test

# Full training (best run on Google Colab GPU or CUDA PyTorch):
python scripts/train_yolo.py --config config.yaml --name sar_baseline
```
**Starting hyperparameters (`config.yaml`):** `yolov8n.pt`, 80 epochs, `imgsz=640`, `batch=8`, `AdamW`, `patience=15`, `seed=42`.  
**Output:** Copies best checkpoint to `models/best.pt` and saves timing/metadata in `results/metrics/yolo_train_sar_baseline.json`.

### Step 5: Generate 4 Enhanced SAR Views & Quality Indicators
Handled automatically inside `scripts/extract_features_and_consistency.py` (or visualized via `notebooks/03_image_enhancement.ipynb`).
- **Enhancements (`src/lee_filter.py`):** Original, Lee Filter (`5×5`), CLAHE (`clipLimit=2.0`), Lee + CLAHE.
- **Note on image representation:** SSDD/HRSID images are typically 8-bit normalized grayscale display images rather than calibrated linear radar power ($\sigma^0$). Our quality stats (mean, std, RMS contrast, entropy, local CV, Laplacian variance, gradient magnitude) are documented as *image quality indicators*, not direct physical speckle measurements.

### Step 6: Unfamiliar-Condition Detection (Isolation Forest)
Fitted **strictly on `detector_train` image quality features** using `StandardScaler` + `IsolationForest(n_estimators=200, contamination="auto", random_state=42)`. Saved to `models/isolation_forest.pkl`. Higher score = more unusual characteristics (does *not* automatically mean a detection is wrong).

### Step 7: Four-Version Detection Consistency Assessment
Runs the frozen YOLOv8n model on all 4 aligned image versions with identical settings and caches predictions in `results/predictions/<split>/preds_<version>.json`. Matches boxes one-to-one (`IoU ≥ 0.50`) and computes:
- `persistence` (fraction of 4 versions detecting the ship)
- `conf_mean`, `conf_std`, `conf_max_diff` (missing view counted as `0.0`)
- `mean_iou` (averaged over 3 enhanced views; `0.0` when missing) & `mean_iou_matched`
- `box_displacement` (normalized center shift by image diagonal)
- `relative_box_area_change`
- `missing_count` & `enhancement_only_count` (enhancement-only boxes stored separately in `enhancement_only_detections.json`)

### Step 8: Build Reliability Labels & Train Random Forest (M1–M6)
```powershell
python scripts/extract_features_and_consistency.py --config config.yaml
python scripts/train_reliability.py --config config.yaml
```
- **Labeling rule (GT used ONLY as target, never as inference feature):**
  - Matched real ship (`IoU ≥ 0.50`, 1-to-1) → `1` (Correct)
  - Unmatched or duplicate prediction → `0` (Incorrect)
  - Detection on verified ship-free image → `0` (Incorrect)
- **Feature schema guard:** `src/reliability.py` throws an error if `gt_iou`, `correctness_label`, or `matched_gt_idx` ever enter the feature list.
- **Models trained:** `M3_quality`, `M4_quality_iforest`, `M5_quality_consistency`, `M6_full` (Random Forest), plus `LogReg_M6` baseline.

### Step 9: Probability Calibration & Threshold Selection
Performed **strictly on `reliability_cal`**:
- Compares uncalibrated, sigmoid (Platt), and isotonic calibration using **Brier score** and **ECE**.
- Saves `models/calibrator.pkl` and per-model calibrators for fair ablation comparison.
- Selects warning thresholds (`high_reliability`, `medium_reliability`) and saves `models/thresholds.json`.

### Step 10: Explainable Warnings (SHAP TreeExplainer)
`src/explainability.py` computes SHAP values for the positive (correct=1) class of the Random Forest model, exports global importance bar & beeswarm plots, and formats readable warnings explaining the top negative contributors. Always includes an explicit note that **SHAP explains the raw Random Forest output before post-hoc calibration**, and describes model behavior rather than physical error root cause.

### Step 11: Run All Publication Experiments
```powershell
python scripts/run_experiments.py --config config.yaml
```
Produces CSV/JSON result tables for:
- `exp2_enhancement_comparison.csv` (Original vs Lee vs CLAHE vs Lee+CLAHE)
- `exp3_reliability_ablation.csv` & `exp3_test_scores.csv` (`M1`–`M6` + `LogReg_M6` + 95% image-level bootstrap CIs)
- `exp5_hrsid_external.csv` (HRSID external generalization without retraining)
- `exp6_background_false_alarms.csv` (400 ship-free HRSID background images)

### Step 12: Generate 300 DPI Journal Figures
```powershell
python scripts/generate_figures.py --config config.yaml
```
Exports **300 DPI PNG + vector PDF** figures to `results/graphs/`:
- `roc_pr_comparison.{png,pdf}`
- `reliability_calibration.{png,pdf}`
- `risk_coverage.{png,pdf}`
- `ablation_comparison.{png,pdf}`
- Plus `shap_m6_cal_importance.{png,pdf}` and `shap_m6_cal_beeswarm.png` from Step 8.

### Step 13: Launch the Streamlit Demo Dashboard
```powershell
streamlit run app.py
```
Supports SAR image upload, 4-view comparison, quality & unfamiliarity indicators, color-coded ship detections, consistency table, SHAP warning cards, zero-detection honesty notice, and downloadable CSV report.

---

## 7. Journal Experiments & Evaluation Metrics

| Exp | Description | Key Metrics |
|---|---|---|
| E1 | YOLOv8n baseline on SSDD | Precision, Recall, F1, mAP50, mAP50–95, ms/img |
| E2 | Enhancement views (Original / Lee / CLAHE / Lee+CLAHE) | mAP50, Recall, Precision, FP |
| E3 | Reliability ablation (`M1`–`M6` + LogReg) | AUROC (+95% CI), Error AUPRC, Brier, ECE, AURC |
| E4 | Controlled synthetic degradations (speckle, blur, contrast, res) | Robustness across low/med/high levels |
| E5 | External HRSID evaluation (no retraining) | Detection + reliability generalization |
| E6 | 400 ship-free HRSID background images | Total FP, Flagged FP, High-conf FP, Remaining FP |
| E7 | Computational overhead (4 passes + RF + SHAP) | ms/img, Peak GPU VRAM |

---

## 8. File-by-File Codebase Map

| Path | Responsibility |
|---|---|
| `config.yaml` | Single source of truth for paths, splits, hyperparameters, and feature schemas |
| `src/utils.py` | Config loader, deterministic seeding, logger, hardware info, JSON I/O |
| `src/preprocessing.py` | Inspection, VOC/COCO→YOLO conversion, duplicate hashing, group-safe splitting |
| `src/lee_filter.py` | Lee Filter (`5×5`), CLAHE, Lee+CLAHE, 4-version generator |
| `src/quality.py` | 7 scalar image quality & texture indicators |
| `src/detector.py` | YOLOv8n training, cached inference, latency & GPU memory profiling |
| `src/matching.py` | IoU matrix & Hungarian one-to-one matching |
| `src/consistency.py` | 4-version consistency feature extraction & enhancement-only tracking |
| `src/anomaly.py` | `StandardScaler` + Isolation Forest wrapper |
| `src/reliability.py` | Dataset builder, leakage guard, RF & LogReg models, `GroupKFold` CV |
| `src/calibration.py` | Sigmoid/isotonic calibration, Brier, ECE, threshold selection |
| `src/explainability.py` | SHAP `TreeExplainer`, plots, faithful warning formatter |
| `src/degradation.py` | Synthetic speckle, Gaussian blur, contrast, resolution degradations |
| `src/evaluation.py` | Metrics, risk-coverage/AURC, bootstrap CIs, 300 DPI PNG+PDF figures |
| `app.py` | Streamlit interactive demonstration dashboard |
| `scripts/*.py` | 8 end-to-end reproducible CLI stage scripts |
| `notebooks/01–08*.ipynb` | Google Colab & local interactive notebooks |
| `paper/manuscript.tex` | IEEE-style LaTeX manuscript template (`TBD` for unmeasured results) |
| `paper/references.bib` | Foundational + survey references (with verification flags) |
| `tests/test_pipeline.py` | 16 automated unit & integration smoke tests |

---

## 9. Day-by-Day Schedule (20 Dec 2026 – 10 Jan 2027)

| Date | Implementation Task | Parallel Paper Writing |
|---|---|---|
| Dec 20 | Repo setup, protocol, dataset verification | Outline created |
| Dec 21 | Organize SSDD, HRSID, 400 background images | — |
| Dec 22 | Convert annotations, dedup, freeze splits | Introduction & research problem |
| Dec 23 | Configure Colab GPU & 2-epoch smoke test | — |
| Dec 24 | Full 80-epoch YOLOv8n baseline training (`best.pt`) | Related work |
| Dec 25 | Evaluate baseline & cache dev predictions | — |
| Dec 26 | Verify Lee Filter & CLAHE outputs | — |
| Dec 27 | Extract quality features CSV | — |
| Dec 28 | Fit Isolation Forest on `detector_train` | Dataset & preprocessing |
| Dec 29 | Run 4-version YOLOv8n inference | — |
| Dec 30 | Run IoU matching & extract consistency features | — |
| Dec 31 | Build labeled reliability dataset | Proposed methodology |
| Jan 1 | Train Random Forest (`M3`–`M6`) & LogReg | — |
| Jan 2 | Calibrate probabilities & select thresholds | — |
| Jan 3 | Generate SHAP plots & warnings | Reliability & explainability |
| Jan 4 | Finalize & test Streamlit dashboard | — |
| Jan 5 | Freeze pipeline & run final SSDD ablations | Experimental setup |
| Jan 6 | Run HRSID, background & degradation tests | — |
| Jan 7 | Generate 300 DPI figures & bootstrap CIs | Results & discussion |
| Jan 8 | Complete draft, PPT, demo rehearsal, logbook | Abstract & conclusion |
| Jan 9 | **Project demonstration & supervisor review** | Incorporate feedback |
| Jan 10 | **Final manuscript verification & submission package** | Final formatting |

---

## 10. Team Work Distribution

| Dharaneesh | Ankith |
|---|---|
| Dataset preparation & split freezing | Literature comparison & novelty verification |
| YOLOv8n training & evaluation | Image enhancement (Lee, CLAHE, combined) |
| Detection consistency assessment | Image quality assessment |
| Random Forest training & calibration | Isolation Forest unfamiliarity scoring |
| Model integration & experimental analysis | SHAP explanations & Streamlit dashboard |
| Methodology writing | Introduction, related work & graphs |

*Both members participate in final testing, verification of every reported number, and manuscript proofreading.*

---

## 11. Journal Paper Writing Plan & Target Journals

Candidate journals (verify current Scopus indexing, quartiles, page limits, and APCs before submission):
- **IEEE Geoscience and Remote Sensing Letters (GRSL)** — concise 5-page letters (strong target if consistency gains are convincing)
- **IEEE JSTARS** — applied remote sensing
- **Remote Sensing (MDPI)** — SAR ship detection
- **Ocean Engineering (Elsevier)** — maritime engineering
- **Journal of Applied Remote Sensing (SPIE)** — applied SAR research

---

## 12. Common Mistakes We Actively Prevent
1. **No data leakage:** Final test, HRSID, and background images never influence training, scaling, calibration, or thresholds.
2. **No fabricated numbers:** Missing models produce honest warnings in the dashboard; unmeasured metrics stay `TBD` in logs and LaTeX.
3. **No false certainty on zero detections:** An empty prediction list never implies a ship-free image; FN/missed ships are tracked separately.
4. **No confusion between raw vs calibrated scores:** SHAP explains the raw RF output; calibration shifts are documented explicitly.
5. **No overclaiming image stats or synthetic noise:** Quality indicators and synthetic degradations are clearly distinguished from physical radar measurements.

---

## 13. Testing & Reproducibility Checklist
- [x] Project directory scaffolded and configured (`config.yaml`)
- [x] All 13 `src/` modules implemented and syntax-checked
- [x] All 8 CLI scripts & 8 Colab/Jupyter notebooks created
- [x] 16/16 unit & pipeline smoke tests passing (`tests/test_pipeline.py`)
- [x] Streamlit dashboard built with honest missing-artifact guards
- [x] IEEE LaTeX manuscript template & BibTeX created
- [ ] Authentic SSDD, HRSID, and 400 background images added locally
- [ ] 2-epoch YOLOv8n smoke test completed on authentic SSDD data
- [ ] Full 80-epoch YOLOv8n training completed & `models/best.pt` saved
- [ ] Reliability models, calibrators, thresholds & SHAP plots generated
- [ ] All Experiments (`E1`–`E7`) completed with genuine numbers & 95% CIs
- [ ] Final manuscript references verified and `TBD` entries replaced with real results
