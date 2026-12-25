# Reliability-Aware Ship Detection in SAR Imagery with Explainable Warnings

An undergraduate ECE research prototype for detecting ships in synthetic aperture radar (SAR) imagery and estimating the correctness of individual detected bounding boxes. It provides data-driven review warnings and local explanations; it is **not** a certified maritime safety system.

## Repository status

The newer experiment implementation, trained V1 models and original generated evaluation reports are included. The earlier modular scaffold and its guide are retained for reference. The primary reproducibility workflow is the set of scripts under `src/` listed below.

- [Original evaluation reports](results/final_evaluation/)
- [Journal figures, tables and statistical report](results/journal_analysis/)
- [Model artifacts](models/)
- [V1 dashboard](dashboard/app.py)
- [V2 dashboard prototype](dashboard/app_v2.py) (requires additional V2 artifacts that were not included in the supplied archive)

## Research objective

Conventional object detectors provide confidence scores but do not necessarily provide well-calibrated probabilities of correctness. This project investigates whether the agreement of predictions across SAR image-processing variants, image-quality features and anomaly scores can supplement YOLO confidence, especially under dataset shift and image degradation.

## Method

1. Prepare official SSDD horizontal bounding-box annotations in YOLO format. Use SHA-256 to keep identical files from crossing split boundaries.
2. Fine-tune a pretrained YOLOv8n model on the SSDD detector-training partition.
3. Generate the original, Lee-style filtered, CLAHE and combined views of each rendered SAR image. The development-set adaptive enhancement rule retained the original image for detection; enhanced views are used to measure prediction consistency.
4. Compute confidence, detection persistence, matched-box IoU, confidence variation and four image-quality indicators.
5. Fit Isolation Forest on unique detector-training images to score unusual image characteristics.
6. Fit Random Forest on a separate reliability-development partition. Label a prediction as correct only if it has a one-to-one ground-truth match at IoU >= 0.5; calibrate its probability on a separate calibration partition.
7. Generate a review warning when the calibrated RF score is at or below the frozen threshold (approximately 0.4863), or the image anomaly score exceeds the frozen Isolation Forest threshold (approximately 0.648875).
8. Explain the RF probability before calibration using SHAP and display results in a Streamlit dashboard.

The methodological contribution under investigation is enhancement-view consistency for post-detection reliability and review support. The component algorithms themselves are established methods; this is not a claim of first-ever uncertainty estimation for SAR detection.

## Data

Download datasets separately from their official sources. Raw datasets and processed image/label copies are not included in this repository.

- [Official SSDD](https://github.com/TianwenZhang0825/Official-SSDD) — use the BBox_SSDD COCO-style data.
- [HRSID](https://github.com/chaozhong2010/HRSID) — JPG dataset and official pure-background archive.
- SSDD description: [DOI 10.3390/rs13183690](https://doi.org/10.3390/rs13183690).
- HRSID description: [DOI 10.1109/ACCESS.2020.3005861](https://doi.org/10.1109/ACCESS.2020.3005861).

The prepared SSDD data had 1,148 images after excluding 12 training images with exact test overlap. The official 232-image test partition was retained.

| SSDD partition | Images | Ship annotations |
|---|---:|---:|
| Detector training | 641 | 1,365 |
| Detector validation | 91 | 213 |
| Reliability training | 115 | 254 |
| Reliability calibration | 69 | 163 |
| Independent test | 232 | 546 |

Exact duplicate files within development sets were kept in the same partition; reliability and anomaly-model feature extraction used unique files. HRSID external testing used 1,961 images (5,916 annotations), after excluding one exact duplicate. No exact-file overlap with SSDD was found. Exact hashing does not eliminate all near-duplicate or overlapping source scenes.

## Experimental results (as of 25 December 2026)

### Detection

| Dataset | Images | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|
| SSDD | 232 | 93.99% | 92.67% | 97.58% | 68.58% |
| HRSID external | 1,961 | 83.74% | 57.59% | 68.98% | 45.28% |

These are the standard detector validation metrics. At the fixed 0.25 confidence cutoff and IoU >= 0.5 used for review experiments, SSDD had 525 true positives, 106 false positives and 21 missed annotations; HRSID had 3,417 true positives, 531 false positives and 2,499 missed annotations.

### Reliability probability estimation

| Method | SSDD Brier score | HRSID Brier score |
|---|---:|---:|
| Raw YOLO confidence | 0.09026 | 0.11894 |
| Calibrated YOLO | 0.07146 | 0.09492 |
| Random Forest | 0.07297 | **0.08161** |
| Calibrated Random Forest | **0.07070** | 0.08479 |

Lower Brier score is better. Paired bootstrap results are available in [statistical_report.json](results/journal_analysis/statistical_report.json).

### Frozen review policies

| Dataset | Method | Error recall | False warning rate | Coverage |
|---|---|---:|---:|---:|
| SSDD | Calibrated YOLO | 59.43% | 4.00% | 86.69% |
| SSDD | RF + anomaly | 73.58% | 7.43% | 81.46% |
| HRSID | Calibrated YOLO | 71.37% | 10.48% | 81.33% |
| HRSID | RF + anomaly | 61.96% | 8.28% | 84.50% |

On SSDD, the proposed review policy flagged 78 out of 106 erroneous detections, versus 63 for conventional YOLO at its frozen review threshold. The increased error recall came with additional correct-detection warnings. On HRSID the proposed policy flagged fewer errors. Review warnings do not remove the underlying detections or recover missed ships.

### Paired statistical uncertainty analysis

The supplied statistical report uses 5,000 valid bootstrap samples, with 232 SSDD groups and 136 HRSID groups. Differences are proposed RF + anomaly minus calibrated YOLO.

| Dataset | Metric | Difference | Reported CI |
|---|---|---:|---:|
| SSDD | Brier score | −0.000756 | [−0.009408, 0.007608] |
| SSDD | Error recall | +0.141509 | [+0.026307, +0.250000] |
| SSDD | False warning rate | +0.034286 | [+0.005328, +0.068819] |
| HRSID | Brier score | −0.010129 | [−0.013957, −0.006413] |
| HRSID | Error recall | −0.094162 | [−0.154996, −0.036207] |
| HRSID | False warning rate | −0.021949 | [−0.032913, −0.010802] |

The SSDD Brier-score interval includes zero. The reported cross-dataset results indicate a reliability-scoring benefit but a trade-off in warning sensitivity. These are the supplied experiment outputs; independent reproduction and review for the journal are still required.

### Other experiments

* Four controlled Random Forest feature-group ablations: confidence alone; + consistency; + quality; + anomaly.
* 400 ship-free background images: 62 false detections on 51 images. Conventional YOLO flagged 30 errors; the proposed policy flagged 28.
* Seven SSDD image conditions (original and two severities each of darkening, blur, and multiplicative noise): severe noise reduced detection recall to 26.19%, with 43.53% of images flagged by the anomaly detector.
* The anomaly detector flagged no HRSID external or background images despite cross-dataset performance degradation. Under darkening and blur it was also insensitive. This is a limitation, not a successful universal out-of-distribution detector.
* SHAP local and global explanations were generated for 183 calibration detections. SHAP explains model behavior before probability calibration, not physical causes.
* A Streamlit prototype integrates the frozen models and a calibration-selected review policy. Local execution and final demonstration should be verified.

## Repository layout

```text
src/                  Python dataset preparation, model training and evaluations
dashboard/            Streamlit demonstration
models/               Trained checkpoints and scikit-learn artifacts, if shared
results/              Selected experiment reports, tables and figures
results/dataset_metadata/   Dataset split manifests and duplicate audit reports
```

## Setup

The experiments were conducted using Windows, Python 3.12.1, PyTorch 2.8.0 with CUDA 12.8, Ultralytics 8.3.203 and an NVIDIA RTX 3050 Laptop GPU (4 GB VRAM).

In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

See the frozen environment report in results/ if available. Install a compatible GPU driver. The current inference pipeline expects CUDA device 0.

With trained artifacts available, start the dashboard:

```powershell
python -m streamlit run dashboard/app.py
```

Open http://localhost:8501. Upload an 8-bit rendered SAR JPG or PNG. The dashboard displays bounding boxes, confidence, consistency, reliability and review reasons. A no-warning label does not guarantee correctness or the absence of missed ships.

## Reproduce the experiments

Extract the official dataset archives into the directory layout referenced by the scripts in src/. The detector training and reliability development stages must precede test evaluation.

```powershell
python src/prepare_dataset.py
python src/train_full_baseline.py
python src/image_enhancement.py
python src/detection_consistency.py
python src/adaptive_enhancement.py
python src/unfamiliar_detection.py
python src/train_reliability.py
python src/explain_reliability.py
python src/freeze_review_policy.py
python src/train_ablation.py
python src/evaluate_ssdd.py
python src/prepare_hrsid_test.py
python src/evaluate_hrsid.py
python src/evaluate_background.py
python src/evaluate_degradation.py
python src/generate_journal_results.py
python src/statistical_analysis.py
```

The statistical-analysis stage has produced the report, tables, and figures in results/journal_analysis/. Confirm these through an independent reproduction before making inferential claims. Some scripts require fresh output directories. Never tune frozen methods on the reported independent test data.

## Status

- Completed: dataset preparation, trained detector, reliability modules, SHAP, frozen review policy, independent SSDD/HRSID and background experiments, ablations, degradation experiments, and publication-oriented figures and tables.
- To verify/complete: dashboard demonstration, independent reproduction of statistical uncertainty analysis, related-work verification and journal manuscript. The V2 dashboard requires missing V2 model artifacts.

## Limitations and responsible use

This is a research prototype. Reliability estimates are conditional on detected objects, not on all ships in a scene. The model can miss ships and give high reliability estimates to false detections. The rendered-image Lee-style implementation is an approximation, not a calibrated raw-SAR despeckling model. The current anomaly model does not reliably recognize domain shifts. The proposed approach is not universally superior to a calibrated confidence baseline.

## Authorship, data and licensing

Student project by Dharaneesh Loganathan and Ankith. Public release of code, weights, dataset-derived artifacts and manuscript material should comply with dataset terms, Ultralytics and third-party software licenses, and university/supervisor requirements. No new software or dataset license is asserted here; add an appropriate license only after verifying rights.
