# Research Protocol — December 20, 2026

## Title
- **University Project Title:** Reliability-Aware Ship Detection in SAR Imagery with Explainable Warnings
- **Proposed Journal Manuscript Title:** Enhancement-Aware Reliability Estimation for SAR Ship Detection Using Prediction Consistency and Explainable Machine Learning

## Team
- **Dharaneesh:** Dataset preparation, YOLOv8 training, detection evaluation, detection consistency, Random Forest training, model integration, experimental analysis, methodology writing
- **Ankith:** Literature comparison & novelty verification, image enhancement, image quality assessment, Isolation Forest, SHAP explanations, Streamlit dashboard, graphs & documentation, introduction & related work

## Core Research Question (Frozen Hypothesis)
> Can detection consistency across different SAR image enhancement techniques (`original`, `Lee Filter`, `CLAHE`, `Lee Filter + CLAHE`) improve the identification of incorrect ship detections compared with conventional confidence-based assessment?

## Key Experimental Controls & Integrity Rules
1. **Official test split integrity:** Preserve the official SSDD test partition wherever available. Never use SSDD test, HRSID external, or the 400 HRSID ship-free background images for YOLO training, Isolation Forest fitting, Random Forest training, probability calibration, or warning-threshold selection.
2. **Primary detection input:** The original SAR image remains the primary detection reference. Enhanced versions supply consistency evidence.
3. **Enhancement-only detections:** Recorded explicitly per image and evaluated separately from the original-image reliability model.
4. **No leakage across augmented/enhanced views:** Group all four enhanced versions strictly by parent `image_id` (and source scene where metadata allows).
5. **No manual reliability weights:** Feature contributions are learned by Random Forest / Logistic Regression from validated development-split detections.
6. **Honest calibration & XAI:** Probability calibration is fit strictly on the held-out calibration split (`5%` of development data). SHAP explains the raw Random Forest output; any post-calibration shift is documented explicitly.
7. **Missed ships evaluated separately:** Box-level reliability estimation cannot recover ships that YOLOv8 misses completely; recall and false negatives are always reported separately.
8. **Synthetic vs physical SAR distinction:** Artificial degradations (speckle, blur, contrast, downsampling) are explicitly labeled as synthetic. Image statistics (mean, std, RMS contrast, entropy, local CV, Laplacian variance) are documented as image quality indicators rather than true physical radar noise levels.
9. **Prior work positioning:** Compare directly against MetaDetect (Schubert et al., 2020), test-time augmentation, YOSDet (2026), Huseljic et al. (2025) uncertainty calibration, and Chen et al. (2025) integrated despeckling-detection. Do not claim global novelty without exhaustive verification.

## Primary Success Criteria
Evaluate on identical held-out test detections with image-level bootstrap 95% confidence intervals (and 3 random seeds where compute allows):
- Higher error-detection **AUROC** and **AUPRC** than raw and calibrated YOLO confidence.
- Lower **Brier score** and **ECE** (better-calibrated correctness probabilities).
- Lower **AURC** / error rate on the risk-coverage curve at matched coverage levels.
- Higher recall of high-confidence false alarms on the 400 ship-free HRSID background images.
