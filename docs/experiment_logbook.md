# Experiment Logbook

> **Rule:** Never fabricate metrics. Leave unmeasured values as `TBD` until produced by genuine runs. Record exact seed, config hash/commit, hardware, and date for every entry.

## Environment Snapshot (2026-12-20)
- **OS:** Windows
- **Local Python:** 3.12.1
- **Local GPU:** NVIDIA GeForce RTX 3050 (4096 MiB VRAM)
- **Local PyTorch:** 2.8.0+cpu (note: CPU build installed locally; use Google Colab GPU for full 80-epoch YOLOv8 training or install CUDA PyTorch wheel locally)
- **Ultralytics:** 8.3.206
- **OpenCV:** 5.0.0 | **scikit-learn:** 1.9.0 | **Streamlit:** 1.64.0
- **Random Seed:** 42

---

## Daily Progress Log

### 2026-12-20 (Day 1)
- [x] Research protocol finalized (`docs/research_protocol.md`)
- [x] Complete modular codebase scaffolded (`src/`, `scripts/`, `notebooks/`, `tests/`, `paper/`, `app.py`)
- [ ] Create GitHub repository & Google Drive project folder
- [ ] Verify/download SSDD, HRSID, and 400 HRSID background images into `datasets/`
- [ ] Run `python scripts/inspect_datasets.py` and visualize 20 annotated SAR images
- [ ] Run 2-epoch YOLOv8n smoke test on authentic SSDD data

---

## Experiment Results Tracker

| ID | Description | Dataset / Split | Seed | Key Metrics | Status |
|---|---|---|---|---|---|
| E1 | YOLOv8n baseline (Original) | SSDD Test | 42 | P: TBD, R: TBD, F1: TBD, mAP50: TBD, mAP50-95: TBD | Pending dataset |
| E2 | YOLOv8n (Lee Filter 5x5) | SSDD Test | 42 | mAP50: TBD, R: TBD, FP: TBD | Pending |
| E3 | YOLOv8n (CLAHE clip=2.0) | SSDD Test | 42 | mAP50: TBD, R: TBD, FP: TBD | Pending |
| E4 | YOLOv8n (Lee + CLAHE) | SSDD Test | 42 | mAP50: TBD, R: TBD, FP: TBD | Pending |
| M1 | Raw YOLO confidence | SSDD Test | 42 | AUROC: TBD, AUPRC: TBD, Brier: TBD, ECE: TBD, AURC: TBD | Pending |
| M2 | Calibrated YOLO confidence | SSDD Test | 42 | AUROC: TBD, AUPRC: TBD, Brier: TBD, ECE: TBD, AURC: TBD | Pending |
| M3 | Conf + Image Quality (RF) | SSDD Test | 42 | AUROC: TBD, AUPRC: TBD, Brier: TBD, ECE: TBD, AURC: TBD | Pending |
| M4 | M3 + Isolation Forest (RF) | SSDD Test | 42 | AUROC: TBD, AUPRC: TBD, Brier: TBD, ECE: TBD, AURC: TBD | Pending |
| M5 | M3 + Consistency (RF) | SSDD Test | 42 | AUROC: TBD, AUPRC: TBD, Brier: TBD, ECE: TBD, AURC: TBD | Pending |
| M6 | Complete Proposed Framework | SSDD Test | 42 | AUROC: TBD, AUPRC: TBD, Brier: TBD, ECE: TBD, AURC: TBD | Pending |
| EXT | External generalization | HRSID (no retrain) | 42 | mAP50: TBD, AUROC: TBD, ECE: TBD | Pending |
| BG | False alarm analysis | 400 HRSID BG | 42 | Total FP: TBD, Flagged FP: TBD, High-conf FP: TBD | Pending |
| DEG | Synthetic degradations | SSDD Test (degraded) | 42 | Speckle/Blur/Contrast/Res tables: TBD | Pending |
| COST | Computational overhead | SSDD Test | 42 | Baseline ms/img: TBD, Full ms/img: TBD, Peak VRAM: TBD | Pending |
