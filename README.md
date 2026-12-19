# AI-Based Acute Myocardial Infarction (AMI) Detection

**Status:** Educational Research Prototype  
**Scope:** Offline, Reproducible Signal Processing & Deep Learning Pipeline on ECG Signals  
**Primary Dataset:** PTB-XL (PhysioNet)  

---

> ### ⚠️ Critical Medical & Scientific Disclaimer
> **This software is an educational research prototype and is NOT a medical device.**
> - It must **never** be used for clinical diagnosis, patient triage, emergency medical decision-making, or ruling out a heart attack.
> - Anyone experiencing potential acute cardiac symptoms (chest pressure, pain radiating to arm/neck/jaw, shortness of breath, unexplained cold sweats, or dizziness) should seek immediate emergency medical care (e.g., call 911 or local emergency services).
> - **Dataset Limitation:** The PTB-XL dataset contains hospital-acquired 12-lead diagnostic ECG recordings. An archive diagnosis of Myocardial Infarction (MI) does **not** automatically establish that an acute infarction event was occurring in real time during a given 10-second recording.
> - **Wearable Lead Equivalence:** Training a model on clinical 12-lead hospital ECGs does **not** prove that a single-lead, modified-lead, or wrist-worn wearable sensor can acquire equivalent signals or achieve comparable diagnostic accuracy.

---

## 1. Project Overview

The objective of this research repository is to build a rigorous, reproducible machine-learning pipeline for detecting ECG patterns associated with Acute Myocardial Infarction (AMI).

Key principles:
- **Leakage-Free Validation:** Strict patient-level stratification (`check_patient_leakage`) ensuring no patient's recordings span across training, validation, and test sets.
- **Anti-Aliased Preprocessing:** Zero-phase Butterworth filtering (0.5–40 Hz) and polyphase resampling.
- **Transparent Baselines:** Handcrafted statistical and morphological feature extraction evaluated alongside a 1D Convolutional Neural Network (PyTorch).
- **Clinical Evaluation Metrics:** Sensitivity (recall), specificity, precision (PPV), F1-score, AUROC, PR-AUC, and confusion matrices instead of misleading overall accuracy.
- **Hardware-Ready Interface:** Cleanly decoupled signal ingestion interfaces (`WearableECGRecord`) to facilitate future experimental data from wearable devices.

---

## 2. Directory Structure

```text
AMI-project/
├── configs/
│   └── default.yaml                   # Central experiment configuration
├── data/
│   ├── README.md                      # Dataset acquisition & placement guide
│   ├── raw/                           # Raw PTB-XL files (excluded from Git)
│   ├── processed/                     # Preprocessed arrays and cached data
│   └── external/                      # Mock or future wearable recordings
├── models/                            # Saved model checkpoints (.pt, .joblib)
├── notebooks/
│   └── 01_ecg_exploration.ipynb      # Interactive signal exploration
├── reports/
│   ├── figures/                       # Waveform plots, ROC, PR, confusion matrices
│   └── metrics/                       # JSON & CSV evaluation summaries
├── scripts/
│   ├── check_environment.py           # Dependency and workspace verification
│   ├── inspect_dataset.py             # PTB-XL inspection & waveform plotting
│   └── run_baseline.py                # Command-line baseline training runner
├── src/
│   └── ami_detection/
│       ├── __init__.py
│       ├── config.py                  # YAML config dataclasses
│       ├── data_loader.py             # PTB-XL metadata, SCP mapping, patient splits
│       ├── dataset.py                 # PyTorch Dataset and DataLoader builders
│       ├── evaluate.py                # Medical classification metrics & plots
│       ├── features.py                # Multichannel handcrafted ECG features
│       ├── preprocessing.py           # Filtering, resampling, normalization, synthetic ECG
│       ├── train_baseline.py          # scikit-learn baseline pipeline
│       ├── train_cnn.py               # PyTorch 1D CNN architecture & training
│       ├── utils.py                   # Patient leakage verification & utilities
│       └── visualization.py           # 12-lead waveform & filter comparison plots
├── tests/
│   ├── conftest.py                    # Pytest fixtures and mock ECG data
│   ├── test_preprocessing.py          # Unit tests for signal filtering and shapes
│   ├── test_data_loader.py            # Unit tests for metadata and patient isolation
│   ├── test_models.py                 # Unit tests for feature extraction and 1D CNN
│   └── test_metrics.py                # Unit tests for medical evaluation metrics
├── pyproject.toml                     # Package specification for editable install
├── requirements.txt                   # Dependency pins
└── README.md
```

---

## 3. Environment Setup (Windows PowerShell)

### Prerequisites
- Windows 10/11
- Python 3.10+ (Python 3.14 compatible)
- [`uv`](https://github.com/astral-sh/uv) (recommended) or standard Python `venv`

### Step 1: Create and Activate Virtual Environment
```powershell
# Using uv (fastest):
uv venv .venv

# Activate environment in PowerShell:
.venv\Scripts\Activate.ps1
```

*(If PowerShell blocks script execution, run: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`)*

### Step 2: Install Dependencies & Editable Package
```powershell
uv pip install -r requirements.txt
uv pip install -e .
```

### Step 3: Verify Environment
```powershell
python scripts/check_environment.py
```

---

## 4. Dataset Acquisition (PTB-XL)

1. Navigate to the official PhysioNet page: [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/).
2. Download `ptbxl_database.csv`, `scp_statements.csv`, and the `records100/` directory (for 100 Hz records).
3. Place them into `data/raw/`:
   ```text
   data/raw/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/
   ├── ptbxl_database.csv
   ├── scp_statements.csv
   └── records100/
   ```

*Note: For testing and validation without downloading PTB-XL, automated unit tests and scripts support synthetic ECG modes (`--mock` / `--use-mock`).*

---

## 5. Usage & Execution Guide

### Run Automated Unit Tests
All unit tests run completely offline without needing the full dataset:
```powershell
pytest tests
```

### Inspect Dataset and Waveforms
```powershell
# To inspect the real dataset (once placed in data/raw):
python scripts/inspect_dataset.py

# To inspect using synthetic mock signals immediately:
python scripts/inspect_dataset.py --use-mock
```
Output waveform plots will be saved to `reports/figures/sample_record_inspection.png` and `reports/figures/filter_comparison.png`.

### Train Baseline Model (Random Forest on ECG Features)
```powershell
# Test run on mock data:
python scripts/run_baseline.py --mock

# Run on PTB-XL dataset:
python scripts/run_baseline.py
```
Outputs:
- Model checkpoint: `models/baseline_rf.joblib`
- Metrics: `reports/metrics/baseline_rf_metrics.json`
- Plots: `reports/figures/baseline_rf_confusion_matrix.png`, `roc_curve.png`, `pr_curve.png`

### Train 1D CNN Model (PyTorch)
```powershell
python -c "from ami_detection.train_cnn import train_cnn_model; train_cnn_model()"
```
Outputs:
- Best checkpoint: `models/cnn_1d_best.pt`
- Training curves: `reports/figures/cnn_1d_training_history.png`
- Metrics summary: `reports/metrics/cnn_1d_metrics.json`

---

## 6. Clinical Metrics & Scientific Rationale

In Acute Myocardial Infarction detection, **overall accuracy is an inappropriate metric**:
- Because AMI prevalence is typically low, a trivial model predicting negative for 100% of samples can boast 90%+ accuracy while failing on every positive case.
- In clinical practice, **Sensitivity (Recall)** measures the proportion of true heart attack cases detected (`TP / (TP + FN)`). A low sensitivity means missing acute cases with fatal consequences.
- **Specificity** measures the proportion of non-AMI cases correctly identified (`TN / (TN + FP)`). High specificity prevents unnecessary invasive catheterization and ER alarms.
- We report Sensitivity, Specificity, Precision, F1-Score, Balanced Accuracy, AUROC, and Precision-Recall AUC alongside the full Confusion Matrix.

---

## 7. Troubleshooting

- **`python` opens Microsoft Store**:
  Windows App Execution Aliases intercept `python.exe`. Either activate your virtual environment (`.venv\Scripts\Activate.ps1`) or disable the Microsoft Store alias in *Windows Settings > Apps > Advanced app settings > App execution aliases*.
- **Missing WFDB files**:
  Ensure both the header (`.hea`) and binary waveform (`.dat`) files remain together in the directory specified by `filename_lr` in the metadata CSV.
