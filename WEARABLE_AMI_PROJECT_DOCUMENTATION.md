# Wearable AMI Detection Research Project (v2.0 — Enhanced Architecture)

**Status:** Research planning / software-first prototype  
**Goal:** Investigate AI-assisted classification of ECG patterns associated with acute myocardial infarction (AMI) using limited-lead/wrist-worn ECG, utilizing an enhanced hybrid architecture (1D-ResNet + GBDT Fusion).  
**Current priority:** Build and evaluate the software pipeline on public ECG data before buying hardware.

> **Safety:** This is an educational research project, not a medical device. It must not be used to diagnose or rule out a heart attack. This project focuses on detection/classification after onset, not prediction before onset. Anyone with possible heart-attack symptoms should seek emergency medical care rather than wait for a wearable or AI result.

## 1. Project goals

- Understand the prior research on wrist-worn ECG and AMI classification.
- Build a reproducible ECG machine-learning pipeline.
- Learn loading, zero-phase preprocessing, refined labeling (acute/ischemic vs. old MI), training, and evaluation.
- Compare a 1D CNN / 1D-ResNet with a feature-based model such as GBDT, and build a **Hybrid Fusion Model** combining both.
- Prevent data leakage by splitting strictly at the patient level.
- Investigate reduced-lead experiments and wearable noise robustness without pretending they reproduce physical wrist measurements.
- Plan hardware only after the software and electrode requirements are understood.
- Identify a specific technical research contribution before considering patentability.

### Not goals for the first version

- Predicting a heart attack before it happens.
- Claiming to diagnose every heart attack.
- Using the prototype for real medical decisions.
- Performing experiments on people with unvalidated homemade ECG electronics.
- Claiming patent novelty without a prior-art search.

## 2. Terminology

- **AMI:** Acute Myocardial Infarction, commonly called an acute heart attack.
- **ECG:** Electrocardiogram, a recording of the heart's electrical activity.
- **ECG lead:** A particular electrical viewpoint/measurement configuration. A clinical 12-lead ECG is not equivalent to a wrist device with fewer electrodes.
- **CNN / 1D-ResNet:** Convolutional Neural Network with residual connections, capable of learning morphological patterns directly from raw ECG waveforms.
- **GBDT:** Gradient Boosted Decision Trees, used with engineered ECG morphological features.
- **Hybrid Fusion:** Combining deep QRS representations from CNN with precise J-point/ST-segment engineered features from GBDT.
- **J-point:** The exact junction between the termination of the QRS complex and the beginning of the ST segment.
- **Zero-Phase Filtering:** Forward-backward digital filtering (`filtfilt`) that eliminates phase distortion to preserve ST-segment morphology.
- **Sensitivity:** `TP / (TP + FN)`, the proportion of positive cases correctly detected.
- **Specificity:** `TN / (TN + FP)`, the proportion of negative cases correctly classified.

## 3. Primary research paper

**ECG-Based Detection of Acute Myocardial Infarction Using a Wrist-Worn Device**

- Journal: IEEE Transactions on Biomedical Engineering
- Year: 2026
- PMID: 40522809
- DOI: `10.1109/TBME.2025.3580154`
- Link: https://pubmed.ncbi.nlm.nih.gov/40522809/

### Notes discussed so far

The study investigated AMI detection using ECG from a wrist-worn device. Details identified in the discussion include:

- 123 participants across AMI, other cardiovascular disease, and healthy groups.
- A wrist-worn device with three biopotential electrodes and multiple ECG configurations.
- CNN and GBDT classification approaches.
- Reported best results for a configuration using all four lead recordings were approximately:
  - CNN: sensitivity 0.77, specificity 0.75.
  - GBDT: sensitivity 0.77, specificity 0.72.
- In an AMI-versus-healthy comparison, reported specificity was approximately 0.94 for CNN and 0.90 for GBDT.
- GBDT feature importance emphasized the J point; CNN patterns emphasized the QRS region.

These are results from that study, not guaranteed targets and not proof of consumer-watch diagnostic performance.

### Checklist for an exact replication

Obtain the full paper and supplements. Record:

- Device and electrode design/positions.
- Exact lead configurations and measurement sequence.
- Sampling rate and resolution.
- Filtering and preprocessing.
- Inclusion/exclusion criteria and class counts.
- Exact AMI/non-AMI label definition.
- GBDT feature definitions.
- CNN architecture and hyperparameters.
- Patient-level split and threshold-selection method.
- Artifact handling, confidence intervals, and availability of raw data/code.

If the original data or essential protocol details are unavailable, describe the work as a **partial reproduction or independent enhanced implementation**, not an exact replication.

## 4. Related research / prior art

Check each paper directly before citing its detailed methods or metrics.

1. Wrist-worn AMI detection (2026): https://pubmed.ncbi.nlm.nih.gov/40522809/
2. Smartwatch ECG and AI for acute coronary syndrome: https://pubmed.ncbi.nlm.nih.gov/39687687/
3. Smartwatch ECG Tracing and Ischemic Heart Disease: ACS Watch Study: https://pubmed.ncbi.nlm.nih.gov/36412561/
4. Multichannel smartwatch ECG for ST-segment changes: https://pubmed.ncbi.nlm.nih.gov/32865545/
5. ACS WATCH II study rationale/design: https://pubmed.ncbi.nlm.nih.gov/38256523/
6. Automated AMI detection using asynchronous smartwatch ECG signals: https://pubmed.ncbi.nlm.nih.gov/34505839/
7. Synthesizing 12-lead ECG from two wrist-worn leads: https://www.sciencedirect.com/science/article/pii/S1746809425005191
8. Reconstructing 12-lead ECG from reduced lead sets: https://www.sciencedirect.com/science/article/pii/S1746809424015441
9. 12-lead reconstruction from minimal lead sets: https://pubmed.ncbi.nlm.nih.gov/41336307/
10. Wearable 12-lead ECG acquisition using Frank/EASI leads: https://pubmed.ncbi.nlm.nih.gov/38534567/
11. Chest-lead reconstruction with 1D-CNN and Bi-LSTM: https://www.sciencedirect.com/science/article/pii/S2352914825000127
12. MI detection/localization using multi-lead ECG: https://www.sciencedirect.com/org/science/article/pii/S1546221825002280
13. L2L-ESN lead-to-lead ECG synthesis: https://www.sciencedirect.com/org/science/article/pii/S2771589226000196
14. Wrist accelerometry for falls mimicking cardiac-arrest-related collapse: https://pubmed.ncbi.nlm.nih.gov/41869416/

This is a starter reading list, not a complete systematic review or patent search.

## 5. Dataset plan

### PTB-XL

Official page: https://physionet.org/content/ptb-xl/1.0.3/

PTB-XL is a public 12-lead ECG dataset with metadata and diagnostic annotations. It is a useful starting point for the AI pipeline.

Important limitations:

- It is not the original wrist-worn study dataset.
- A PTB-XL MI label is not automatically equivalent to a confirmed acute heart attack occurring during wearable measurement (many records represent old/chronic MI).
- Results on PTB-XL do not establish that a wrist device can acquire equivalent signals.
- Follow the dataset license/terms and citation requirements.

Files to inspect typically include:

- `ptbxl_database.csv` — record metadata and diagnostic annotations.
- `scp_statements.csv` — diagnostic code metadata/mapping.
- ECG waveform files at 100 Hz (`filename_lr`) and 500 Hz (`filename_hr`).

Confirm paths and filenames against the downloaded version.

### Dual Sampling Rate Strategy: 100 Hz vs. 500 Hz

- **100 Hz (10 ms resolution):** Smaller and faster for initial pipeline verification and sanity checks.
- **500 Hz (2 ms resolution):** Required for accurate delineation of the **J-point** and ST-segment slope in the GBDT and Hybrid models, as 100 Hz introduces excessive temporal jitter when locating the QRS-ST junction.

### Supplementary Datasets (v2.0 Enhancements)

- **MIT-BIH Noise Stress Test Database (NSTDB):** Used to inject realistic electrode motion artifacts (`em`) and muscle noise (`ma`) at controlled SNR levels to evaluate wearable robustness.
- **External Validation Datasets:** *European ST-T Database* or *CPSC 2018* to test cross-dataset generalization.

## 6. Software environment

Recommended stack:

- Python 3.11 or another supported version
- NumPy, Pandas, SciPy, Matplotlib
- WFDB
- scikit-learn
- PyTorch
- Jupyter
- **v2.0 Additions:** `neurokit2` (for ECG delineation & J-point extraction), `xgboost` (for GBDT), `shap` (for explainability), `pyyaml`, `tqdm`, `pytest`

Create an environment:

```bash
python -m venv .venv
Windows PowerShell activation:

PowerShell
.venv\Scripts\Activate.ps1
Install dependencies:

Bash
python -m pip install numpy pandas scipy matplotlib wfdb scikit-learn torch jupyter neurokit2 xgboost shap pyyaml tqdm pytest
If python is not recognized on Windows, try py. Once the environment works, save versions:

Bash
python -m pip freeze > requirements.txt
7. Suggested project structure
Plaintext
wearable-ami-detection/
├── README.md
├── WEARABLE_AMI_PROJECT_DOCUMENTATION.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── baseline.yaml
├── data/
│   ├── raw/                 # keep large datasets out of Git
│   └── processed/
├── notebooks/
│   └── 01_explore_ecg.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loading.py
│   ├── labels.py
│   ├── preprocessing.py
│   ├── splits.py
│   ├── features.py
│   ├── noise_injection.py
│   ├── model_cnn.py
│   ├── model_gbdt.py
│   ├── model_hybrid.py
│   ├── explainability.py
│   ├── train.py
│   └── evaluate.py
├── tests/
│   └── test_data_shapes.py
├── models/
├── results/
│   ├── figures/
│   ├── metrics/
│   └── experiment_log.md
└── docs/
    ├── research_notes.md
    ├── protocol.md
    └── hardware_plan.md
Use .gitignore for raw data, processed arrays, model weights, virtual environments, and secrets. Check dataset terms before sharing data.

8. Software-first experiment roadmap
Phase 0 — Read the paper
Create docs/research_notes.md. Record device geometry, lead definitions, data, labels, preprocessing, model settings, splits, metrics, and unknowns.

Phase 1 — Inspect the dataset
Download PTB-XL from the official source.

Read the metadata CSV.

Inspect diagnostic codes and their official mapping.

Load one ECG using WFDB.

Plot the leads.

Verify sample rate, units, shape, missing values, number of records and patients.

A 10-second 12-lead record at 100 Hz commonly contains 1000 samples per lead (and 5000 samples at 500 Hz), but verify the loaded record.

Phase 2 — Define labels (Standard vs. Acute/Ischemic Subset)
Do not rely on casual string matching such as code.startswith("MI") without checking the official mapping and dataset documentation.

Read scp_statements.csv.

Define two labeling schemes for rigorous evaluation:

Scheme A (Standard MI Superclass): MI vs. NORM and MI vs. All-Other using official diagnostic_superclass mappings.

Scheme B (Acute MI / Active ST-T Ischemia Subset): Isolate records with acute ischemic ST-T and J-point changes (STE_, STD_, ISC_, INJ_, and acute indicators) from purely chronic/old myocardial infarction (Old MI) records.

Document how ambiguous/mixed labels are handled.

Count records and unique patients per class.

Report class imbalance.

Phase 3 — Patient-level split
Use the dataset's recommended folds where appropriate and verify patient separation. A common PTB-XL setup uses folds 1–8 for training, fold 9 for validation, and fold 10 for testing; verify this against the dataset version and the chosen protocol.

Rules:

Never split segments/records from the same patient across train, validation, and test (assert zero overlap on patient_id).

Do not tune hyperparameters or thresholds on the test set.

Fit data-dependent normalization using training data only.

Keep the test set untouched until final evaluation.

Phase 4 — Baseline model
Start with a simple baseline, such as logistic regression or a tree-based model on documented features. This checks that labels, splits, and evaluation work before deep learning.

Phase 5 — 1D CNN / 1D-ResNet
Possible input shape:

Plaintext
(batch_size, channels, samples)
For 12 leads and 1000 samples (100 Hz) or 5000 samples (500 Hz):

Plaintext
(batch_size, 12, 1000)  # or (batch_size, 12, 5000)
Training workflow:

Load a batch and check tensor/label shapes.

Build a 1D-ResNet architecture with residual skip connections to capture both local QRS and broader ST-T morphology.

Calculate loss (BCEWithLogitsLoss with pos_weight or FocalLoss for hard examples).

Backpropagate and update weights.

Evaluate on validation data each epoch.

Save the best checkpoint using a pre-selected validation metric (AUROC / F1).

Use early stopping if appropriate.

Evaluate once on the held-out test set.

Phase 6 — GBDT / engineered features (at 500 Hz with Median Beat)
Pipeline:

Plaintext
ECG (500 Hz) → R-peak alignment & Median Beat construction → feature extraction → GBDT/XGBoost → class score
Construct a clean Median Beat per lead to suppress motion transients, then extract: J-point amplitude, ST elevation/depression at J+40ms, J+60ms, and J+80ms, ST slope, QRS duration/energy, T/R wave ratio, and RR/QTc intervals. Document how each feature is calculated and check reliability.

Phase 6.5 — Hybrid Fusion Model (CNN + GBDT)
Since the primary 2026 study demonstrated that CNN focuses on the QRS region while GBDT focuses on the J-point, build a hybrid fusion classifier (src/model_hybrid.py) that concatenates the penultimate deep embeddings from the 1D-ResNet with the 500 Hz J-point/ST engineered features into a meta-classifier to surpass single-model sensitivity and specificity.

Phase 7 — Evaluation
Report:

Confusion matrix (TP, FP, TN, FN)

Sensitivity/recall

Specificity

Precision

F1-score

AUROC

Patient and record counts for each split

95% Bootstrapped confidence intervals where feasible

Performance by relevant subgroups when sample sizes permit

Do not rely on accuracy alone. Select optimal decision thresholds on the validation set (Fold 9) using Youden's J statistic, never on the test set (Fold 10).

Phase 8 — Error analysis & Explainability (XAI)
Inspect false positives and false negatives. Use SHAP to quantify J-point/ST feature importance in GBDT and 1D Grad-CAM to visualize QRS/ST attention in the CNN. Check signal quality, label ambiguity, class imbalance, patient leakage, spurious patterns, lead-specific behavior, and generalization to an independent dataset.

A high score on one dataset does not prove clinical readiness.

9. Signal preprocessing
Possible steps, selected based on the research protocol:

Check units and sampling rate.

Identify missing or corrupted records.

Remove baseline drift and high-frequency noise using a Zero-Phase Butterworth Band-pass Filter (scipy.signal.filtfilt) (e.g., 0.5–40 Hz) to prevent phase distortion of the J-point and ST segment.

Address power-line interference (50/60 Hz zero-phase notch filter) if relevant.

Compute Signal Quality Index (SQI) to flag corrupted segments.

Normalize consistently using training set statistics only.

Apply identical preprocessing at training and inference.

Filtering can alter diagnostically important morphology, including ST-segment features. Record filter type, order, cutoffs, phase behavior, and sample rate. For initial exploration, plot raw and processed signals side by side.

10. Modeling pitfalls
Patient leakage
ECGs from the same person are correlated. A record-level random split can inflate performance.

Label mismatch
The dataset's MI label may not match the original paper's acute-MI definition.

Lead mismatch
Selecting Lead I or V3 from a hospital ECG is not equivalent to physically measuring the corresponding lead with a wrist-worn electrode configuration.

Class imbalance
Report class counts and use appropriate metrics. Any reweighting or resampling must be applied only within training data.

Overfitting
Track validation metrics and do not tune against the test set.

External validity
A model may learn dataset-specific artifacts. Independent validation is needed before claims about other devices or populations.

11. Lead-subset simulation: limits
An intermediate experiment can compare subsets of leads available in the public dataset:

All 12 leads (clinical upper bound).

Lead I alone (single-lead smartwatch baseline).

Reduced subset (e.g., Lead I, Lead II, V2/V3).

Reduced subset under injected NSTDB motion and muscle noise.

This can show how performance changes when input information is reduced, but it does not reproduce the wrist experiment:

Hospital lead positions differ from wrist electrode geometry.

A selected lead is not necessarily measurable in the same way from the wrist.

Synthetic/reconstructed leads are not physically measured leads.

Results cannot validate the original device.

Exact replication requires the original electrode positions, acquisition protocol, and suitable source data. If the original recordings are unavailable, state this limitation clearly.

12. Hardware plan & safe HIL testing — later phase
Do not purchase components until the software experiment, research question, and lead configuration are defined.

Potential components to investigate:

ESP32-S3 (preferred for vector instructions / TinyML support) or ESP32-C3 for control/Bluetooth.

ECG analog front-end in the ADS129x family (e.g., ADS1292R or ADS1293).

Proper electrode/interface design.

Battery and power-management circuitry.

Optional IMU for motion-artifact research.

Laptop/phone for initial AI inference.

Selection depends on channel count, sampling rate, noise, electrode geometry, power, and safety requirements.

Data path
Plaintext
ECG electrodes
    ↓
ECG analog front-end
    ↓
Microcontroller
    ↓ Bluetooth
Laptop/phone
    ↓
Preprocessing
    ↓
AI inference
    ↓
Research-only display/log
Hardware-in-the-Loop (HIL) Verification
Initially, use prerecorded ECG data from the held-out test set (Fold 10) to test firmware formatting, Bluetooth transmission, or DAC millivolt signal injection into the ADS129x inputs to verify that hardware inference matches software metrics. Do not connect a person to an unvalidated DIY circuit. Human-connected ECG hardware requires appropriate electrical-safety design and competent review, especially when mains-powered equipment is involved.

13. Prototype UI
Display:

ECG waveform

Signal quality status

Sample rate and lead name

Preprocessing status

Model score/probability

Threshold used

Model/version identifier

Experiment ID and timestamp

Clear research-only disclaimer

Safer wording:

“ECG pattern classified as positive by the research model. This is not a diagnosis.”

Do not show “Heart attack confirmed” or “No heart attack.” The model may miss events and has not been clinically validated.

14. Experiment log template
Use this template for each run:

Plaintext
Experiment ID:
Date:
Dataset/version:
Target definition:
Positive class:
Negative class:
Number of records:
Number of unique patients:
Patient-level split:
Sampling frequency:
Input leads:
Preprocessing:
Features:
Model:
Hyperparameters:
Epochs:
Model-selection rule:
Decision threshold:
Sensitivity:
Specificity:
Precision:
F1-score:
AUROC:
Confusion matrix:
Confidence intervals:
Known limitations:
Next experiment:
Keep protocols stable when comparing models. Assign a new experiment ID whenever the protocol changes.

15. Milestones and acceptance criteria
Milestone 1 — Dataset understood
Data loads and plots.

Sample rate and signal shape verified.

Label mapping documented (Standard MI and Acute/Ischemic subset).

Milestone 2 — Baseline works
Patient-level split verified (assert zero leakage).

Baseline trains.

Evaluation script returns metrics and confusion matrix.

Results reproducible.

Milestone 3 — CNN vs GBDT vs Hybrid Fusion
Same labels and split.

Training/validation behavior logged.

Optimal threshold selected on validation set only.

Test set used only once after model selection.

Errors and SHAP/Grad-CAM explanations inspected.

Milestone 4 — Lead-subset & noise experiment
Lead configurations documented.

Limits of simulation clearly stated.

Same patient-level split used.

Milestone 5 — Hardware requirements
Electrode geometry understood or marked unavailable.

Acquisition requirements defined.

Safety reviewed.

No medical efficacy claims.

Milestone 6 — End-to-end prototype
Recorded ECG can be transmitted and plotted.

Metadata and signal quality logged.

AI inference is reproducible.

Output is research-only.

16. First seven days
Day 1: Read the primary paper and document its protocol and unknowns.

Day 2: Set up Python and download PTB-XL.

Day 3: Load and plot an ECG (raw vs. zero-phase filtered); verify shape and sampling rate.

Day 4: Define labels from official metadata and create patient-level splits.

Day 5: Train a simple baseline.

Day 6: Train a 1D-ResNet and GBDT model; monitor validation metrics.

Day 7: Build the Hybrid Fusion model, evaluate, inspect errors, and document limitations.

These are learning milestones, not a guarantee that the full model will be finished in one week.

17. Research contribution and patent direction
The generic concept “ECG sensor + AI detects heart attack” is not novel by itself. Possible research questions—not claims of novelty—include:

Can a hybrid fusion of 1D-ResNet QRS embeddings and 500 Hz J-point/ST engineered features outperform standalone models on limited leads?

Can a specific electrode configuration obtain useful ECG information with fewer electrodes?

Can motion-aware signal-quality methods and median-beat construction identify and mitigate corrupted wearable ECG?

Can signal reconstruction improve downstream classification without misleading users about synthetic signals?

Can ECG and motion data be combined through a validated technical method?

A patent requires a specific technical contribution and prior-art analysis. No patent novelty has been established. Seek qualified patent advice before filing or publicly disclosing an invention if patent protection matters.

18. Decision log
Prediction before onset: excluded from current scope.

Primary direction: detection/classification of ECG patterns after onset.

First milestone: software-only classification.

Starting dataset: PTB-XL (100 Hz for sanity checks, 500 Hz for feature extraction and final models), not a replacement for the original wrist study data.

Initial models: baseline, 1D-ResNet, GBDT, and Hybrid Fusion.

Hardware: deferred until software and electrode requirements are understood.

Patent goal: exploratory; novelty not established.

Clinical use: out of scope.

19. Immediate checklist
[ ] Create the project directory and virtual environment.

[ ] Install dependencies (requirements.txt).

[ ] Download PTB-XL from PhysioNet.

[ ] Read metadata and official label mappings.

[ ] Load and plot one ECG record (raw vs. zero-phase filtered).

[ ] Verify record and patient counts.

[ ] Create patient-level train/validation/test splits with zero-leakage assertion.

[ ] Define and document target labels (Standard MI and Acute/Ischemic subset).

[ ] Train a baseline.

[ ] Train 1D-ResNet, GBDT, and Hybrid Fusion models.

[ ] Evaluate sensitivity, specificity, F1, AUROC, and confusion matrix.

[ ] Document limitations before planning hardware.

20. Primary links
Main 2026 wrist-worn AMI paper: https://pubmed.ncbi.nlm.nih.gov/40522809/

PTB-XL dataset: https://physionet.org/content/ptb-xl/1.0.3/

WFDB documentation: https://wfdb.readthedocs.io/

PyTorch tutorials: https://pytorch.org/tutorials/

scikit-learn: https://scikit-learn.org/stable/

SciPy signal processing: https://docs.scipy.org/doc/scipy/reference/signal.html

Final principle
Prove the data pipeline first, the model second, the lead configuration third, and the hardware last.

A model working on public 12-lead ECG is a useful first achievement, but it is not proof that a wrist-worn device can reliably detect an acute heart attack.