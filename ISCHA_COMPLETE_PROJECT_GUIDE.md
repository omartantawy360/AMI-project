# Ischa (CardioGuard Band) — Complete End-to-End Project Guide
## Edge-AI Wearable System for Early Acute Myocardial Infarction (AMI) Screening

> **Last Updated:** December 2026  
> **Live Web Presentation (Bilingual EN / AR):** https://ischa.vercel.app  
> **Repository:** `https://github.com/omartantawy360/AMI-project.git`  
> **Automated Test Suite (`pytest`):** **`56 / 56`** passing tests.

---

## 1. Executive Summary & Product Identity

**Ischa** (also referenced as **CardioGuard Band**) is a biomedical engineering and Edge-AI research project designed to build a **low-cost, standalone wearable wristband** capable of screening for **Acute Myocardial Infarction (AMI / heart attacks)** in seconds — completely **offline** on a microcontroller without requiring cloud connectivity or immediate physician review.

- **Core Value Proposition:** Early out-of-hospital AMI screening at **`$45–$65`** target retail (**5–7x more affordable** than commercial smartwatches), running quantized **`589 KB INT8`** models on an **`ESP32-S3`** in **`10.33 ms`**.
- **Target Audience:**
  - **B2C:** High-risk cardiac patients (diabetes, hypertension, coronary artery disease, post-MI survivors, smokers) and elderly individuals (`55+`) living alone.
  - **B2B:** Rural clinics, telemedicine networks, and cardiac health insurers.
- **Business Model:** One-time hardware purchase (**`$45–$65`** retail; **`~$22–$28`** mass-production BOM), with **free offline local alerts** and an optional **`$3–$5/month`** cloud tier for ECG history and physician review.

---

## 2. The Clinical & Physiological Problem

### 2.1 Epidemiological Reality (WHO / AHA)
- **9.5 Million deaths/year** globally from Ischemic Heart Disease (#1 global killer).
- **~50% of AMI deaths** occur **pre-hospital** within the first hour (**The Golden Hour**).
- **20 Minutes:** Irreversible myocardial cell death (necrosis) begins 20 minutes after coronary artery occlusion.
- **+7.5% Mortality:** Every 30-minute delay in treatment increases 1-year mortality by ~7.5%.

### 2.2 Heart Attack (`AMI`) vs. Sudden Cardiac Arrest (`SCA`)
- **Heart Attack (`AMI`) — Plumbing Problem (Occlusion):** A blocked coronary artery cuts off blood flow to heart muscle. The patient is typically **awake and conscious**, experiencing chest pain/pressure while the heart continues beating.
- **Sudden Cardiac Arrest (`SCA`) — Electrical Problem (Sudden Stop):** Sudden lethal arrhythmia (`VF/VT`) or `Asystole`. The patient loses consciousness immediately and requires instant `CPR` / defibrillation.
- **Connection:** AMI is the **leading cause of Sudden Cardiac Arrest**. **Ischa** is designed to detect **AMI early** while the patient is conscious so they reach a hospital before arrest occurs. *(Direct arrest detection can be layered in firmware via `PPG / Flatline` + `IMU` fall detection).*

### 2.3 The Smartwatch Gap & Hospital Limits
- **Commercial Smartwatches (`$299–$799`):** Apple Watch, Samsung Galaxy Watch, and Withings only record single-lead wrist ECG (`Lead I`) and are cleared only for **Atrial Fibrillation (`AFib`)** — missing **`~29%–36%`** of inferior and anterior AMIs.
- **Hospital Diagnostics (Without Blood Tests):** Standard `12-Lead ECG` is strong for clear `STEMI` (**`85%–95%`**), but first-contact visual/rule-based ECG alone catches only **`55%–75%`** overall because subtle `NSTEMI` cases often appear non-diagnostic initially. Combined with **`High-Sensitivity Troponin`** blood tests over 1–3 hours, hospital diagnostic accuracy reaches **`98%–99%`**.

---

## 3. The Proposed Solution: Adaptive Multi-Tier Protocol

**Ischa** bridges wrist convenience with precordial chest accuracy through a 4-stage adaptive workflow:

1. **Stage 1 — Silent Background Guard (`24/7 IMU + PPG`):** Continuously monitors rest state and pulse anomalies with minimal power draw.
2. **Stage 2 — 30-Second Wrist Scan (`Lead I`):** Touching the `316L` stainless-steel bezel completes a `Lead I` circuit. **`80.2%`** of scans are resolved immediately on the wrist after `Zero-Phase` filtering and `SQI` gating.
3. **Stage 3 — 15-Second Chest Escalation (`V2`, optional `V5`):** Only for ambiguous gray-zone cases (`19.8%`), the band vibrates and prompts the user to hold the back electrode against **bare chest skin** (clothing insulates microvolt ECG signals) for `15s` at `V2` (and optionally `V5`), unlocking **`3-Lead (I, II, V2)`** or **`4-Lead (I, II, V2, V5)`** coverage.
4. **Stage 4 — Offline Edge-AI Decision & Standalone Operation:**
   - Runs quantized inference locally on `ESP32-S3` in **`10.33 ms`**.
   - **No Mobile App Required (`Standalone Mode`):** Operates independently using `LEDs` / mini `OLED` + `Buzzer` + vibration motor, storing hundreds of `10s` ECG records (`~6 KB` each in `int16`) and the user's `Personal Baseline` in the `ESP32-S3` internal `Flash` (`4–16 MB`, `LittleFS`). Clinicians can retrieve saved ECGs via `USB-C` or a local `Wi-Fi` web page (`192.168.4.1`).

---

## 4. Datasets & Zero-Leakage Validation Protocol

### 4.1 Primary Dataset: `PTB-XL v1.0.3`
- **Scale:** `21,799` clinical 12-lead ECG records (`10s`, `100 Hz` & `500 Hz`) from **`18,869` unique patients**.
- **Strict Patient-Level Isolation (Zero Patient Leakage):**
  - **Training (`Folds 1–8`):** `10,849` records (`ami_vs_norm`) / `16,289` records (`mi_vs_all`).
  - **Validation & Threshold Tuning (`Fold 9`):** `1,354` records (`ami_vs_norm`) / `2,034` records (`mi_vs_all`).
  - **Held-Out Test (`Fold 10`):** `1,369` records (`415` AMI + `954` Normal) and **`2,050` records** (`415` AMI + `1,635` Non-MI including clinical confounders: `394` `STTC`, `361` `CD`, `156` `HYP`).

### 4.2 Independent External Dataset: `PhysioNet PTB Diagnostic (ptbdb)`
- Downloaded and curated in `data/external/ptbdb/` (`scripts/download_ptbdb_external.py`):
  - **Cohort:** **`302` records** (`148` MI + `80` Healthy Controls + `74` Other Cardiac conditions including `Bundle branch block`, `Cardiomyopathy`, `Hypertrophy`, `Dysrhythmia`).
  - Resampled from `1000 Hz` to `500 Hz` and `100 Hz` using standard 12 ECG leads (`channels=0..11`).
  - Used for **(A)** Zero-Retraining external validation and **(B)** Strict patient-split cross-cohort adaptation (`70%` train / `30%` unseen held-out test = `97` records).

### 4.3 Future Datasets (Cloud Training & Multimodal Hardware)
- **`MIMIC-IV-ECG`:** `~800,000` emergency 12-lead ECGs (`~80–100 GB`) linked to `Troponin` lab outcomes (for free cloud GPU training on `Kaggle Notebooks` after `PhysioNet Credentialed Access`).
- **`Chapman-Shaoxing + Ningbo`:** `~45,152` records (`~5–6 GB`) for additional `LBBB/LVH/STTC` hard negatives.
- **`WESAD` & `PPG-DaLiA`:** (`~2–3 GB` each) for synchronized `PPG + EDA + IMU + ECG` artifact modeling.

---

## 5. Signal Processing & Edge Safety Gates

1. **Zero-Phase Bandpass Filtering (`0.5–40 Hz`):** Forward-backward Butterworth `filtfilt` ($\theta(\omega)=0$) preserves exact `J-point` and `ST-segment` morphology without phase distortion.
2. **Signal Quality Index (`SQI Gate` — `src/ami_detection/sqi.py`):**
   - Rejects `NaN/Inf`, leads-off/flatlines, rail clipping, severe baseline drift (`<= 0.5 Hz`), and high-frequency EMG noise (`>= 20 Hz`) before inference.
   - **Verified Benchmark:** **`100.0%` (`200/200`)** pass rate on clean `Fold 10` records; **`100%`** rejection of all 4 synthetic failure modes.
3. **Probability Calibration (`Temperature Scaling` fitted on `Fold 9`):**
   - `Lead I` (`T = 0.9045`): `ECE` improved `0.0183` → **`0.0132`**.
   - `3-Lead` (`T = 1.0887`): `ECE` improved `0.0185` → **`0.0156`**.
4. **IMU Motion Gate (`src/ami_detection/decision_engine.py`):** Rejects scans during walking or wrist movement (`std_g > 0.04` or `peak_delta_g > 0.15`).
5. **Personal Baseline Tracker (`src/ami_detection/baseline_tracker.py`):** Records a patient's first `3–10` resting clean scans and computes a personalized threshold (`baseline_mean + 0.22`) to prevent chronic `LVH/LBBB` false alarms.
6. **Temporal Confirmation (`2-out-of-3 Voting` — `EdgeDecisionEngine`):** Requires 2 positive windows out of 3 consecutive clean scans before firing an alert (with a `>= 0.92` critical override for unmistakable acute events).
7. **Full-Cohort `INT8` Quantization Parity (`Fold 10`):**
   - `Lead I`: `FP32 AUROC = 0.9267` vs `INT8 AUROC = 0.9267` (`Δ = 0.000018`).
   - `3-Lead`: `FP32 AUROC = 0.9793` vs `INT8 AUROC = 0.9794` (`Δ ~ 0.0001`).

---

## 6. Model Evolution & Verified Benchmarks

### 6.1 Metric Definitions
- **Sensitivity:** Percentage of true heart attacks detected (recall on AMI cases).
- **Specificity:** Percentage of non-AMI subjects correctly cleared (`False Alarm Rate FPR = 100% - Specificity`).
- **Accuracy:** Overall percentage of correct predictions across all subjects.
- **Decision Threshold:** Probability cutoff (`0–1`) trading off sensitivity vs. false alarms.

### 6.2 Comprehensive Benchmark Matrix (`PTB-XL Fold 10` & External `ptbdb`)

| Model / Stage | Leads | Test Cohort | `AUROC` | Accuracy | Sensitivity | Specificity | `FPR` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline Random Forest** | `12-Lead` | `PTB-XL Fold 10` (`1,369`) | `0.9264` | — | `78.55%` | `90.15%` | `9.85%` |
| **Hospital `12-Lead 1D-CNN`** *(Ref)* | `12-Lead` | `PTB-XL Fold 10` (`1,369 @0.50`) | `0.9816` | `~93.9%` | `87.23%` | `96.75%` | `3.25%` |
| **Smartwatch `Lead I` CNN (`INT8`)** | `1-Lead (I)` | `PTB-XL Fold 10` (`1,369 @0.30`) | `0.9267` | `87.07%` | `80.72%` | `89.83%` | `10.17%` |
| **Wearable `3-Lead` CNN (`INT8`)** | `I, II, V2` | `PTB-XL Fold 10` (`1,369 @0.30`) | `0.9794` | `93.43%` | `90.60%` | `94.65%` | `5.35%` |
| **Hard-Neg `3-Lead` (`INT8`)** | `I, II, V2` | `PTB-XL Fold 10` (`2,050 @0.50`) | `0.9341` | `89.02%` | `74.94%` | `92.60%` | `7.40%` |
| **Hard-Neg `3-Lead` (`@0.35`)** | `I, II, V2` | `PTB-XL Fold 10` (`1,369`) | `0.9733` | `91.67%` | `92.29%` | `91.40%` | `8.60%` |
| **`5-Class Multi-Label` (`100 Hz`)** | `I, II, V2` | `PTB-XL Fold 10` (`1,369 @0.35`) | `0.9738` | `92.11%` | `81.20%` | **`96.86%`** | **`3.14%`** |
| **`500 Hz ResNet-SE` (`Quadro P1000`)** | `I, II, V2` | `PTB-XL Fold 10` (`1,369 @0.25`) | `0.9773` | `92.18%` | `82.89%` | `96.23%` | `3.77%` |
| **`Mega-Hybrid 500Hz` (`4 CNN + 149 MB`)** | `I, II, V2` | `PTB-XL Fold 10` (`1,369 @0.50`) | **`0.9839`** | `94.01%` | `87.71%` | `96.75%` | `3.25%` |
| **`Cross-Cohort Mega-Hybrid`** | `I, II, V2` | `PTB-XL Fold 10` (`1,369 @Spec96`) | `0.9799` | `93.86%` | `88.67%` | `96.12%` | `3.88%` |
| **`Cross-Cohort Mega-Hybrid`** | `I, II, V2` | **External `ptbdb-test`** (`79`) | `0.9743` | **`94.94%`** | **`93.48%`** | **`96.97%`** | **`3.03%`** |
| **`4-Lead Hybrid` (`+ V5`)** | `I, II, V2, V5` | `PTB-XL Fold 10` (`1,369 @Spec96`) | `0.9813` | **`94.38%`** | `88.67%` | **`96.86%`** | **`3.14%`** |
| **`4-Lead` + `3-Lead` Stacked (`Hard Test`)** | `4-Lead` | `2,147` combined (`Fold 10 + ptbdb`) | `0.9338` | `85.79%` | `84.38%` | `86.18%` | `13.82%` |
| **Hardest Test: Heart-Disease-Only (No Healthy)** | `4-Lead` | `1,160` cardiac patients only | `0.8787` | `77.07%` | **`84.38%`** | `72.25%` | `27.75%` |
| **`T4 3-Model Ensemble` (Fair Single-Scan)** | `3L/4L` | `PTB-XL Fold 10` (`1,372 @0.35`) | `0.9749` | `91.18%` | `79.62%` | `96.23%` | `3.77%` |
| **`T4 3-Model Ensemble` (MI vs All, Fair)** | `3L/4L` | `PTB-XL Fold 10` (`2,055 @0.35`) | **`0.9403`** | `87.83%` | `79.62%` | `89.93%` | `10.07%` |
| **`T4 3-Model Ensemble` (Cardiac-Only, Fair)** | `3L/4L` | `1,145` cardiac patients only | **`0.8973`** | **`81.22%`** | `79.62%` | **`82.14%`** | **`17.86%`** |

### 6.3 Clinical Confounder (`STTC / CD / HYP`) False-Positive Reduction (`Fold 10`)
- **Initial `ami_vs_norm` model (`@0.50`):** `STTC = 61.2%` | `CD = 56.2%` | `HYP = 62.2%`.
- **After Hard-Negative Fine-Tuning (`@0.50`):** `STTC = 12.7%` | `CD = 15.5%` | `HYP = 16.7%`.
- **`Universal Ensemble` (`@0.50`):** **`STTC = 11.2%` | `CD = 12.5%` | `HYP = 13.5%`** (and at `@Spec96`: **`6.1% / 7.5% / 7.1%`**).

---

## 7. Market, Clinical Trials & IP / Patent Landscape

| System / Study | Form Factor & Operation | AMI / ACS Performance | Pricing & Model | Regulatory Status |
| :--- | :--- | :--- | :--- | :--- |
| **Apple / Samsung Watch** | Wristwatch (`1-Lead I`) | Misses `~29–36%` (`AFib` only) | `$299 – $799` | No AMI clearance |
| **`ACS WATCH II` (Trial)** | Watch (`3` leads: `I, III, V2`) | `81%` ischemia detection (`~79%` agreement) | `$400+` watch | Clinical trial |
| **`HeartBeam AIMIGo™`** | Pocket card (`3D VECG` → `12-Lead` for MD review) | `ALIGN-ACS`: `60.2%` ACS / `82.9%` STEMI / `81.8%` Spec (`0.865` AUC) | Concierge subscription `~$100/mo` (`$1,300+/yr`) | FDA cleared for Arrhythmia; MI under `Breakthrough` trials |
| **`EP4548841A1`** | Academic patent (Kaunas Univ.) | Echo State Network + PPG/ECG | Not commercialized | Patent application |
| **`Ischa` (Ours)** | **24/7 Wristband + Chest Touch (Offline AI)** | **`AUROC 0.9839` / `88.7%–93.5%` Sens / `96.1%–97.0%` Spec** | **`$45 – $65`** one-time | Hardware-ready prototype |

- **Patentability Assessment:** The broad concept (*wearable chest-touch ECG + AI for MI*) has prior art (`ACS WATCH`, `HeartBeam`, `EP4548841A1`). However, a **patent or utility model** can be pursued (e.g., via a university **TICO** office) focusing on the **specific embedded architecture and hardware embodiment** (dry-electrode geometry + automatic `1 → 3/4` lead escalation + single-chip offline `INT8 + IMU + SQI + Personal Baseline + 2-of-3` pipeline), keeping full PCB schematics confidential prior to filing.

---

## 8. Hardware Architecture, Wiring & Cost

### 8.1 `ESP32-S3` Sensor Architecture
- **MCU:** `ESP32-S3` (dual-core + Vector DSP + `4–16 MB` Flash for local ECG storage and `Personal Baseline` without a mobile app).
- **ECG AFE:** `MAX30001` (or `ADS1292R`) via **`SPI`** (`MOSI, MISO, SCLK, CS, INTB`) @ `500 Hz`, `24-bit`.
- **Optical Pulse (`PPG`):** `MAX30102` via **`I2C`** (`SDA, SCL`).
- **Motion (`IMU`):** `MPU6050 / BMI270` via **`I2C`** (`SDA, SCL`).
- **Sweat / Sympathetic Response (`EDA`):** `GSR Sensor` via **`ADC`** (`GPIO1`).
- **Dry Electrodes:** `316L` medical-grade stainless steel (`LA` bottom wrist, `RA` top bezel, chest contact on back for `V2` / `V5`).
- **Power & Electrical Safety:** Isolated **`3.7V LiPo`** via `TP4056` + `3.3V LDO` (zero mains connection during recording, following `IEC 60601-1` safety principles).

### 8.2 Estimated Cost
- **Mass Production (`1,000+` units BOM):** **`$24 – $28`** (including `ECG + PPG + EDA + IMU`) → retail **`$55 – $65`**.
- **Single Prototype (Egypt local modules):** **`1,700 – 2,500 EGP`**.

### 8.3 Post-Assembly Hardware Verification Plan
1. **Raw Signal Check:** Stream `MAX30001` wirelessly (BLE/Wi-Fi) to confirm crisp `P-QRS-T` morphology without `50 Hz` mains interference.
2. **Hardware-in-the-Loop (`HIL`):** Inject held-out `PTB-XL Fold 10` waveforms via `DAC` into `MAX30001` and verify `ESP32-S3` output parity and `~10.3 ms` latency against Python.
3. **Volunteer Pilot:** Validate dry-electrode recordings against a clinical ECG machine on healthy volunteers.

---

## 9. Repository & Deliverables Map

- **Core Package (`src/ami_detection/`):**
  - `data_loader.py` (`ami_vs_norm` & `mi_vs_all`, zero-leakage splits), `preprocessing.py` (`Zero-Phase`), `median_beat.py` (`149` `500 Hz` features), `train_cnn.py` (`ECG1DCNN`), `hybrid_fusion.py`.
  - `sqi.py` (`SQI Gate` + `Temperature Scaling`), `baseline_tracker.py` (`PersonalBaselineTracker`), `decision_engine.py` (`EdgeDecisionEngine`: `IMU + SQI + Baseline + 2-of-3`).
- **Key Scripts (`scripts/`):**
  - `run_pre_hardware_verification.py`, `train_hard_negative_finetune.py`, `train_multilabel_and_eval_all.py`, `train_500hz_gpu.py`, `build_peak_ensemble.py`, `download_ptbdb_external.py`, `run_external_ptbdb_validation.py`, `test_nonlinear_stack.py`, `train_4lead_v5_gpu.py`, `train_4lead_mi_vs_all_gpu.py`, `train_4lead_hard_benchmark.py`.
- **ESP32-S3 C99 Firmware Exports (`exports/esp32_s3/`):**
  - `cardioguard_lead_I_int8.h`, `cardioguard_reduced_3lead_int8.h`, `cardioguard_lead_I_hardneg_int8.h`, `cardioguard_reduced_3lead_hardneg_int8.h`, `firmware_manifest.json`.
- **Saved Models (`models/`):** All `.pt`, `.npz`, and `.joblib` artifacts including `cross_cohort_mega_hybrid.joblib`, `peak_500hz_mega_hybrid.joblib`, `wearable_4lead_500hz_resnet_best.pt`, and `wearable_4lead_500hz_mi_vs_all_best.pt`.
- **Tests (`tests/`):** `56 / 56` passing `pytest` tests (`test_pre_hardware_readiness.py` + data, preprocessing, median beat, metrics, and model tests).
- **Web App (`web-v1/`):** Bilingual EN/AR React + Vite + Tailwind + Framer Motion presentation deployed live at **https://ischa.vercel.app**.
- **Executive PDFs:** `ISCHA_ONE_PAGER.pdf`, `ISCHA_ONE_PAGER_AR.pdf`, `ISCHA_VS_HOSPITAL_AR.pdf`, `ISCHA_ROADMAP_AR.pdf`, `PROJECT_PROPOSAL.pdf`, `PROJECT_SUMMARY.pdf`, `INVESTOR_PITCH_HIGHLIGHTS.pdf`.

---

## 10. Future Roadmap (Path to `93%–96%` Sensitivity & `< 4%` FPR)

1. **Flash `ESP32-S3` Firmware & Run `HIL` Tests** with `MAX30001 + MAX30102 + GSR + IMU`.
2. **Free Cloud GPU Training on `Kaggle Notebooks`** using **`MIMIC-IV-ECG`** (`~800k` Troponin-linked ECGs) once `PhysioNet Credentialed Access` is approved.
3. **Collect Real Longitudinal Dry-Electrode Data** from the prototype to train a **`Siamese Delta-ECG`** model fused with `PPG + EDA`, targeting **`93%–96%` sensitivity** with **`2%–4%` false alarms** even among chronic cardiac patients in daily life.

---

> **Clinical Disclaimer:** **Ischa** is an educational research prototype and early screening decision-support tool. It is **not** a cleared medical device and does not replace hospital 12-lead ECG diagnosis, troponin testing, or emergency medical care.
