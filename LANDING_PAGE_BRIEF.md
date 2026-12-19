# CardioGuard Band — Project Information & Content Brief

> **Purpose of this file:** Pure product, clinical, technical, hardware, and business information for **CardioGuard Band**.

---

## 1. Product Overview & Target Audience
- **Product Name:** **CardioGuard Band**
- **Category:** Biomedical Edge-AI Wearable / Early Heart Attack (AMI) Screening Wristband
- **Target Audience:**
  - **B2C:** High-risk cardiac patients (diabetes, hypertension, post-MI, smokers) & elderly (55+) living alone.
  - **B2B:** Rural clinics, telemedicine networks, health insurers, and competition judges / healthcare investors.

---

## 2. Core Value Proposition & Key Metrics
- **Validation Status:** `Edge-AI Cardiac Screening • Validated on PTB-XL (1,369 Held-Out Records)`
- **Core Statement:**
  **Detect Heart Attacks in Seconds — Right From Your Wrist.**
- **Summary:**
  CardioGuard Band combines medical-grade ECG sensing, Zero-Phase signal processing, and a **589 KB Edge-AI model** to screen for Acute Myocardial Infarction (AMI) offline in **10.3 ms** — at **7x lower cost** than commercial smartwatches.
- **Headline Performance Metrics:**
  - **`0.9839` AUROC** (`Mega-Hybrid 500Hz`, `93.8%–94.0%` Accuracy on `PTB-XL Fold 10`)
  - **`88.7%–93.5%` Sensitivity** (`88.7%` on `PTB-XL Fold 10` / `93.5%` on external `ptbdb`)
  - **`96.1%–97.0%` Specificity** (Only `3%–3.9%` False Alarms; `STTC/CD/HYP` FPR cut from `~60%` to `11.2%–13.5%`)
  - **`10.3 ms` Latency** (Offline On-Device `ESP32-S3`, `589 KB INT8`)
  - **`$45–$55` Target Price** (`~$22` BOM)

---

## 3. The Problem Section ("Time is Muscle")
- **Section Title:** Why Every Minute Outside the Hospital Costs Lives
- **Key Epidemiological Facts (WHO / AHA):**
  - **9.5 Million** deaths/year globally from Ischemic Heart Disease (#1 global killer).
  - **~50% of AMI deaths** happen **pre-hospital** within the first "Golden Hour."
  - **20 Minutes:** Irreversible heart muscle cell death begins just 20 minutes after coronary occlusion.
  - **+7.5% Mortality:** Every 30-minute treatment delay increases 1-year mortality by ~7.5%.
  - **The Smartwatch Gap:** Commercial watches ($400+) only screen for Atrial Fibrillation (AFib) using single-lead wrist ECG (`Lead I`), missing **~29–36%** of inferior and anterior heart attacks.

---

## 4. How It Works (4-Step Interactive Flow)
- **Section Title:** The Multi-Tier Adaptive Protocol (Wrist Convenience Meets Chest Accuracy)
1. **Step 1 — Silent Background Guard (`IMU + PPG`):**
   Motion (`IMU`) and optical pulse (`PPG`) sensors monitor rest state and pulse anomalies 24/7 with minimal battery drain.
2. **Step 2 — 30-Second Wrist Scan (`Lead I`):**
   Touch the stainless-steel bezel for 30s. Zero-Phase filtering (`0.5–40 Hz`) preserves true `ST-segment` & `J-point` morphology. **80.2% of cases are resolved instantly on the wrist.**
3. **Step 3 — 15-Second Chest Touch Escalation (`V2`):**
   Only when results fall in the ambiguous gray zone (**19.8% of cases**), the band prompts: *"Hold the band against your chest for 15 seconds"* — unlocking 3-lead heart coverage (`I, II, V2`).
4. **Step 4 — Instant Edge-AI Decision & SOS:**
   On-device `1D-CNN + 500 Hz J-Point Fusion` evaluates risk using a medical safety threshold (`0.30`) and sends GPS SOS + ECG PDF report to family or emergency responders via BLE 5.0.

---

## 5. Core Technology & Technical Differentiators
1. **Zero-Phase DSP (`θ(ω) = 0`):** Forward-backward Butterworth filtering (`filtfilt`) prevents phase distortion of the `J-point` and `ST-segment`.
2. **500 Hz Hybrid Fusion (`0.9823 AUROC`):** Combines `1D-CNN` deep waveform embeddings with `149` engineered `Median Beat` clinical features (`J+40/60/80ms`, `ST slope`, `T/R ratio`).
3. **TinyML Edge-First (`589 KB INT8`):** Runs completely offline on an `ESP32-S3` + `MAX30001 / ADS1292R` 24-bit ECG AFE in `10.33 ms`. Zero cloud dependency.
4. **Explainable AI (`1D Grad-CAM`):** Visual saliency maps prove the AI attends directly to `QRS` and ischemic `ST-T` segments — not noise.
5. **Noise-Resilient (`0.9711 AUROC @ 5 dB SNR`):** Stress-tested against motion artifacts, baseline wander, and muscle EMG noise.
6. **Zero-Leakage & External Scientific Rigor:** Validated on official **PTB-XL v1.0.3** (`21,799` records, `18,869` patients; held-out `Fold 10` `1,369` / `2,050` records) **and** external **PhysioNet `ptbdb`** (`302` records: `93.5%` Sens / `97.0%` Spec), protected by `IMU + SQI + Personal Baseline + 2-of-3` gating and `56/56` passing `pytest` checks.

---

## 6. Verified Benchmark Comparison Table
| Solution | Leads | AMI Sensitivity | Specificity | Retail Cost | Offline Edge-AI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hospital 12-Lead ECG** | 12 Leads | 87.2% (1D-CNN) | 96.8% | $15,000+ | Stationary |
| **Apple / Samsung Watch** | 1 Lead (`I`) | Misses ~29–36% (AFib only) | N/A for AMI | $400+ | No AMI clearance |
| **CardioGuard (Wrist → Chest Hybrid)** | Adaptive `1 → 3` | **83.4%** (80% wrist-only) | **96.0%** | **$45–$55** | **Yes (10.3 ms)** |
| **CardioGuard (Full 3-Lead Fusion)** | 3 Leads (`I, II, V2`) | **90.8%** (`92.3%` 12-L) | **94.8%–97.8%** | **$45–$55** | **Yes (589 KB)** |

---

## 7. Target Users & Pricing / Business Model
- **Target User Segments:**
  - *High-Risk Patients:* Diabetes, hypertension, coronary artery disease, post-MI recovery.
  - *Seniors Living Alone:* Automatic GPS + ECG alert to family & doctors.
  - *Rural Clinics & Telemedicine (B2B):* Low-cost chest-pain triage before ambulance dispatch.
- **Pricing & Business Model:**
  - **Hardware Device:** **$45 – $55** retail (`~$22` mass BOM, `~48%` realistic gross margin) — 7x more affordable than premium smartwatches.
  - **Companion App (Freemium SaaS):** Free local offline SOS alerts; **$3–$5/month** optional tier for cloud ECG history, family monitoring, and cardiologist review.
  - **B2B Partnerships:** Bulk licensing for telemedicine networks, clinics, and cardiac health insurers.

---

## 8. Safety & Regulatory Compliance
- **Electrical Safety:** Powered strictly by an isolated `3.7V` LiPo battery (`IEC 60601-1` principles, zero mains connection) with Hardware-in-the-Loop (`HIL`) DAC verification.
- **Clinical Disclaimer (Required):** CardioGuard Band is an educational research prototype and early screening/decision-support alert tool. It is **not** a replacement for hospital 12-lead ECG diagnosis or emergency medical care.
