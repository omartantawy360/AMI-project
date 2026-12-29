# ischa (CardioGuard Band) — Presentation Master Brief

> **Tagline:** Early Heart Attack Screening. From Wrist to Chest.  
> **Project Type:** Edge-AI Wearable Medical Screening Prototype (Research & Educational Decision-Support)  
> **Live Demo:** `https://ischa.vercel.app`  
> **Repository:** `https://github.com/omartantawy360/AMI-project`

---

## 1. The Clinical Problem ("Time is Muscle")
- **Pre-Hospital Mortality:** Roughly **50% of all heart attack (AMI) deaths** happen before the patient ever reaches the hospital.
- **Patient Decision Delay:** Typical patients wait **1.5 to 3+ hours** before seeking emergency care, mistaking early ischemia for fatigue, indigestion, or muscle pain.
- **The 20-Minute Window:** Irreversible myocardial necrosis begins within **~20 minutes** of coronary occlusion. Saving time in the first 20–60 minutes directly preserves heart muscle.
- **The Smartwatch Blind Spot:** Standard consumer smartwatches only measure **Lead I (single-lead)** on the wrist. They are **blind to the chest** (anterior ST-elevation) and cannot reliably screen for acute myocardial infarction (AMI).
- **Silent & Atypical AMI:** Elderly patients, diabetics, and women often present with atypical symptoms (unexplained fatigue, mild dyspnea, jaw/back discomfort, or epigastric pain) rather than classic crushing chest pain.

---

## 2. The Solution: ischa (CardioGuard Band — Model CG-01)
An **offline, wearable 3-lead Edge-AI cardiac screening band** (`46mm × 22mm`, `316L` brushed stainless-steel bezel, `$45–$65` target hardware BOM) that brings hospital-grade ST-elevation screening from the wrist to the chest in **45 seconds**, with **zero cloud dependency**.

### Two-Stage Adaptive Screening Protocol
1. **Stage 01 — 30s Wrist Scan (Lead I):**
   - Touching the brushed `316L` stainless-steel bezel completes **Lead I** at **500 Hz**.
   - Filtered through a **Zero-Phase 0.5–40 Hz Butterworth** pipeline + **SQI (Signal Quality Index) Gate** + IMU motion check.
   - **80.2%** of scans are resolved **instantly** on Lead I.
2. **Stage 02 — 15s Chest Escalation (3-Lead: I, II, V2):**
   - Only ambiguous gray-zone scans (**19.8%**) trigger a silent haptic vibration prompting the user to flip the band **180°** and press the rear **V2 bare-skin chest electrode ring** against the chest.
   - This unlocks **3-lead (I, II, V2)** coverage for **anterior & inferior AMI** detection.

---

## 3. How the AI Model Detects a Heart Attack
- **Input Signal:** Raw **500 Hz** multi-lead ECG (not just heart rate/BPM).
- **Clinical Features Learned:**
  - **ST-Segment Elevation / Depression** (primary signature of acute ischemia/infarction).
  - **Hyperacute T-waves & T-wave Inversion** (early ischemic changes).
  - **Pathological Q-waves** & beat-to-beat morphological shifts.
- **Continuous Pre-Scan Guard:** Built-in **MAX30102 optical PPG** sensor tracks resting HR, HRV drops, and arrhythmias continuously on the wrist to prompt a 30s ECG scan early.
- **Future Research Direction (Phase 2):** Training on continuous longitudinal telemetry (e.g., MIMIC-IV Waveform / European ST-T) to detect sub-clinical pre-symptomatic patterns (such as Micro T-Wave Alternans and early J-point drift) **5–15 minutes** before noticeable symptoms.

---

## 4. Hardware & Edge-AI Architecture
- **MCU / Edge Silicon:** **ESP32-S3** (dual-core, offline INT8 inference — no Wi-Fi/cloud required).
- **Model Footprint:** **589 KB** quantized INT8 TFLite model.
- **Tensor Arena:** **< 96 KB** RAM.
- **Inference Latency:** **10.33 ms** per scan on-device.
- **Sensors & Enclosure:**
  - Front: `316L` brushed stainless-steel Lead I dry electrode bezel + recessed OLED + sapphire crystal.
  - Rear: Concentric `316L` V2 chest dry-electrode ring + **MAX30102 PPG** optical sensor + gold pogo charging pins.
  - Side: Tactile dry-electrode bar.
- **Target Hardware BOM:** **$45 – $65** (making early AMI screening accessible outside hospitals).

---

## 5. Validation & Benchmarks
- **Training Dataset:** **PTB-XL** (21,799 clinical 12-lead ECG records, zero-leakage patient-stratified split).
- **Internal Validation (PTB-XL Fold 10):** **98.39% AUROC**.
- **External Validation Sensitivity:** **93.48% External Sensitivity**.
- **Software & Pipeline Verification:** **56/56 Pytest passing**.

---

## 6. Key Differentiators (Why ischa Wins)
| Feature | Consumer Smartwatch | Hospital 12-Lead ECG | **ischa (CG-01)** |
| :--- | :--- | :--- | :--- |
| **Leads** | 1-Lead (Lead I only) | 12-Lead | **3-Lead (I, II, V2)** |
| **AMI / Chest Coverage** | Blind to chest (V2) | Full diagnostic | **Anterior & Inferior AMI Screening** |
| **Location & Time** | Anywhere, anytime | Hospital only (1.5–3h delay) | **Anywhere, 30s–45s** |
| **Connectivity** | Requires phone/cloud | Wired / clinical cart | **100% Offline (10.33 ms INT8)** |
| **Target Cost** | $250 – $800+ | $2,000 – $15,000+ | **$45 – $65 BOM** |

---

## 7. Clinical Disclaimer
> *ischa is an educational research prototype and early screening decision-support tool. It is not a cleared medical device and does not replace hospital 12-lead ECG diagnosis, troponin testing, or emergency medical care.*
