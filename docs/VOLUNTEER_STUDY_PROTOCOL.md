# Draft Volunteer Study Protocol — Pre-P2 Dry-Electrode Validation

> **Status:** Draft planning document (`Pre-Hardware Stage`). **Do NOT begin human data collection** until written approval from the relevant ethics committee / Institutional Review Board (IRB) and informed consent forms are obtained.

---

## 1. Objective
Validate signal quality (`SQI`), heart rate (`HR`), `HRV (RMSSD/SDNN)`, and `ST` morphology agreement between the **CardioGuard Band (`ESP32-S3` + `MAX30001` + `MAX30102` + `MPU6050` + `316L` dry electrodes)** and a cleared reference hospital/research ECG monitor.

## 2. Cohort & Inclusion / Exclusion
- **Target Sample Size:** `20–30` healthy adult volunteers (ages `18–65`) in Phase P2a.
- **Exclusion Criteria:** Known acute chest pain/ACS symptoms, implanted pacemaker/ICD, severe skin irritation at wrist/chest contact sites, or inability to provide informed consent.
- **Safety Rule:** This is a **non-interventional observational study**. Any incidental abnormal ECG finding triggers immediate referral to standard medical evaluation.

## 3. Capture Protocol (Per Volunteer)
1. **Resting Baseline (`2 min`):** Seated quietly; simultaneous 4-lead dry-electrode capture (`I, II, V2, V5 @ 500 Hz`) + reference ECG.
2. **Repeat Baseline Capture (`30 min` later):** Re-measure to compute **real dry-electrode same-patient drift** and evaluate `Personal Baseline v4` retake rate.
3. **Controlled Motion Artifacts (`30s` each):**
   - Wrist typing / light arm raise (verifies `MPU6050` IMU rest gate: `std_g ≤ 0.04`, `peak_delta_g ≤ 0.15`).
   - Loose dry-electrode lift (verifies `MAX30001` lead-off detection & tightened `SQI` rejection).
4. **PPG + ECG Coupling (`1 min`):** Simultaneous `MAX30102` PPG to verify physiological `PAT` detection (`80–450 ms`).

## 4. Planned Statistical Analysis
- **Agreement:** `Bland-Altman` plots (bias + 95% limits of agreement) for `HR (bpm)`, `RMSSD (ms)`, and `ST60 (mV)` vs. reference ECG.
- **SQI Performance:** Acceptance rate under clean rest vs. rejection rate under controlled motion/poor-contact segments.
- **Latency Benchmarking:** Measure and report true on-chip `ESP32-S3` (`esp-dl`) inference latency (`ms`), peak SRAM, and active power (`mA`).

## 5. Data Privacy & Storage
- All recordings assigned anonymous participant IDs (`SUBJ-001..030`) with no names or contact details stored alongside waveforms.
- Stored encrypted offline; retained per IRB approval policy.
