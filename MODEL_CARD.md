# Model Card — ischa v4 (CardioGuard Band)

**Version / Manifest:** `v4.1-conformal002` ([`reports/metrics/metrics_manifest.json`](reports/metrics/metrics_manifest.json))  
**Stage:** Educational Research Prototype (`Pre-Hardware Stage`)  
**Target Hardware:** `ESP32-S3` (`4-Lead I, II, V2, V5 @ 500 Hz` + `1-Lead I` wrist tier; zero-malloc C99)

---

## 1. Intended Use & Out-of-Scope Uses
- **Intended Use:** Offline-first research & early-screening decision-support prototype evaluating whether 4-lead wearable ECG + personal baseline deltas can flag high-risk Acute Myocardial Infarction (`AMI`) patterns while suppressing false alarms.
- **Strictly Out-of-Scope:**
  - Clinical diagnosis, intervention, or ruling out `STEMI` / `NSTEMI` / `OMI`.
  - Replacing hospital 12-lead ECG or **high-sensitivity Troponin** blood testing.
  - Deploying without physical `ESP32-S3` HIL benchmarking, ethics approval, and regulatory clearance.
  - Acting on reconstructed `Virtual 12-Lead` strips (always tagged `VIRTUAL_NOT_FOR_INTERVENTION`).

---

## 2. Training & Evaluation Data (Zero Patient Leakage)
- **Primary Split (`PTB-XL`):** Official patient-stratified split — Folds `1–8` Train, Fold `9` Calibration (temperature scaling `T = 1.373191` & conformal quantiles), Fold `10` Held-Out Hidden Test (`n = 2,055`).
- **External Catheterization Cohort (`ACS/OMI DSA`):** `210` cath-confirmed `STEMI` / `189` cath-confirmed `NSTEMI` (zero patient overlap with `PTB-XL`).
- **Pretraining / Companion Loaders:** `CODE-15%`, `CinC 2021`, `Chapman-Shaoxing`, `SPHDB`.

---

## 3. Model Family & Verified Held-Out Performance

| Module | Format / Size | Primary Held-Out Metrics |
|---|---:|---|
| **10-Teacher Council** (server-only distillation) | FP32 | `AMI/Norm 0.9806` · `MI/All 0.9417` · `ACS/OMI 0.8670` |
| **Stage2-4L Chest** (`I, II, V2, V5`) | `324.41 KB INT8` | `AMI/Norm 0.9786` (`ΔAUROC = 0.00017`) · `MI/All 0.9373` · `Cardiac 0.8859` · `ACS/OMI 0.8587` |
| **Stage1-Wrist 1L** (`Lead I`) | `323.19 KB INT8` | `AMI/Norm 0.9144` · `MI/All 0.8154` · `2-Tier AUROC 0.8955` (`45.2%` escalated) |
| **Multimodal Fusion** (`12 features`) | `+1.46 KB` | External Cath: `STEMI 95.24%` (`200/210`) · `NSTEMI 73.54%` (`139/189`) |
| **Personal Baseline (128-d) + Conformal `α=0.02`** | `32.1 + 0.72 KB` | `[0.2365, 0.7398]` → `AMI/N`: **Sens `96.99%` / FPR `0.32%`** (`Ret 5.61%`) · `MI/All`: **FPR `1.11%`** · `Cardiac`: **FPR `2.15%`** |
| **Real Same-Patient Subset (`n=355`, `37+/318-`)** | — | `AUROC 0.9152` · `Sens 90.91%` · `FPR 6.87%` · `Retake 28.17%` |
| **Culprit Artery Head** | `~9.5 KB INT8` | `LAD 0.8179` · `RCA 0.8003` · `LCx 0.7414` · `VF/VT 0.7166` (silent ER note only; `Spec 44.7%`) |
| **Arrhythmia Co-Screen (`4 classes`)** | `9.52 KB INT8` | **Macro `0.9230`** — `AFib/AFLT 0.9274` · `Tachy 0.9689` · `Brady 0.9263` · `Conduction 0.8692` |
| **Virtual 12-Lead** (companion app) | `1.08 MB` | Mean precordial `r = 0.9475` (`V1 0.937`, `V3 0.934`, `V4 0.952`, `V6 0.966`) |
| **Tightened Dry-Electrode SQI** | C99 / Python | `Clean/24/18 dB`: `89.78%` pass (`FPR ≈ 1.1%`) · `6 dB`: `33.48%` reject · `0 dB`: **`100.00%` reject** |

---

## 4. Rejected Experiment (Zero Cherry-Picking)
- **`HARD-NEG` Retrain Rejected:** Degraded all four benchmarks (including Real `n=355`: `0.9152 → 0.9139`). Original `Personal Baseline v4` was retained.

---

## 5. Honest Limitations & Safety Mitigations
1. **Pre-Hardware Gel-Electrode Data:** Real `316L` dry-electrode human testing occurs in `P2` ([`docs/VOLUNTEER_STUDY_PROTOCOL.md`](docs/VOLUNTEER_STUDY_PROTOCOL.md)).
2. **Real Same-Patient Gap (`n=355`):** Higher FPR (`6.87%`) and retake rate (`28.17%`) vs. full-set simulated drift; targeted in `v5` via `MIMIC-IV-ECG` + EMA baseline.
3. **Biological Troponin Ceiling (`NSTEMI 73.54%`):** Green `L0` always outputs `NO_CLEAR_AMI_TROPONIN_WARN` — never "Healthy".
4. **4-Lead Coverage & `VF/VT` Specificity:** Lacks posterior `V7–V9` (`LCx 0.7414`); `VF/VT` (`Spec 44.7%`) is restricted to a silent ER note to prevent alarm fatigue.
5. **Heuristic Layers (`OMI`, `PAT`, `ST-Trend`) & Latency:** Unit-tested digitally; raw sensor feature coupling and physical `ESP32-S3` latency (`ms`) will be measured and published only in `P2`.

See [`docs/SAFETY_RISK_FMEA.md`](docs/SAFETY_RISK_FMEA.md) for the full risk matrix.
