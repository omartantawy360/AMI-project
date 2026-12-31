# Ischa v4 — CardioGuard Band

[![Ischa v4 CI](https://github.com/omartantawy360/AMI-project/actions/workflows/ci.yml/badge.svg)](https://github.com/omartantawy360/AMI-project/actions/workflows/ci.yml)

**Offline-first wearable Acute Myocardial Infarction (AMI) screening research prototype** targeting `ESP32-S3` (`4-Lead I, II, V2, V5 @ 500 Hz` + `1-Lead I` wrist tier; `MAX30001` ECG + `MAX30102` PPG + `MPU6050` IMU).

> ### ⚠️ Critical Medical & Scientific Disclaimer
> **This repository is an educational research prototype (`Pre-Hardware Stage`) and is NOT a certified medical device.**
> - It must **never** be used for clinical diagnosis, treatment, or ruling out a heart attack.
> - **10–15% of NSTEMI** cases have a normal 12-lead ECG and require **high-sensitivity Troponin** blood testing.
> - All reconstructed `Virtual 12-Lead` strips carry the mandatory tag `VIRTUAL_NOT_FOR_INTERVENTION`.

---

## Verified Metrics (`PTB-XL Fold 10` & External `ACS/OMI DSA`)

All numbers are sourced strictly from [reports/metrics/metrics_manifest.json](reports/metrics/metrics_manifest.json) and enforced by `scripts/sync_manifest.py --check`.

| Module / Layer | INT8 Size | Held-Out Test Performance |
|---|---:|---|
| **10-Teacher Council** (server only) | — | `AMI/Norm 0.9806` · `MI/All 0.9417` · `ACS/OMI 0.8670` |
| **Stage2-4L Chest** (`I, II, V2, V5`) | `324.41 KB` | `AMI/Norm 0.9786` (`Δ=0.00017`) · `MI/All 0.9373` · `Cardiac 0.8859` · `ACS/OMI 0.8587` |
| **Stage1-Wrist 1L** (`Lead I`) | `323.19 KB` | `AMI/Norm 0.9144` · `MI/All 0.8154` · `2-Tier AUROC 0.8955` |
| **Multimodal Cath Lab** (`ACS/OMI DSA`) | `+1.46 KB` | `STEMI 95.24%` (200/210) · `NSTEMI 73.54%` (139/189) |
| **Personal Baseline + Conformal `α=0.02`** | `32.1 + 0.72 KB` | `[0.2365, 0.7398]` → `AMI/N`: **Sens `96.99%` / FPR `0.32%`** (`Ret 5.61%`) · `MI/All`: **FPR `1.11%`** · `Cardiac`: **FPR `2.15%`** |
| **Real Same-Patient (`n=355`, `37+/318-`)** | — | `AUROC 0.9152` · `Sens 90.91%` · `FPR 6.87%` · `Retake 28.17%` |
| **Culprit Artery** (`LAD / RCA / LCx / VF_VT`) | `~9.5 KB` | `LAD 0.8179` · `RCA 0.8003` · `LCx 0.7414` · `VF/VT 0.7166` (silent ER note only) |
| **Arrhythmia Co-Screen** (`4 classes`) | `9.52 KB` | **Macro INT8 `0.9230`** — `AFib 0.9274` · `Tachy 0.9689` · `Brady 0.9263` · `Conduction 0.8692` |
| **Virtual 12-Lead** (web/mobile companion) | `1.08 MB` | Mean precordial `r = 0.9475` (`V1 0.937`, `V3 0.934`, `V4 0.952`, `V6 0.966`) |
| **Dry-Electrode Noise + Tightened SQI** | — | `Clean/24/18 dB`: `89.78%` pass (`FPR ≈1.1%`) · `6 dB`: `33.48%` reject · `0 dB`: **`100.0%` reject** |

---

## Architecture

```mermaid
flowchart LR
    A["4-Lead ECG (500 Hz)\n+ IMU + PPG"] --> B["IMU & Tightened SQI\nGates"]
    B --> C["Stage2-4L INT8\n(324 KB)"]
    C --> D["Personal Baseline\n+ Conformal α=0.02"]
    C --> E["Culprit Artery &\nArrhythmia Heads"]
    D --> F["Dynamic Triage\nOMI + PAT + Safety"]
    E --> F
    F --> G["1D Grad-CAM +\nER Handoff QR / FHIR"]
```

Key entrypoints:
- **Unified Python pipeline:** `src/ami_detection/pipeline_v4.py` (`IschaV4Pipeline.from_headers()`)
- **Pure C99 zero-malloc engine:** `firmware/esp32_s3/main/ischa_inference_v4.h`
- **C99 INT8 headers:** `exports/esp32_s3/*.h`
- **Web showcase, 14-beat Morph Keynote & 5-case Judge Sandbox:** `web-v1/` (`/presentation`, `JudgeSandboxSection.tsx`, `GradCamViewer.tsx`, `FeatureAtlasSection.tsx`)
- **Legacy v1–v3 documents:** archived under `archive/legacy_v1_v3/`

---

## Quickstart

### 1. Run tests & manifest verification
```powershell
.\.venv\Scripts\python.exe scripts/sync_manifest.py --check
.\.venv\Scripts\python.exe scripts/verify_c99_parity_v4.py --n-samples 4
.\.venv\Scripts\python.exe -m pytest -q tests/test_c99_and_manifest_v4.py tests/test_p1_clinical_xai_noise.py tests/test_p2_pat_shock.py tests/test_p2_er_handoff.py tests/test_pipeline_v4_e2e.py
```

### 2. Run the local live demo server (zero `.pt` / PTB-XL required)
```powershell
.\.venv\Scripts\python.exe scripts/live_demo_server.py
# Open http://127.0.0.1:8050
```

### 3. Run with Docker (1 command)
```powershell
docker build -t ischa-v4-demo .
docker run --rm -p 8050:8050 ischa-v4-demo
```

### 4. Build the web app
```powershell
cd web-v1
npm ci
npm run build
```

---

## Honest Limitations
1. **Pre-hardware stage:** All metrics are retrospective on gel-electrode datasets (`PTB-XL`, `ACS/OMI DSA`); physical `ESP32-S3` + `316L` dry-electrode trials are next (`P2`).
2. **Longitudinal subset (`n=355`):** Real same-patient pairs show `FPR 6.87%` / `Retake 28.17%` (reported separately from simulated-drift full-set figures).
3. **Troponin ceiling:** `NSTEMI` ECG-only recall is `73.54%` — the system never reassures users as "normal/healthy".
4. **Heuristic layers (`OMI`, `PAT`, `ST-Trend`):** Unit-tested on numeric features; raw sensor feature-extractor integration occurs in `P2`.
5. **No v4 on-chip latency claim yet:** Native `ESP32-S3` (`esp-dl`) latency will be reported only after physical measurement.
