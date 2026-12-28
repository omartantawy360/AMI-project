# Ischa v4 — ESP32-S3 Firmware (ESP-IDF)

Ready-to-build scaffold for the **Ischa v4 (CardioGuard Band)** offline screening pipeline on `ESP32-S3`.

## Build & Flash

```bash
cd firmware/esp32_s3
idf.py set-target esp32s3
idf.py build
idf.py -p <COM_PORT> flash monitor
```

## Included Headers (from `../../exports/esp32_s3/`)

| Header | Weight Size | Role |
|---|---|---|
| `cardioguard_stage2_chest_4lead_v4_int8.h` | `324.4 KB` | 4-Lead (`I, II, V2, V5`) core CNN |
| `cardioguard_stage1_wrist_1lead_v4_int8.h` | `323.2 KB` | 1-Lead (`I`) wrist pre-screen |
| `ischa_personal_delta_v3_int8.h` | `32.1 KB` | Personal Baseline Delta (`128-d` NVS vector) |
| `ischa_culprit_artery_v4_int8.h` | `9.5 KB` | `LAD / RCA / LCx + VF/VT` head |
| `ischa_arrhythmia_coscreen_v4_int8.h` | `9.5 KB` | `CONDUCTION` (`LBBB/RBBB/AVB`) head |
| `ischa_multimodal_fusion_v4.h` | `1.46 KB` | Contextual fusion (`Age/Sex/HR/RMSSD/ST40-80`) |
| `ischa_conformal_gate_v4.h` | `0.72 KB` | Conformal Gate (`α=0.02: [0.2365, 0.7398]`) |
| `ischa_dynamic_triage_v4.h` | `< 2 KB` | `ST-Trend (dST/dt)` + `Severity Grade 0–3` |

Total model weights: **~701 KB** (< 9% of a standard 8 MB `ESP32-S3` flash).

## Next Hardware Wiring Steps
1. Attach SPI driver for **MAX30001** (4-Lead ECG @ 500 Hz) and I2C drivers for **MAX30102** (PPG) + **MPU6050** (IMU).
2. Bind `espressif/esp-nn` SIMD `Conv1D` / `Linear` kernels to the INT8 arrays in `exports/esp32_s3/`.
3. Benchmark on-device latency (`target < 40 ms` per inference) and calibrate SQI thresholds on dry `316L` electrodes.
