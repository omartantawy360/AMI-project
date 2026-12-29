# Ischa v4 — BLE GATT & Companion App Protocol Specification

> **Target:** Companion mobile app (`Flutter` / `React Native`) ↔ `ESP32-S3` wearable (`CardioGuard Band`).
> **Security:** BLE bonding with LE Secure Connections (`MITM` numeric comparison) + encrypted payloads.

## 1. Custom GATT Service & Characteristics

- **Primary Service UUID:** `7a9c0001-3b4e-4f1a-9d2c-15c4a0000001` (`Ischa CardioGuard Service`)

| Characteristic | UUID | Properties | Payload / Purpose |
|---|---|---|---|
| **Device Status** | `...0002` | `Read, Notify` | 8-byte status frame: `[fw_major, fw_minor, battery_pct, baseline_ready, alert_level, sqi_pct, consec_retakes, flags]` |
| **Baseline Onboarding Control** | `...0003` | `Write, Notify` | Commands: `0x01=START_SCAN`, `0x02=COMMIT_EMA_BASELINE`, `0x03=RESET_BASELINE` |
| **ER Handoff Packet Stream** | `...0004` | `Read, Notify` | Chunked UTF-8 JSON (`schema: ischa.er_handoff.v1`) framed with header + `CRC-16/CCITT` |
| **Waveform Stream (Optional)** | `...0005` | `Notify` | Downsampled 4-lead ECG (`int16`, `mV × 1000`) for companion app `Virtual 12-Lead` & `Grad-CAM` display |
| **Time Sync** | `...0006` | `Write` | 8-byte Unix UTC epoch (`uint64_t` LE) for timestamping stored events |

## 2. MTU Chunking & Framing (`ER Handoff Stream`)

Supports default `20-byte` payload or negotiated `244-byte` MTU:

```text
[seq_idx: uint8] [total_chunks: uint8] [payload_len: uint8] [payload: N bytes] [crc16_le: uint16]
```

- Receiver verifies `CRC-16/CCITT` per chunk; requests retransmit on mismatch via control characteristic (`0x10 + seq_idx`).
- Maximum packet size: `4096 bytes` (typical compact `ischa.er_handoff.v1` JSON is `< 900 bytes`, ~4 chunks at 244-byte MTU).

## 3. Guided Multi-Scan `EMA` Baseline Onboarding

1. App verifies `IMU stationary` + `SQI pass` across **3–5 resting scans** (user seated, no acute symptoms).
2. Device extracts 128-float embedding `e_k` for each clean scan.
3. Device computes Exponential Moving Average (`EMA`, `α = 0.40`):
   ```text
   b_0 = e_0
   b_k = (1 - α) * b_{k-1} + α * e_k
   ```
4. Final `b` (`512 bytes` = `128 × float32`) is stored in **Encrypted NVS** (`nvs_flash` with AES-256 XTS partition key).

## 4. Offline Event Ring Buffer (`LittleFS`)

- Stores the **last 10 high-risk events** (`alert_level >= 2`):
  - `/events/evt_00.bin` .. `/events/evt_09.bin` (raw 4-lead `int16` 10s snapshot + JSON handoff metadata).
  - Oldest event overwritten only after successful sync acknowledgement or ring wrap.
- Mandatory tags preserved end-to-end: `VIRTUAL_NOT_FOR_INTERVENTION` and `Troponin` warning.
