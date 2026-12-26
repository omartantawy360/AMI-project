# Ischa — ESP32-C3 Super Mini + MAX30102 (Stage 1 PPG PoC)

Starter firmware using **`sparkfun/SparkFun_MAX3010x_Sensor_Library`** to test Stage-1 optical heart-rate & HRV screening on your existing `ESP32-C3 Super Mini + MAX30102`.

## 4-Wire Wiring Table

| MAX30102 Pin | ESP32-C3 Super Mini Pin | Notes |
| :---: | :---: | :--- |
| `VIN` | `3V3` | Do **not** connect to 5V if board lacks 3.3V regulator |
| `GND` | `GND` | Common ground |
| `SDA` | `GPIO 8` | I2C Data |
| `SCL` | `GPIO 9` | I2C Clock |

## Build & Flash (PlatformIO)

```powershell
cd firmware/esp32_c3_ppg_poc
pio run -t upload
pio device monitor -b 115200
```

## Serial Output (JSON telemetry @ 1 Hz)

```json
{"ir":104283,"contact_ok":true,"hr_bpm":74.2,"rmssd_ms":38.6,"stage1_trigger":false}
```

- `contact_ok`: Finger/skin contact SQI check (`ir > 50000`).
- `rmssd_ms`: Rolling beat-to-beat HRV metric (16-beat window).
- `stage1_trigger`: Fires when HR > 115 bpm, HR < 45 bpm, or RMSSD drops below 12 ms (prompts Stage-2 4-Lead ECG scan on the production `ESP32-S3` band).
