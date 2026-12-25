# Ischa (CardioGuard) — ESP32-S3 Firmware Skeleton

This directory provides a **PlatformIO** skeleton ready to integrate the quantized `INT8` model headers from `../../exports/esp32_s3/`.

## Build
```bash
cd firmware/esp32_s3
pio run
```

## Notes
- Pin definitions are in `include/pin_config.h`. Verify them against your actual `ESP32-S3` devkit / PCB revision before wiring.
- The quantized inference kernel (Conv1D / BatchNorm / ReLU / FC) needs to be connected to the exported `cg_lead_I_hn_*` and `cg_reduced_3lead_hn_*` arrays once your target sensor drivers (`MAX30001` or `ADS1292R`) are verified on hardware.
