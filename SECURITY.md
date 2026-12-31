# Security & Privacy Policy — ischa v4 (CardioGuard Band)

## Offline-First Privacy Architecture
ischa v4 is designed from the ground up to keep sensitive physiological signals **local**:
- **On-Device Edge Inference:** All screening models (`Stage1-Wrist`, `Stage2-4L`, `Personal Baseline`, `Culprit`, `Arrhythmia`, `Conformal Gate`) execute locally on `ESP32-S3` using zero-malloc C99 headers (`exports/esp32_s3/*.h`) — **zero cloud upload required**.
- **Client-Side ER Receiver (`/er-view`):** QR decoding, `ischa.er_handoff.v1` parsing, and `HL7 FHIR Bundle` export run **100% inside the browser**. No ECG or JSON packet is transmitted to any backend server.
- **No Unconsented Clinical Data:** This repository contains no identifiable patient data; all public training/evaluation sets (`PTB-XL`, `ACS/OMI DSA`, `CODE-15%`, `CinC 2021`, `Chapman-Shaoxing`, `SPHDB`) are de-identified research cohorts accessed via their respective licenses.

## Planned Hardware Security (`P2`)
- **BLE GATT (`docs/BLE_GATT_SPEC.md`):** Require encrypted/bonded pairing before transferring ER handoff payloads or personal baseline embeddings.
- **On-Device Storage:** Store the 512-byte `128-d` personal baseline embedding inside **ESP32-S3 encrypted NVS** / flash encryption.

## Reporting a Vulnerability
Please report security or privacy concerns privately via the repository owner on GitHub (`https://github.com/omartantawy360/AMI-project/security/advisories`) rather than opening a public issue with sensitive details.
