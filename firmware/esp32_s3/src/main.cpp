#include <Arduino.h>
#include <Wire.h>
#include <SPI.h>
#include "pin_config.h"

// Quantized INT8 model weights exported from Python pipeline
// (located in exports/esp32_s3/)
#include "cardioguard_lead_I_hardneg_int8.h"
#include "cardioguard_reduced_3lead_hardneg_int8.h"

enum class ScanStage {
    IDLE_PPG_IMU,
    WRIST_LEAD_I_30S,
    CHEST_ESCALATION_15S,
    ALERT_HIGH_RISK
};

static ScanStage currentStage = ScanStage::IDLE_PPG_IMU;

// Stub: Read IMU motion check before allowing ECG scan
static bool isImuStable() {
    // TODO: Compute std_g and peak_delta_g from MPU6050/BMI270
    // Reject if std_g > IMU_MAX_STD_G or peak_delta_g > IMU_MAX_PEAK_DELTA_G
    return true;
}

// Stub: Signal Quality Index (SQI) gate before inference
static bool passesSqiGate(float signalStd, float clipRatio, float minStd, float maxClip) {
    if (signalStd < minStd) return false;       // Leads-off / flatline
    if (clipRatio > maxClip) return false;      // Rail clipping
    return true;
}

void setup() {
    Serial.begin(115200);
    delay(200);

    pinMode(LED_STATUS_PIN, OUTPUT);
    pinMode(BUZZER_PIN, OUTPUT);
    pinMode(VIBRATION_PIN, OUTPUT);
    pinMode(ECG_INTB_PIN, INPUT);
    pinMode(ECG_SPI_CS, OUTPUT);
    digitalWrite(ECG_SPI_CS, HIGH);

    Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
    SPI.begin(ECG_SPI_SCLK, ECG_SPI_MISO, ECG_SPI_MOSI, ECG_SPI_CS);

    Serial.println("[Ischa] CardioGuard ESP32-S3 Firmware Skeleton Ready");
    Serial.printf("[Ischa] Lead-I Temp=%.4f Thresh=%.2f | 3-Lead Temp=%.4f Thresh=%.2f\n",
                  CG_LEAD_I_HN_TEMPERATURE, CG_LEAD_I_HN_THRESHOLD_MEDICAL,
                  CG_REDUCED_3LEAD_HN_TEMPERATURE, CG_REDUCED_3LEAD_HN_THRESHOLD_MEDICAL);
}

void loop() {
    // 4-Stage Adaptive Protocol Loop (skeleton)
    switch (currentStage) {
        case ScanStage::IDLE_PPG_IMU:
            // Stage 1: Silent 24/7 PPG + IMU monitoring
            delay(500);
            break;

        case ScanStage::WRIST_LEAD_I_30S:
            // Stage 2: 30s Lead-I wrist scan + SQI + INT8 inference
            if (isImuStable() && passesSqiGate(0.01f, 0.0f, CG_LEAD_I_HN_SQI_MIN_STD, CG_LEAD_I_HN_SQI_MAX_CLIP_RATIO)) {
                // TODO: Run quantized 1D-CNN forward pass using cg_lead_I_hn_* weights
            }
            break;

        case ScanStage::CHEST_ESCALATION_15S:
            // Stage 3: Vibrate & prompt bare-chest contact (V2, optional V5)
            // TODO: Run 3-lead INT8 inference using cg_reduced_3lead_hn_* weights
            break;

        case ScanStage::ALERT_HIGH_RISK:
            // Stage 4: Local standalone alert (LED + Buzzer + Vibration)
            digitalWrite(LED_STATUS_PIN, HIGH);
            delay(250);
            digitalWrite(LED_STATUS_PIN, LOW);
            delay(250);
            break;
    }
}
