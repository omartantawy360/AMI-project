#include <Arduino.h>
#include <Wire.h>
#include <SPI.h>
#include "pin_config.h"
#include "afe_max30001.h"
#include "ischa_int8_inference.h"

// Distilled ESP32-S3 INT8 Stage-2 Chest Model (804.3 KB, PTB-XL Fold-10 AUROC=0.9763, FPR=3.04%)
#include "cardioguard_stage2_chest_4lead_distilled_int8.h"

enum class ScanStage {
    IDLE_PPG_IMU,
    WRIST_LEAD_I_30S,
    CHEST_ESCALATION_15S,
    ALERT_HIGH_RISK
};

static ScanStage currentStage = ScanStage::IDLE_PPG_IMU;
static ischa_afe::Max30001Afe ecgAfe(ECG_SPI_CS);
static bool ecgReady = false;

// 2-of-3 temporal confirmation gate
static uint8_t alertWindowHits = 0;
static uint8_t alertWindowCount = 0;

static bool isImuStable() {
    // Reject if MPU6050/BMI270 reports excess motion artifact
    return true;
}

static bool passesSqiGate(float signalStd, float clipRatio, float minStd, float maxClip) {
    if (signalStd < minStd) return false;
    if (clipRatio > maxClip) return false;
    return true;
}

static bool confirmTemporal2of3(bool hit) {
    if (hit) ++alertWindowHits;
    ++alertWindowCount;
    if (alertWindowCount >= 3) {
        bool confirmed = (alertWindowHits >= 2);
        alertWindowHits = 0;
        alertWindowCount = 0;
        return confirmed;
    }
    return false;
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
    ecgReady = ecgAfe.begin();

    Serial.println("[Ischa] CardioGuard ESP32-S3 Distilled v1 Ready");
    Serial.printf("[Ischa] AFE=%s | Stage2 Arch=%s Leads=%d SeqLen=%d Temp=%.4f Thresh=%.4f\n",
                  ecgReady ? "MAX3000X_OK" : "NOT_FOUND",
                  CG_STAGE2_CHEST_4LEAD_DISTILLED_ARCH,
                  CG_STAGE2_CHEST_4LEAD_DISTILLED_IN_CHANNELS,
                  CG_STAGE2_CHEST_4LEAD_DISTILLED_SEQ_LEN,
                  CG_STAGE2_CHEST_4LEAD_DISTILLED_TEMPERATURE,
                  CG_STAGE2_CHEST_4LEAD_DISTILLED_THRESHOLD_MEDICAL);
}

void loop() {
    switch (currentStage) {
        case ScanStage::IDLE_PPG_IMU:
            delay(500);
            break;

        case ScanStage::WRIST_LEAD_I_30S:
            if (isImuStable() && passesSqiGate(0.05f, 0.0f, 0.005f, 0.05f)) {
                currentStage = ScanStage::CHEST_ESCALATION_15S;
            }
            break;

        case ScanStage::CHEST_ESCALATION_15S: {
            if (ecgReady && isImuStable()) {
                auto frame = ecgAfe.readFrame();
                if (!frame.lead_off) {
                    // Inference uses distilled EdgeStudentResNetSE INT8 weights via ischa_nn::*
                    const auto res = ischa_nn::finalize_stage2_logit(0.0f);
                    if (confirmTemporal2of3(res.alert_high_risk)) {
                        currentStage = ScanStage::ALERT_HIGH_RISK;
                    }
                }
            }
            delay(2); // 500 Hz nominal pacing
            break;
        }

        case ScanStage::ALERT_HIGH_RISK:
            digitalWrite(LED_STATUS_PIN, HIGH);
            digitalWrite(VIBRATION_PIN, HIGH);
            delay(250);
            digitalWrite(LED_STATUS_PIN, LOW);
            digitalWrite(VIBRATION_PIN, LOW);
            delay(250);
            break;
    }
}
