#include <Arduino.h>
#include <Wire.h>
#include "MAX30105.h"
#include "heartRate.h"

// Ischa Stage-1 Optical PPG Proof-of-Concept for ESP32-C3 Super Mini + MAX30102
// Uses Repo #4: sparkfun/SparkFun_MAX3010x_Sensor_Library
// Default ESP32-C3 Super Mini I2C pins: SDA=GPIO8, SCL=GPIO9, Status LED=GPIO8 (active LOW on some boards)

static constexpr int I2C_SDA_PIN = 8;
static constexpr int I2C_SCL_PIN = 9;
static constexpr int STATUS_LED_PIN = 10;
static constexpr uint32_t IR_CONTACT_THRESHOLD = 50000;

static constexpr size_t RR_BUF_SIZE = 16;
static MAX30105 ppgSensor;

static uint32_t lastBeatMs = 0;
static float bpmSmooth = 0.0f;
static float rrBufferMs[RR_BUF_SIZE];
static size_t rrCount = 0;
static size_t rrIdx = 0;
static uint32_t lastReportMs = 0;

static float computeRmssdMs() {
    if (rrCount < 3) return 0.0f;
    float sumSq = 0.0f;
    size_t nDiff = 0;
    for (size_t i = 1; i < rrCount; ++i) {
        size_t cur = (rrIdx + RR_BUF_SIZE - rrCount + i) % RR_BUF_SIZE;
        size_t prev = (cur + RR_BUF_SIZE - 1) % RR_BUF_SIZE;
        float diff = rrBufferMs[cur] - rrBufferMs[prev];
        sumSq += diff * diff;
        ++nDiff;
    }
    return nDiff > 0 ? sqrtf(sumSq / static_cast<float>(nDiff)) : 0.0f;
}

void setup() {
    Serial.begin(115200);
    delay(400);
    pinMode(STATUS_LED_PIN, OUTPUT);
    digitalWrite(STATUS_LED_PIN, LOW);

    Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
    if (!ppgSensor.begin(Wire, I2C_SPEED_FAST)) {
        Serial.println("{\"status\":\"error\",\"msg\":\"MAX30102 not detected on I2C (SDA=8, SCL=9)\"}");
        while (true) {
            digitalWrite(STATUS_LED_PIN, !digitalRead(STATUS_LED_PIN));
            delay(250);
        }
    }

    // Configure MAX30102 for 100 Hz PPG sampling (average=4 -> 25 Hz effective beat check)
    ppgSensor.setup(
        0x3C, // ledBrightness (~12mA)
        4,    // sampleAverage
        2,    // ledMode: Red + IR
        100,  // sampleRate (Hz)
        411,  // pulseWidth (us)
        4096  // adcRange
    );
    ppgSensor.setPulseAmplitudeRed(0x1F);
    ppgSensor.setPulseAmplitudeIR(0x3F);

    Serial.println("{\"status\":\"ready\",\"device\":\"ESP32-C3_MAX30102_PPG_POC\",\"stage\":1}");
}

void loop() {
    const uint32_t nowMs = millis();
    const uint32_t irValue = ppgSensor.getIR();
    const bool contactOk = irValue > IR_CONTACT_THRESHOLD;

    if (contactOk && checkForBeat(static_cast<int32_t>(irValue))) {
        if (lastBeatMs > 0) {
            const uint32_t deltaMs = nowMs - lastBeatMs;
            if (deltaMs >= 300 && deltaMs <= 2000) {
                const float instantBpm = 60000.0f / static_cast<float>(deltaMs);
                bpmSmooth = (bpmSmooth <= 0.0f) ? instantBpm : (0.75f * bpmSmooth + 0.25f * instantBpm);
                rrBufferMs[rrIdx] = static_cast<float>(deltaMs);
                rrIdx = (rrIdx + 1) % RR_BUF_SIZE;
                if (rrCount < RR_BUF_SIZE) ++rrCount;
            }
        }
        lastBeatMs = nowMs;
    }

    if (nowMs - lastReportMs >= 1000) {
        lastReportMs = nowMs;
        const float rmssdMs = computeRmssdMs();
        // Stage-1 passive screening trigger (escalates to Stage-2 ECG on final ESP32-S3 hardware)
        const bool stage1Alert = contactOk && (
            bpmSmooth > 115.0f ||
            (bpmSmooth > 10.0f && bpmSmooth < 45.0f) ||
            (rrCount >= 6 && rmssdMs < 12.0f)
        );
        digitalWrite(STATUS_LED_PIN, stage1Alert ? HIGH : LOW);

        Serial.printf(
            "{\"ir\":%lu,\"contact_ok\":%s,\"hr_bpm\":%.1f,\"rmssd_ms\":%.1f,\"stage1_trigger\":%s}\n",
            static_cast<unsigned long>(irValue),
            contactOk ? "true" : "false",
            bpmSmooth,
            rmssdMs,
            stage1Alert ? "true" : "false"
        );
    }
}
