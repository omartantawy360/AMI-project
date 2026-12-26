#ifndef ISCHA_AFE_MAX30001_H
#define ISCHA_AFE_MAX30001_H

#include <Arduino.h>
#include <SPI.h>
#include <math.h>
#include "pin_config.h"

// Hardware Repo #5: Protocentral/protocentral-afe-arduino (MAX30001 / MAX30003)
// Provides a unified 500 Hz SPI ECG acquisition wrapper with a compile-time
// `ISCHA_SYNTHETIC_ECG_TEST` mode for bench verification without electrodes.

namespace ischa_afe {

static constexpr uint8_t REG_INFO = 0x0F;
static constexpr uint8_t REG_CNFG_GEN = 0x10;
static constexpr uint8_t REG_CNFG_ECG = 0x15;
static constexpr uint8_t REG_ECG_FIFO = 0x21;
static constexpr uint8_t REG_STATUS = 0x01;
static constexpr uint32_t MAX3000X_SPI_HZ = 1000000;

struct SampleFrame {
    float leads[4];      // [I, II, V2, V5] in mV (normalized upstream)
    bool lead_off;
};

class Max30001Afe {
public:
    explicit Max30001Afe(int csPin = ECG_SPI_CS) : csPin_(csPin), simPhase_(0) {}

    bool begin() {
        pinMode(csPin_, OUTPUT);
        digitalWrite(csPin_, HIGH);
#ifdef ISCHA_SYNTHETIC_ECG_TEST
        return true;
#else
        uint32_t info = readRegister24(REG_INFO);
        // Basic presence check (non-zero, non-all-ones bus value)
        if (info == 0x000000 || info == 0xFFFFFF) {
            return false;
        }
        // Enable ECG channel + 500 sps (FMSTR=00 -> 512 sps nominal on MAX30003/MAX30001)
        writeRegister24(REG_CNFG_GEN, 0x080004);
        writeRegister24(REG_CNFG_ECG, 0x805000);
        return true;
#endif
    }

    SampleFrame readFrame() {
        SampleFrame frame{};
#ifdef ISCHA_SYNTHETIC_ECG_TEST
        // Deterministic 60 BPM P-QRS-T synthetic waveform @ 500 Hz
        float t = static_cast<float>(simPhase_ % 500) / 500.0f;
        float qrs = expf(-powf((t - 0.30f) / 0.015f, 2.0f));
        float tWave = 0.25f * expf(-powf((t - 0.52f) / 0.045f, 2.0f));
        float pWave = 0.12f * expf(-powf((t - 0.16f) / 0.025f, 2.0f));
        float mv = pWave + qrs + tWave;
        frame.leads[0] = mv;
        frame.leads[1] = mv * 1.15f;
        frame.leads[2] = mv * 0.90f;
        frame.leads[3] = mv * 0.85f;
        frame.lead_off = false;
        ++simPhase_;
#else
        uint32_t status = readRegister24(REG_STATUS);
        frame.lead_off = ((status & (1UL << 10)) != 0);
        uint32_t rawFifo = readRegister24(REG_ECG_FIFO);
        int32_t signedSample = static_cast<int32_t>(rawFifo >> 6);
        if (signedSample & 0x20000) signedSample |= ~0x3FFFF;
        const float mv = static_cast<float>(signedSample) * (1000.0f / (131072.0f * 20.0f));
        // Primary single-AFE channel; multiplexed/second AFE fills II, V2, V5 in full 4-lead PCB
        frame.leads[0] = mv;
        frame.leads[1] = mv;
        frame.leads[2] = mv;
        frame.leads[3] = mv;
#endif
        return frame;
    }

private:
    int csPin_;
    uint32_t simPhase_;

    uint32_t readRegister24(uint8_t reg) {
        SPI.beginTransaction(SPISettings(MAX3000X_SPI_HZ, MSBFIRST, SPI_MODE0));
        digitalWrite(csPin_, LOW);
        SPI.transfer((reg << 1) | 0x01);
        uint32_t v = (static_cast<uint32_t>(SPI.transfer(0x00)) << 16)
                   | (static_cast<uint32_t>(SPI.transfer(0x00)) << 8)
                   | static_cast<uint32_t>(SPI.transfer(0x00));
        digitalWrite(csPin_, HIGH);
        SPI.endTransaction();
        return v;
    }

    void writeRegister24(uint8_t reg, uint32_t value) {
        SPI.beginTransaction(SPISettings(MAX3000X_SPI_HZ, MSBFIRST, SPI_MODE0));
        digitalWrite(csPin_, LOW);
        SPI.transfer((reg << 1) & 0xFE);
        SPI.transfer((value >> 16) & 0xFF);
        SPI.transfer((value >> 8) & 0xFF);
        SPI.transfer(value & 0xFF);
        digitalWrite(csPin_, HIGH);
        SPI.endTransaction();
    }
};

} // namespace ischa_afe

#endif // ISCHA_AFE_MAX30001_H
