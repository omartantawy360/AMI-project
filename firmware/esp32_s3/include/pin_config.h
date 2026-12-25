#ifndef CARDIOGUARD_PIN_CONFIG_H
#define CARDIOGUARD_PIN_CONFIG_H

// ESP32-S3 Pinout for Ischa / CardioGuard Band
// Confirm exact GPIOs against your devkit board / custom PCB before flashing.

// 1. ECG AFE (MAX30001 / ADS1292R) over SPI (500 Hz, 24-bit)
#define ECG_SPI_MOSI   11
#define ECG_SPI_MISO   13
#define ECG_SPI_SCLK   12
#define ECG_SPI_CS     10
#define ECG_INTB_PIN   14

// 2. Shared I2C Bus: PPG (MAX30102) + IMU (MPU6050 / BMI270)
#define I2C_SDA_PIN    8
#define I2C_SCL_PIN    9

// 3. EDA / GSR Sweat Sensor (ADC)
#define GSR_ADC_PIN    1

// 4. Standalone UI Actuators (No Phone Required)
#define LED_STATUS_PIN 2
#define BUZZER_PIN     4
#define VIBRATION_PIN  5

// 5. Sampling & Gate Constants
#define ECG_SAMPLE_RATE_HZ     500
#define ECG_WINDOW_SECONDS     10
#define IMU_MAX_STD_G          0.04f
#define IMU_MAX_PEAK_DELTA_G   0.15f
#define CRITICAL_OVERRIDE_PROB 0.92f

#endif // CARDIOGUARD_PIN_CONFIG_H
