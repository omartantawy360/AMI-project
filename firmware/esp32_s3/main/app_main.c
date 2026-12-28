/* Ischa v4 (CardioGuard Band) — ESP32-S3 Offline Screening Firmware
 *
 * Complete end-to-end pipeline order (zero cloud dependency):
 *   1. Acquire 4-Lead ECG (I, II, V2, V5 @ 500 Hz) via MAX30001 + PPG (MAX30102) + IMU (MPU6050)
 *   2. Gate: IMU motion check + SQI check (flatline / EMG / drift / 50 Hz notch)
 *   3. Run Stage2-4L INT8 model (324.4 KB) -> 128-d embedding + logit
 *   4. Run Personal Baseline Delta v4 (32.1 KB INT8) against 128-float NVS resting vector
 *   5. Apply Conformal Uncertainty Gate alpha=0.02 ([0.2365, 0.7398]):
 *        NORMAL (0) / RETAKE (1: "hold still 10s") / AMI (2)
 *   6. Run Dynamic Triage (ST-Trend dST/dt + Severity Grade 0-3, < 2 KB C99)
 *   7. Run Culprit Artery + Conduction multi-task heads (9.5 KB INT8 each) on same embedding
 *   8. 2-of-3 temporal confirmation before sounding urgent buzzer / vibration / LED alert
 */

#include <stdio.h>
#include <stdlib.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"
#include "esp_timer.h"

#include "ischa_inference_v4.h"

static const char *TAG = "ISCHA_V4";

static IschaStTrendState g_st_trend;
static int g_ami_history[3] = {0, 0, 0};
static int g_hist_idx = 0;
static int g_consecutive_retakes = 0;

/* Allocate in PSRAM/heap on real ESP32-S3 target (3 x 320 KB = 960 KB scratch). */
static float *g_buf_a = NULL;
static float *g_buf_b = NULL;
static float *g_buf_skip = NULL;

static int temporal_2of3_confirm(int is_ami_flag) {
    g_ami_history[g_hist_idx] = is_ami_flag ? 1 : 0;
    g_hist_idx = (g_hist_idx + 1) % 3;
    return (g_ami_history[0] + g_ami_history[1] + g_ami_history[2]) >= 2 ? 1 : 0;
}

static void run_screening_cycle_full(
    const float *ecg_4x5000,
    const float emb_base[ISCHA_STAGE2_EMB_DIM],
    float st_i, float st_ii, float st_v2, float st_v5,
    float tr_ratio, float jr_ratio, float ts_sec,
    int patient_has_symptoms
) {
    IschaV4ScreenResult res;
    int64_t t0 = esp_timer_get_time();

    ischa_full_v4_screen(
        ecg_4x5000, emb_base, &g_st_trend,
        st_v2, tr_ratio, jr_ratio, ts_sec,
        g_buf_a, g_buf_b, g_buf_skip, &res
    );

    int confirmed_2of3 = 0;
    if (res.conformal_status == ISCHA_CONFORMAL_AMI) {
        g_consecutive_retakes = 0;
        confirmed_2of3 = temporal_2of3_confirm(1);
    } else if (res.conformal_status == ISCHA_CONFORMAL_NORMAL) {
        g_consecutive_retakes = 0;
        confirmed_2of3 = temporal_2of3_confirm(0);
    } else {
        g_consecutive_retakes++;
    }

    IschaClinicalSafetyDecision safety = ischa_clinical_safety_eval(
        res.conformal_status, g_consecutive_retakes, patient_has_symptoms,
        confirmed_2of3, res.culprit_probs[3], ischa_culprit_v4_thresholds[3],
        st_i, st_ii, st_v2, st_v5
    );

    int64_t dt_ms = (esp_timer_get_time() - t0) / 1000;
    const char *alert_str =
        (safety.alert_level == ISCHA_ALERT_EMERGENCY_SIREN) ? "EMERGENCY_SIREN_CALL_123" :
        (safety.alert_level == ISCHA_ALERT_URGENT_EVAL)     ? "URGENT_ER_EVAL_12L_TROPONIN" :
        (safety.alert_level == ISCHA_ALERT_RETAKE_10S)      ? "RETAKE_10S" :
                                                              "NO_CLEAR_AMI_TROPONIN_WARN";

    ESP_LOGI(
        TAG,
        "s2=%.3f | base_p=%.3f -> %s | LAD=%.2f RCA=%.2f LCx=%.2f | VF_VT_note=%d | diff=%d | recheck=%dm | G=%d | %lld ms",
        res.stage2_logit, res.delta_prob, alert_str,
        res.culprit_probs[0], res.culprit_probs[2], res.culprit_probs[1],
        safety.vf_vt_er_report_note, safety.diff_flag, safety.serial_recheck_min,
        res.triage.severity_grade, (long long)dt_ms
    );
}

void app_main(void) {
    ESP_LOGI(TAG, "=== Ischa v4 (CardioGuard Band) ESP32-S3 Boot ===");
    ESP_LOGI(TAG, "Conformal alpha=0.02 interval: [%.4f, %.4f]",
             ischa_conformal_v4_p_low, ischa_conformal_v4_p_high);

    ischa_st_trend_init(&g_st_trend);

    g_buf_a = (float *)malloc(ISCHA_STAGE2_SCRATCH_LEN * sizeof(float));
    g_buf_b = (float *)malloc(ISCHA_STAGE2_SCRATCH_LEN * sizeof(float));
    g_buf_skip = (float *)malloc(ISCHA_STAGE2_SCRATCH_LEN * sizeof(float));
    float *ecg_buf = (float *)calloc(ISCHA_STAGE2_IN_CH * ISCHA_STAGE2_SEQ_LEN, sizeof(float));
    float emb_base[ISCHA_STAGE2_EMB_DIM] = {0};

    if (g_buf_a && g_buf_b && g_buf_skip && ecg_buf) {
        /* Smoke-test the full INT8 inference engine end-to-end on boot */
        run_screening_cycle_full(ecg_buf, emb_base, 0.0f, 0.0f, 0.02f, 0.0f, 0.45f, 0.08f, 0.0f, 0);
    } else {
        ESP_LOGE(TAG, "Scratch buffer allocation failed (enable PSRAM in sdkconfig)");
    }

    free(ecg_buf);
    while (1) {
        vTaskDelay(pdMS_TO_TICKS(5000));
    }
}
