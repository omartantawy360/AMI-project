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
    float st60_mv, float tr_ratio, float jr_ratio, float ts_sec
) {
    IschaV4ScreenResult res;
    int64_t t0 = esp_timer_get_time();

    ischa_full_v4_screen(
        ecg_4x5000, emb_base, &g_st_trend,
        st60_mv, tr_ratio, jr_ratio, ts_sec,
        g_buf_a, g_buf_b, g_buf_skip, &res
    );

    int urgent_alert = 0;
    if (res.conformal_status == ISCHA_CONFORMAL_AMI) {
        urgent_alert = temporal_2of3_confirm(1);
    } else if (res.conformal_status == ISCHA_CONFORMAL_NORMAL) {
        urgent_alert = temporal_2of3_confirm(0);
    }

    int64_t dt_ms = (esp_timer_get_time() - t0) / 1000;
    const char *status_str = (res.conformal_status == ISCHA_CONFORMAL_AMI) ? "AMI" :
                             (res.conformal_status == ISCHA_CONFORMAL_RETAKE) ? "RETAKE_10S" : "NORMAL";

    ESP_LOGI(
        TAG,
        "s2_logit=%.3f | base_p=%.3f -> %s | LAD=%.2f RCA=%.2f LCx=%.2f | dST/dt=%.4f (st=%d) | G=%d | 2of3=%d | %lld ms",
        res.stage2_logit, res.delta_prob, status_str,
        res.culprit_probs[0], res.culprit_probs[2], res.culprit_probs[1],
        res.triage.dst_dt_mv_per_min, res.triage.trend_state,
        res.triage.severity_grade, urgent_alert, (long long)dt_ms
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
        run_screening_cycle_full(ecg_buf, emb_base, 0.02f, 0.45f, 0.08f, 0.0f);
    } else {
        ESP_LOGE(TAG, "Scratch buffer allocation failed (enable PSRAM in sdkconfig)");
    }

    free(ecg_buf);
    while (1) {
        vTaskDelay(pdMS_TO_TICKS(5000));
    }
}
