/* Ischa v4/v5 P2: ECG + PPG Pulse Arrival Time (PAT) & Shock-Risk Monitor
 *
 * Pure C99, header-only, zero heap allocation, < 1 KB footprint on ESP32-S3.
 * Uses synchronized R-peak time from MAX30001 (ECG) and systolic foot time
 * from MAX30102 (PPG):  PAT_ms = (t_ppg_foot - t_r) * 1000.0
 *
 * Note: Heuristic research triage aid to prioritize ER escalation alongside
 *       AMI screening. Not a calibrated blood-pressure or shock diagnosis.
 */
#ifndef ISCHA_PAT_SHOCK_V4_H
#define ISCHA_PAT_SHOCK_V4_H

#include <math.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ISCHA_PAT_MIN_MS 80.0f
#define ISCHA_PAT_MAX_MS 450.0f

#define ISCHA_SHOCK_NONE      0
#define ISCHA_SHOCK_WATCH     1
#define ISCHA_SHOCK_HIGH_RISK 2

typedef struct {
    float pat_ms;
    float delta_pat_ms;
    int risk_level;          /* ISCHA_SHOCK_* */
    int priority_escalate;   /* 1 if risk_level == ISCHA_SHOCK_HIGH_RISK */
} IschaPatShockResult;

/* Compute Pulse Arrival Time in ms; returns -1.0f if outside physiological bounds. */
static inline float ischa_pat_compute_ms(float t_r_sec, float t_ppg_foot_sec) {
    float pat_ms = (t_ppg_foot_sec - t_r_sec) * 1000.0f;
    if (pat_ms < ISCHA_PAT_MIN_MS || pat_ms > ISCHA_PAT_MAX_MS) {
        return -1.0f;
    }
    return pat_ms;
}

/* Evaluate heuristic hemodynamic / cardiogenic shock-risk flag from delta-PAT + HR. */
static inline IschaPatShockResult ischa_pat_shock_eval(
    float pat_ms,
    float baseline_pat_ms,
    float hr_bpm,
    int ami_alert_active
) {
    IschaPatShockResult r;
    r.pat_ms = pat_ms;
    r.delta_pat_ms = 0.0f;
    r.risk_level = ISCHA_SHOCK_NONE;
    r.priority_escalate = 0;

    if (pat_ms < ISCHA_PAT_MIN_MS || pat_ms > ISCHA_PAT_MAX_MS ||
        baseline_pat_ms < ISCHA_PAT_MIN_MS || baseline_pat_ms > ISCHA_PAT_MAX_MS) {
        return r;
    }

    float dpat = pat_ms - baseline_pat_ms;
    float abs_dpat = fabsf(dpat);
    r.delta_pat_ms = dpat;

    if (ami_alert_active && abs_dpat >= 35.0f && hr_bpm >= 100.0f) {
        r.risk_level = ISCHA_SHOCK_HIGH_RISK;
        r.priority_escalate = 1;
    } else if ((abs_dpat >= 20.0f && hr_bpm >= 95.0f) || (ami_alert_active && abs_dpat >= 25.0f)) {
        r.risk_level = ISCHA_SHOCK_WATCH;
    }
    return r;
}

#ifdef __cplusplus
}
#endif

#endif /* ISCHA_PAT_SHOCK_V4_H */
