/* Ischa v4 Phase 4: On-Device Pure C99 Signal Feature Extractors
 *
 * Zero heap allocation, header-only, bridges raw MAX30001 (ECG) and MAX30102 (PPG)
 * ADC buffers directly into `ischa_dynamic_triage_v4.h` and `ischa_pat_shock_v4.h`.
 */
#ifndef ISCHA_SIGNAL_FEATURES_V4_H
#define ISCHA_SIGNAL_FEATURES_V4_H

#include <math.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int r_idx;
    float baseline_mv;
    float r_amp_mv;
    float s_amp_mv;
    float st_j_mv;
    float st60_mv;
    float t_amp_mv;
    int valid;
} IschaBeatMorphology;

static inline int ischa_clamp_idx(int idx, int len) {
    if (idx < 0) return 0;
    if (idx >= len) return len - 1;
    return idx;
}

/* Lightweight adaptive-peak R-wave detector on a single ECG lead.
 * Returns sample index of the strongest peak, or -1 if invalid/flatline.
 */
static inline int ischa_detect_r_peak_idx(const float *ecg, int len, float fs_hz) {
    if (!ecg || len < (int)(fs_hz * 0.5f) || fs_hz <= 10.0f) {
        return -1;
    }
    int margin = (int)(0.15f * fs_hz);
    int start = margin;
    int end = len - margin;
    if (start >= end) {
        start = 0;
        end = len;
    }

    float max_val = -1e9f;
    float min_val = 1e9f;
    int r_idx = -1;
    for (int i = start; i < end; ++i) {
        if (ecg[i] > max_val) {
            max_val = ecg[i];
            r_idx = i;
        }
        if (ecg[i] < min_val) {
            min_val = ecg[i];
        }
    }
    if (r_idx < 0 || (max_val - min_val) < 0.05f) {
        return -1;
    }
    return r_idx;
}

/* Extract PR baseline, R/S/T amplitudes, J-point, and ST60 around `r_idx`. */
static inline int ischa_extract_beat_st_t(
    const float *ecg,
    int len,
    int r_idx,
    float fs_hz,
    IschaBeatMorphology *out
) {
    if (!ecg || !out || len < (int)(fs_hz * 0.6f) || r_idx < 0 || r_idx >= len) {
        if (out) out->valid = 0;
        return 0;
    }

    /* PR isoelectric baseline: [r - 120ms, r - 80ms] */
    int pr_lo = ischa_clamp_idx(r_idx - (int)(0.12f * fs_hz), len);
    int pr_hi = ischa_clamp_idx(r_idx - (int)(0.08f * fs_hz), len);
    float sum_pr = 0.0f;
    int n_pr = 0;
    for (int i = pr_lo; i <= pr_hi; ++i) {
        sum_pr += ecg[i];
        n_pr++;
    }
    float base = (n_pr > 0) ? (sum_pr / (float)n_pr) : 0.0f;

    /* S-wave trough: [r + 10ms, r + 60ms] */
    int s_lo = ischa_clamp_idx(r_idx + (int)(0.01f * fs_hz), len);
    int s_hi = ischa_clamp_idx(r_idx + (int)(0.06f * fs_hz), len);
    float s_min = ecg[s_lo];
    int s_idx = s_lo;
    for (int i = s_lo; i <= s_hi; ++i) {
        if (ecg[i] < s_min) {
            s_min = ecg[i];
            s_idx = i;
        }
    }

    /* J-point: ~20 ms after S-wave trough; ST60: 60 ms after J-point */
    int j_idx = ischa_clamp_idx(s_idx + (int)(0.02f * fs_hz), len);
    int st60_idx = ischa_clamp_idx(j_idx + (int)(0.06f * fs_hz), len);

    /* T-wave peak (largest magnitude deflection): [r + 140ms, r + 360ms] */
    int t_lo = ischa_clamp_idx(r_idx + (int)(0.14f * fs_hz), len);
    int t_hi = ischa_clamp_idx(r_idx + (int)(0.36f * fs_hz), len);
    float t_best = 0.0f;
    float t_abs_max = -1.0f;
    for (int i = t_lo; i <= t_hi; ++i) {
        float val = ecg[i] - base;
        float av = fabsf(val);
        if (av > t_abs_max) {
            t_abs_max = av;
            t_best = val;
        }
    }

    out->r_idx = r_idx;
    out->baseline_mv = base;
    out->r_amp_mv = ecg[r_idx] - base;
    out->s_amp_mv = s_min - base;
    out->st_j_mv = ecg[j_idx] - base;
    out->st60_mv = ecg[st60_idx] - base;
    out->t_amp_mv = t_best;
    out->valid = 1;
    return 1;
}

/* Detect PPG systolic foot (seconds) within [80 ms, 450 ms] after `r_idx`.
 * Uses max positive first-derivative minus 30 ms offset as a fast foot estimate.
 * Returns -1.0f if out of bounds or signal is invalid.
 */
static inline float ischa_detect_ppg_foot_sec(
    const float *ppg,
    int len,
    int r_idx,
    float fs_hz
) {
    if (!ppg || len < 16 || r_idx < 0 || r_idx >= len || fs_hz <= 10.0f) {
        return -1.0f;
    }
    int lo = r_idx + (int)(0.08f * fs_hz);
    int hi = r_idx + (int)(0.45f * fs_hz);
    if (lo < 1) lo = 1;
    if (hi >= len) hi = len - 1;
    if (lo >= hi) return -1.0f;

    float max_slope = -1e9f;
    int slope_idx = -1;
    for (int i = lo; i <= hi; ++i) {
        float slope = ppg[i] - ppg[i - 1];
        if (slope > max_slope) {
            max_slope = slope;
            slope_idx = i;
        }
    }
    if (slope_idx < 0 || max_slope <= 1e-6f) {
        return -1.0f;
    }
    int foot_idx = slope_idx - (int)(0.03f * fs_hz);
    if (foot_idx < lo) foot_idx = lo;
    return (float)foot_idx / fs_hz;
}

#ifdef __cplusplus
}
#endif

#endif /* ISCHA_SIGNAL_FEATURES_V4_H */
