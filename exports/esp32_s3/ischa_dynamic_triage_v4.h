/* Ischa v4 Dynamic Triage Layer: ST-Trend (dST/dt) + Severity Grade (0-3)
 *
 * Pure C99, header-only, zero heap allocation, < 2 KB code footprint on ESP32-S3.
 * Note: Heuristic research triage layer intended to complement (not replace)
 *       the trained Ischa v4 INT8 models. Not clinically validated standalone.
 */
#ifndef ISCHA_DYNAMIC_TRIAGE_V4_H
#define ISCHA_DYNAMIC_TRIAGE_V4_H

#include <math.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Dynamic ST-Trend states */
#define ISCHA_TREND_INSUFFICIENT 0
#define ISCHA_TREND_STABLE       1  /* Likely chronic / fixed baseline offset */
#define ISCHA_TREND_EVOLVING     2  /* Dynamic ischemic evolution detected    */
#define ISCHA_TREND_ACUTE_SURGE  3  /* Rapid ST progression                   */

/* Thresholds (mV / minute) */
#define ISCHA_TREND_EVOLVING_MV_PER_MIN 0.015f
#define ISCHA_TREND_SURGE_MV_PER_MIN    0.050f

/* Sclarovsky-Birnbaum-inspired ischemia severity grades */
#define ISCHA_GRADE_0_NONE       0  /* No significant acute ST/T pattern      */
#define ISCHA_GRADE_1_HYPERACUTE 1  /* Hyperacute T-wave (T/R >= 1.0)         */
#define ISCHA_GRADE_2_ST_ELEV    2  /* Clear ST elevation, no QRS distortion  */
#define ISCHA_GRADE_3_QRS_DIST   3  /* ST elevation + terminal QRS distortion */

/* Differential / reciprocal clinical flags (heuristic advisory notes) */
#define ISCHA_DIFF_NONE                  0
#define ISCHA_DIFF_CONSIDER_POSTERIOR    1  /* Isolated V2 ST depression -> get V7-V9 */
#define ISCHA_DIFF_CONSIDER_PERICARDITIS 2  /* Diffuse STE in all 4 leads, no recip.  */

/* 3-Tier Clinical Alert Policy (anti-alarm-fatigue + anti-retake-loop) */
#define ISCHA_ALERT_NO_CLEAR_AMI_TROPONIN_WARN 0  /* Never say "normal/healthy"! */
#define ISCHA_ALERT_RETAKE_10S                 1  /* Max 2 consecutive retakes   */
#define ISCHA_ALERT_URGENT_EVAL                2  /* Symptomatic or retake-loop  */
#define ISCHA_ALERT_EMERGENCY_SIREN            3  /* Conformal AMI + 2-of-3      */

#define ISCHA_MAX_CONSECUTIVE_RETAKES 2

/* OMI Equivalents (heuristic research screen for non-classic STEMI patterns) */
#define ISCHA_OMI_EQ_NONE      0
#define ISCHA_OMI_EQ_SGARBOSSA 1  /* Smith-Modified Sgarbossa (LBBB / QRS >= 120 ms) */
#define ISCHA_OMI_EQ_DE_WINTER 2  /* Upsloping V2 STD + tall symmetric T-wave        */
#define ISCHA_OMI_EQ_WELLENS   3  /* Deep V2 T-wave inversion, near-isoelectric ST  */

typedef struct {
    int alert_level;
    int serial_recheck_min;      /* 15 min suggested if symptoms persist */
    int vf_vt_er_report_note;    /* Silent ER note only (no separate siren) */
    int diff_flag;               /* ISCHA_DIFF_* advisory */
    const char *virtual_12l_tag; /* "VIRTUAL_NOT_FOR_INTERVENTION" */
} IschaClinicalSafetyDecision;

typedef struct {
    float st60_mv[3];
    float t_sec[3];
    uint8_t count;
    uint8_t head;
} IschaStTrendState;

typedef struct {
    int trend_state;
    float dst_dt_mv_per_min;
    int severity_grade;
    int escalation_boost;  /* 1 if evolving/surge or Grade >= 2 */
} IschaDynamicTriageResult;

static inline void ischa_st_trend_init(IschaStTrendState *s) {
    for (int i = 0; i < 3; ++i) {
        s->st60_mv[i] = 0.0f;
        s->t_sec[i] = 0.0f;
    }
    s->count = 0;
    s->head = 0;
}

static inline void ischa_st_trend_push(IschaStTrendState *s, float st60_mv, float timestamp_sec) {
    s->st60_mv[s->head] = st60_mv;
    s->t_sec[s->head] = timestamp_sec;
    s->head = (uint8_t)((s->head + 1) % 3);
    if (s->count < 3) {
        s->count++;
    }
}

/* Compute linear slope dST/dt in mV/min from buffered clean readings. */
static inline int ischa_st_trend_eval(const IschaStTrendState *s, float *out_slope_mv_per_min) {
    if (s->count < 2) {
        if (out_slope_mv_per_min) *out_slope_mv_per_min = 0.0f;
        return ISCHA_TREND_INSUFFICIENT;
    }

    float sum_t = 0.0f, sum_y = 0.0f;
    float t0 = s->t_sec[(s->head + 3 - s->count) % 3];
    for (uint8_t k = 0; k < s->count; ++k) {
        uint8_t idx = (uint8_t)((s->head + 3 - s->count + k) % 3);
        float tm = (s->t_sec[idx] - t0) / 60.0f;  /* minutes */
        sum_t += tm;
        sum_y += s->st60_mv[idx];
    }

    float mean_t = sum_t / (float)s->count;
    float mean_y = sum_y / (float)s->count;
    float num = 0.0f, den = 0.0f;
    for (uint8_t k = 0; k < s->count; ++k) {
        uint8_t idx = (uint8_t)((s->head + 3 - s->count + k) % 3);
        float tm = (s->t_sec[idx] - t0) / 60.0f;
        float dt = tm - mean_t;
        num += dt * (s->st60_mv[idx] - mean_y);
        den += dt * dt;
    }

    float slope = (den > 1e-6f) ? (num / den) : 0.0f;
    if (out_slope_mv_per_min) *out_slope_mv_per_min = slope;

    float abs_slope = fabsf(slope);
    if (abs_slope >= ISCHA_TREND_SURGE_MV_PER_MIN) return ISCHA_TREND_ACUTE_SURGE;
    if (abs_slope >= ISCHA_TREND_EVOLVING_MV_PER_MIN) return ISCHA_TREND_EVOLVING;
    return ISCHA_TREND_STABLE;
}

/* Estimate ischemia severity grade (0-3) from median-beat morphology.
 *   st60_mv:         ST-segment level 60ms after J-point (mV)
 *   t_to_r_ratio:    T-wave amplitude / R-wave amplitude
 *   j_to_r_ratio:    J-point elevation / R-wave amplitude (for QRS distortion)
 *   is_precordial:   1 for V2/V5 (higher ST threshold 0.15 mV), 0 for I/II (0.10 mV)
 */
static inline int ischa_severity_grade_eval(
    float st60_mv,
    float t_to_r_ratio,
    float j_to_r_ratio,
    int is_precordial
) {
    float st_thr = is_precordial ? 0.15f : 0.10f;
    if (st60_mv >= st_thr) {
        if (j_to_r_ratio >= 0.50f) {
            return ISCHA_GRADE_3_QRS_DIST;
        }
        return ISCHA_GRADE_2_ST_ELEV;
    }
    if (t_to_r_ratio >= 1.00f && st60_mv >= 0.02f) {
        return ISCHA_GRADE_1_HYPERACUTE;
    }
    return ISCHA_GRADE_0_NONE;
}

static inline IschaDynamicTriageResult ischa_dynamic_triage_eval(
    const IschaStTrendState *trend_state,
    float st60_mv,
    float t_to_r_ratio,
    float j_to_r_ratio,
    int is_precordial
) {
    IschaDynamicTriageResult res;
    res.dst_dt_mv_per_min = 0.0f;
    res.trend_state = ischa_st_trend_eval(trend_state, &res.dst_dt_mv_per_min);
    res.severity_grade = ischa_severity_grade_eval(st60_mv, t_to_r_ratio, j_to_r_ratio, is_precordial);
    res.escalation_boost = (
        res.trend_state >= ISCHA_TREND_EVOLVING ||
        res.severity_grade >= ISCHA_GRADE_2_ST_ELEV
    ) ? 1 : 0;
    return res;
}

/* Heuristic reciprocal / diffuse ST check (Posterior MI & Pericarditis notes). */
static inline int ischa_differential_eval(float st_i, float st_ii, float st_v2, float st_v5) {
    if (st_i >= 0.08f && st_ii >= 0.08f && st_v2 >= 0.08f && st_v5 >= 0.08f) {
        return ISCHA_DIFF_CONSIDER_PERICARDITIS;
    }
    float max_other = st_i;
    if (st_ii > max_other) max_other = st_ii;
    if (st_v5 > max_other) max_other = st_v5;
    if (st_v2 <= -0.10f && max_other < 0.10f) {
        return ISCHA_DIFF_CONSIDER_POSTERIOR;
    }
    return ISCHA_DIFF_NONE;
}

/* 3-Tier Clinical Safety Policy:
 *   1. No infinite RETAKE loops (max 2, or immediate escalation if symptomatic).
 *   2. Never reassure "NORMAL" (always warn about ECG-silent NSTEMI / Troponin).
 *   3. VF/VT is a silent secondary ER report note (prevents alarm fatigue).
 */
static inline IschaClinicalSafetyDecision ischa_clinical_safety_eval(
    int conformal_status,
    int consecutive_retakes,
    int patient_has_symptoms,
    int confirmed_2of3,
    float vf_vt_prob,
    float vf_vt_thr,
    float st_i, float st_ii, float st_v2, float st_v5
) {
    IschaClinicalSafetyDecision d;
    d.diff_flag = ischa_differential_eval(st_i, st_ii, st_v2, st_v5);
    d.serial_recheck_min = patient_has_symptoms ? 15 : 0;
    d.virtual_12l_tag = "VIRTUAL_NOT_FOR_INTERVENTION";

    if (conformal_status == 2 && confirmed_2of3) {
        d.alert_level = ISCHA_ALERT_EMERGENCY_SIREN;
    } else if ((conformal_status == 1 && (patient_has_symptoms || consecutive_retakes >= ISCHA_MAX_CONSECUTIVE_RETAKES)) ||
               (conformal_status == 2 && !confirmed_2of3)) {
        d.alert_level = ISCHA_ALERT_URGENT_EVAL;
    } else if (conformal_status == 1) {
        d.alert_level = ISCHA_ALERT_RETAKE_10S;
    } else {
        d.alert_level = ISCHA_ALERT_NO_CLEAR_AMI_TROPONIN_WARN;
    }

    d.vf_vt_er_report_note = (d.alert_level >= ISCHA_ALERT_URGENT_EVAL && vf_vt_prob >= vf_vt_thr) ? 1 : 0;
    return d;
}

/* Heuristic OMI-equivalent screening on single-lead/median-beat features.
 * Complementary advisory only — does NOT replace 12-lead ECG or clinician review.
 */
static inline int ischa_omi_equivalent_eval(
    int qrs_ms,
    float st_j_mv,
    float st60_mv,
    float r_amp_mv,
    float s_amp_mv,
    float t_amp_mv,
    int is_v2
) {
    /* 1. Smith-Modified Sgarbossa (wide QRS / LBBB >= 120 ms) */
    if (qrs_ms >= 120) {
        float abs_s = fabsf(s_amp_mv);
        if (r_amp_mv > abs_s && st_j_mv >= 0.10f) {
            return ISCHA_OMI_EQ_SGARBOSSA;
        }
        if (is_v2 && s_amp_mv < -0.10f && st_j_mv <= -0.10f) {
            return ISCHA_OMI_EQ_SGARBOSSA;
        }
        if (s_amp_mv <= -0.20f && (st_j_mv / abs_s) >= 0.25f) {
            return ISCHA_OMI_EQ_SGARBOSSA;
        }
    }

    /* 2. De Winter pattern (precordial V2) */
    if (is_v2 && st_j_mv <= -0.10f && st60_mv > st_j_mv && t_amp_mv >= 0.40f) {
        if (r_amp_mv <= 0.05f || (t_amp_mv / r_amp_mv) >= 1.0f) {
            return ISCHA_OMI_EQ_DE_WINTER;
        }
    }

    /* 3. Wellens' pattern (precordial V2, narrow QRS) */
    if (is_v2 && qrs_ms < 120 && t_amp_mv <= -0.20f && fabsf(st60_mv) < 0.15f) {
        return ISCHA_OMI_EQ_WELLENS;
    }

    return ISCHA_OMI_EQ_NONE;
}

#ifdef __cplusplus
}
#endif

#endif /* ISCHA_DYNAMIC_TRIAGE_V4_H */
