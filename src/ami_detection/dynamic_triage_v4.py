"""Python mirror of Ischa v4 Dynamic Triage (ST-Trend + Severity Grade 0-3).

Matches `exports/esp32_s3/ischa_dynamic_triage_v4.h` exactly so the ESP32-S3
C99 heuristic layer can be unit-tested and demonstrated cleanly on PC/web.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Tuple

TREND_INSUFFICIENT = 0
TREND_STABLE = 1
TREND_EVOLVING = 2
TREND_ACUTE_SURGE = 3

TREND_EVOLVING_MV_PER_MIN = 0.015
TREND_SURGE_MV_PER_MIN = 0.050

GRADE_0_NONE = 0
GRADE_1_HYPERACUTE = 1
GRADE_2_ST_ELEV = 2
GRADE_3_QRS_DIST = 3

TREND_LABELS = {
    TREND_INSUFFICIENT: "insufficient",
    TREND_STABLE: "stable",
    TREND_EVOLVING: "evolving",
    TREND_ACUTE_SURGE: "acute_surge",
}

DIFF_NONE = 0
DIFF_CONSIDER_POSTERIOR = 1
DIFF_CONSIDER_PERICARDITIS = 2

ALERT_NO_CLEAR_AMI_TROPONIN_WARN = 0
ALERT_RETAKE_10S = 1
ALERT_URGENT_EVAL = 2
ALERT_EMERGENCY_SIREN = 3

MAX_CONSECUTIVE_RETAKES = 2
VIRTUAL_12L_ADVISORY_TAG = "VIRTUAL_NOT_FOR_INTERVENTION"

OMI_EQ_NONE = 0
OMI_EQ_SGARBOSSA = 1
OMI_EQ_DE_WINTER = 2
OMI_EQ_WELLENS = 3

OMI_EQ_LABELS = {
    OMI_EQ_NONE: "none",
    OMI_EQ_SGARBOSSA: "smith_modified_sgarbossa",
    OMI_EQ_DE_WINTER: "de_winter",
    OMI_EQ_WELLENS: "wellens",
}


@dataclass
class ClinicalSafetyDecision:
    alert_level: int
    serial_recheck_min: int
    vf_vt_er_report_note: bool
    diff_flag: int
    virtual_12l_tag: str
    patient_message_en: str
    patient_message_ar: str


def evaluate_differential_flag(st_i: float, st_ii: float, st_v2: float, st_v5: float) -> int:
    """Heuristic reciprocal/diffuse check for Posterior MI and Pericarditis."""
    if st_i >= 0.08 and st_ii >= 0.08 and st_v2 >= 0.08 and st_v5 >= 0.08:
        return DIFF_CONSIDER_PERICARDITIS
    if st_v2 <= -0.10 and max(st_i, st_ii, st_v5) < 0.10:
        return DIFF_CONSIDER_POSTERIOR
    return DIFF_NONE


def evaluate_clinical_safety_policy(
    conformal_status: int,
    consecutive_retakes: int,
    patient_has_symptoms: bool,
    confirmed_2of3: bool,
    vf_vt_prob: float,
    vf_vt_thr: float = 0.24,
    st_i: float = 0.0,
    st_ii: float = 0.0,
    st_v2: float = 0.0,
    st_v5: float = 0.0,
) -> ClinicalSafetyDecision:
    """3-tier safety policy preventing infinite retakes, false reassurance & alarm fatigue."""
    diff = evaluate_differential_flag(st_i, st_ii, st_v2, st_v5)
    serial_min = 15 if patient_has_symptoms else 0

    if conformal_status == 2 and confirmed_2of3:
        level = ALERT_EMERGENCY_SIREN
        msg_en = "High-risk acute MI pattern confirmed (2-of-3). Call emergency services (123) immediately."
        msg_ar = "تم تأكيد نمط جلطة قلبية عالية الخطورة (2 من 3). اتصل بالإسعاف (123) فوراً."
    elif (conformal_status == 1 and (patient_has_symptoms or consecutive_retakes >= MAX_CONSECUTIVE_RETAKES)) or (
        conformal_status == 2 and not confirmed_2of3
    ):
        level = ALERT_URGENT_EVAL
        msg_en = "Inconclusive or unconfirmed high-risk reading. Seek urgent ER evaluation (12-Lead + Troponin)."
        msg_ar = "قراءة غير حاسمة أو غير مؤكدة عالية الخطورة. توجّه للطوارئ فوراً لعمل رسم قلب 12 قطب وتحليل Troponin."
    elif conformal_status == 1:
        level = ALERT_RETAKE_10S
        msg_en = "Hold still for 10 seconds and retake ECG. Do not ignore chest pain."
        msg_ar = "اثبت 10 ثوانٍ وأعد الفحص. لا تتجاهل أي ألم في الصدر."
    else:
        level = ALERT_NO_CLEAR_AMI_TROPONIN_WARN
        msg_en = (
            "No clear acute MI pattern on this ECG — this does NOT rule out ECG-silent NSTEMI. "
            "If you have chest pain or shortness of breath, go to the ER for a Troponin blood test."
        )
        msg_ar = (
            "لا توجد علامات جلطة واضحة في رسم القلب الحالي — هذا لا ينفي NSTEMI الصامتة. "
            "عند وجود ألم صدر أو ضيق تنفس، توجّه للطوارئ لعمل تحليل Troponin فوراً."
        )

    # Silent secondary ER note only — never a separate screaming siren (prevents alarm fatigue)
    vf_vt_note = bool(level >= ALERT_URGENT_EVAL and vf_vt_prob >= vf_vt_thr)

    return ClinicalSafetyDecision(
        alert_level=level,
        serial_recheck_min=serial_min,
        vf_vt_er_report_note=vf_vt_note,
        diff_flag=diff,
        virtual_12l_tag=VIRTUAL_12L_ADVISORY_TAG,
        patient_message_en=msg_en,
        patient_message_ar=msg_ar,
    )


@dataclass
class DynamicTriageResult:
    trend_state: int
    trend_label: str
    dst_dt_mv_per_min: float
    severity_grade: int
    escalation_boost: bool


class StTrendTracker:
    """3-sample sliding window tracking dST/dt in mV/min."""

    def __init__(self) -> None:
        self._buf: Deque[Tuple[float, float]] = deque(maxlen=3)

    def push(self, st60_mv: float, timestamp_sec: float) -> None:
        self._buf.append((float(timestamp_sec), float(st60_mv)))

    def evaluate(self) -> Tuple[int, float]:
        if len(self._buf) < 2:
            return TREND_INSUFFICIENT, 0.0
        t0 = self._buf[0][0]
        ts = [(t - t0) / 60.0 for t, _ in self._buf]
        ys = [y for _, y in self._buf]
        mean_t = sum(ts) / len(ts)
        mean_y = sum(ys) / len(ys)
        num = sum((t - mean_t) * (y - mean_y) for t, y in zip(ts, ys))
        den = sum((t - mean_t) ** 2 for t in ts)
        slope = (num / den) if den > 1e-6 else 0.0
        abs_slope = abs(slope)
        if abs_slope >= TREND_SURGE_MV_PER_MIN:
            return TREND_ACUTE_SURGE, slope
        if abs_slope >= TREND_EVOLVING_MV_PER_MIN:
            return TREND_EVOLVING, slope
        return TREND_STABLE, slope


def evaluate_severity_grade(
    st60_mv: float,
    t_to_r_ratio: float,
    j_to_r_ratio: float,
    is_precordial: bool = True,
) -> int:
    """Sclarovsky-Birnbaum-inspired ischemia severity grade (0-3)."""
    st_thr = 0.15 if is_precordial else 0.10
    if st60_mv >= st_thr:
        if j_to_r_ratio >= 0.50:
            return GRADE_3_QRS_DIST
        return GRADE_2_ST_ELEV
    if t_to_r_ratio >= 1.00 and st60_mv >= 0.02:
        return GRADE_1_HYPERACUTE
    return GRADE_0_NONE


def evaluate_dynamic_triage(
    tracker: StTrendTracker,
    st60_mv: float,
    t_to_r_ratio: float,
    j_to_r_ratio: float,
    is_precordial: bool = True,
) -> DynamicTriageResult:
    trend_state, slope = tracker.evaluate()
    grade = evaluate_severity_grade(st60_mv, t_to_r_ratio, j_to_r_ratio, is_precordial)
    return DynamicTriageResult(
        trend_state=trend_state,
        trend_label=TREND_LABELS[trend_state],
        dst_dt_mv_per_min=round(slope, 5),
        severity_grade=grade,
        escalation_boost=(trend_state >= TREND_EVOLVING or grade >= GRADE_2_ST_ELEV),
    )


def evaluate_omi_equivalent(
    qrs_ms: int,
    st_j_mv: float,
    st60_mv: float,
    r_amp_mv: float,
    s_amp_mv: float,
    t_amp_mv: float,
    is_v2: bool = True,
) -> Tuple[int, str, str, str]:
    """Mirror of C99 `ischa_omi_equivalent_eval` for OMI-equivalent screening.

    Returns ``(code, label, advisory_en, advisory_ar)``.
    """
    # 1. Smith-Modified Sgarbossa (wide QRS / LBBB >= 120 ms)
    if qrs_ms >= 120:
        abs_s = abs(s_amp_mv)
        concordant_ste = r_amp_mv > abs_s and st_j_mv >= 0.10
        concordant_std = is_v2 and s_amp_mv < -0.10 and st_j_mv <= -0.10
        excessive_disc = s_amp_mv <= -0.20 and (st_j_mv / abs_s) >= 0.25
        if concordant_ste or concordant_std or excessive_disc:
            return (
                OMI_EQ_SGARBOSSA,
                OMI_EQ_LABELS[OMI_EQ_SGARBOSSA],
                "Wide-QRS OMI equivalent (Smith-Modified Sgarbossa pattern). Urgent 12-lead ECG & ER evaluation required.",
                "نمط مكافئ لانسداد شرياني مع QRS عريض (Smith-Modified Sgarbossa). مطلوب رسم قلب 12 قطب وتقييم طوارئ فوري.",
            )

    # 2. De Winter pattern (precordial V2)
    if is_v2 and st_j_mv <= -0.10 and st60_mv > st_j_mv and t_amp_mv >= 0.40:
        if r_amp_mv <= 0.05 or (t_amp_mv / r_amp_mv) >= 1.0:
            return (
                OMI_EQ_DE_WINTER,
                OMI_EQ_LABELS[OMI_EQ_DE_WINTER],
                "De Winter-like pattern (upsloping V2 ST depression + tall T-wave; LAD OMI equivalent). Urgent ER evaluation.",
                "نمط مشابه لـ De Winter (انخفاض ST صاعد في V2 مع موجة T عالية — مكافئ لانسداد LAD). توجّه للطوارئ فوراً.",
            )

    # 3. Wellens' pattern (precordial V2, narrow QRS)
    if is_v2 and qrs_ms < 120 and t_amp_mv <= -0.20 and abs(st60_mv) < 0.15:
        return (
            OMI_EQ_WELLENS,
            OMI_EQ_LABELS[OMI_EQ_WELLENS],
            "Wellens'-like pattern (deep V2 T-wave inversion, near-isoelectric ST; critical LAD risk). Avoid stress test; seek urgent ER evaluation.",
            "نمط مشابه لـ Wellens (انقلاب عميق لموجة T في V2 مع ST شبه مستوٍ — خطر حرج في LAD). تجنب اختبار المجهود وتوجّه للطوارئ.",
        )

    return (
        OMI_EQ_NONE,
        OMI_EQ_LABELS[OMI_EQ_NONE],
        "No heuristic OMI-equivalent pattern triggered.",
        "لا يوجد نمط مكافئ OMI ظاهر بالقواعد الاسترشادية.",
    )


def summarize_triage_dict(res: DynamicTriageResult) -> Dict[str, object]:
    return {
        "trend_state": res.trend_state,
        "trend_label": res.trend_label,
        "dst_dt_mv_per_min": res.dst_dt_mv_per_min,
        "severity_grade": res.severity_grade,
        "escalation_boost": res.escalation_boost,
    }
