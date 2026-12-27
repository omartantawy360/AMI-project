"""Deterministic clinical explainability for Ischa v3 ECG screening.

Generates structured English and Arabic clinical explanations directly from
500 Hz Median-Beat features (and optional personal resting baseline delta)
for territory-aware ST/T interpretation on ESP32-S3 or web/clinical dashboards.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ami_detection.median_beat import extract_median_beat_features


LEAD_TERRITORY_EN: Dict[str, str] = {
    "V1": "Septal",
    "V2": "Anterior/Septal",
    "V3": "Anterior",
    "V4": "Anterior",
    "V5": "Lateral",
    "V6": "Lateral",
    "I": "High Lateral",
    "aVL": "High Lateral",
    "II": "Inferior",
    "III": "Inferior",
    "aVF": "Inferior",
}

LEAD_TERRITORY_AR: Dict[str, str] = {
    "V1": "الحاجزي",
    "V2": "الأمامي",
    "V3": "الأمامي",
    "V4": "الأمامي",
    "V5": "الجانبي",
    "V6": "الجانبي",
    "I": "الجانبي العلوي",
    "aVL": "الجانبي العلوي",
    "II": "السفلي",
    "III": "السفلي",
    "aVF": "السفلي",
}


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except Exception:
        return default


def _risk_tier(prob: float, threshold: float) -> str:
    p = _safe_float(prob, 0.0)
    thr = _safe_float(threshold, 0.45)
    if p >= max(0.85, thr + 0.30):
        return "CRITICAL"
    if p >= thr:
        return "HIGH"
    if p >= max(0.20, thr * 0.55):
        return "BORDERLINE"
    return "LOW"


def explain_ami_prediction(
    ecg_4l_500hz: np.ndarray,
    model_prob: float,
    fs: float = 500.0,
    lead_names: Sequence[str] = ("I", "II", "V2", "V5"),
    baseline_ecg_4l: Optional[np.ndarray] = None,
    threshold: float = 0.45,
    culprit_probs: Optional[Dict[str, float]] = None,
    arrhythmia_probs: Optional[Dict[str, float]] = None,
    conformal_status: Optional[str] = None,
) -> Dict[str, Any]:
    """Produce deterministic territory-aware clinical explanations for a scan."""
    leads = [str(l) for l in lead_names]
    prob = float(np.clip(_safe_float(model_prob, 0.0), 0.0, 1.0))
    thr = float(np.clip(_safe_float(threshold, 0.45), 0.01, 0.99))
    tier = _risk_tier(prob, thr)

    arr = np.asarray(ecg_4l_500hz, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 10:
        return {
            "model_prob": round(prob, 4),
            "threshold": round(thr, 4),
            "risk_tier": tier,
            "is_flat_or_invalid": True,
            "reasons_en": ["Invalid or empty ECG buffer; clinical morphology unavailable."],
            "reasons_ar": ["إشارة رسم القلب غير صالحة أو فارغة؛ تعذر استخراج التفسير الطبي."],
            "vitals": {"hr_bpm": 0.0, "rmssd_ms": 0.0, "sdnn_ms": 0.0, "n_beats": 0},
            "per_lead_summary": {},
        }

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    is_flat = bool(np.std(arr) < 1e-5)
    if is_flat:
        return {
            "model_prob": round(prob, 4),
            "threshold": round(thr, 4),
            "risk_tier": "LOW" if prob < thr else tier,
            "is_flat_or_invalid": True,
            "reasons_en": ["Flatline / lead-off signal detected; re-seat electrodes before trusting alert."],
            "reasons_ar": ["تم اكتشاف خط مسطح أو فصل قطب؛ يرجى إعادة تثبيت الأقطاب قبل اعتماد النتيجة."],
            "vitals": {"hr_bpm": 0.0, "rmssd_ms": 0.0, "sdnn_ms": 0.0, "n_beats": 0},
            "per_lead_summary": {},
        }

    try:
        curr_feats = extract_median_beat_features(arr, fs=float(fs), lead_names=leads)
    except Exception:
        curr_feats = {}

    base_feats: Dict[str, float] = {}
    if baseline_ecg_4l is not None:
        b_arr = np.nan_to_num(np.asarray(baseline_ecg_4l, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if b_arr.ndim == 2 and b_arr.shape[0] == arr.shape[0] and np.std(b_arr) >= 1e-5:
            try:
                base_feats = extract_median_beat_features(b_arr, fs=float(fs), lead_names=leads)
            except Exception:
                base_feats = {}

    hr_bpm = _safe_float(curr_feats.get("global_hr_bpm"), 75.0)
    rmssd_ms = _safe_float(curr_feats.get("global_rmssd_ms"), 0.0)
    sdnn_ms = _safe_float(curr_feats.get("global_sdnn_ms"), 0.0)
    n_beats = int(round(_safe_float(curr_feats.get("global_n_beats"), 0.0)))

    per_lead: Dict[str, Dict[str, Optional[float]]] = {}
    reasons_en: List[str] = []
    reasons_ar: List[str] = []

    for lead in leads:
        terr_en = LEAD_TERRITORY_EN.get(lead, "Regional")
        terr_ar = LEAD_TERRITORY_AR.get(lead, "موضعي")

        j_amp = _safe_float(curr_feats.get(f"{lead}_j_amp"), 0.0)
        st_40 = _safe_float(curr_feats.get(f"{lead}_st40", curr_feats.get(f"{lead}_st_40", 0.0)), 0.0)
        st_60 = _safe_float(curr_feats.get(f"{lead}_st60", curr_feats.get(f"{lead}_st_60", 0.0)), 0.0)
        st_80 = _safe_float(curr_feats.get(f"{lead}_st80", curr_feats.get(f"{lead}_st_80", 0.0)), 0.0)
        st_slope = _safe_float(curr_feats.get(f"{lead}_st_slope"), 0.0)
        t_r_ratio = _safe_float(curr_feats.get(f"{lead}_t_r_ratio"), 0.0)
        qrs_ptp = _safe_float(curr_feats.get(f"{lead}_qrs_ptp"), 0.0)

        delta_st60: Optional[float] = None
        if base_feats and (f"{lead}_st60" in base_feats or f"{lead}_st_60" in base_feats):
            base_st60 = base_feats.get(f"{lead}_st60", base_feats.get(f"{lead}_st_60", 0.0))
            delta_st60 = round(st_60 - _safe_float(base_st60, 0.0), 4)

        per_lead[lead] = {
            "j_amp": round(j_amp, 4),
            "st_40": round(st_40, 4),
            "st_60": round(st_60, 4),
            "st_80": round(st_80, 4),
            "st_slope": round(st_slope, 5),
            "t_r_ratio": round(t_r_ratio, 4),
            "qrs_ptp": round(qrs_ptp, 4),
            "delta_st60": delta_st60,
        }

        if delta_st60 is not None and abs(delta_st60) >= 0.12:
            direction_en = "upward" if delta_st60 > 0 else "downward"
            direction_ar = "ارتفاع" if delta_st60 > 0 else "انخفاض"
            reasons_en.append(
                f"Acute {direction_en} ST shift vs personal baseline in {lead} ({delta_st60:+.2f})"
            )
            reasons_ar.append(
                f"تغيّر حاد ({direction_ar}) في قطعة ST مقارنة بخط الأساس الشخصي في {lead} ({delta_st60:+.2f})"
            )

        if st_60 >= 0.15 or j_amp >= 0.15:
            reasons_en.append(f"{terr_en} ST elevation in {lead} (ST60={st_60:+.2f})")
            reasons_ar.append(f"ارتفاع في قطعة ST في الجانب {terr_ar} ({lead}: ST60={st_60:+.2f})")
        elif st_60 <= -0.15 or st_80 <= -0.15:
            reasons_en.append(f"{terr_en} ST depression in {lead} (ST60={st_60:+.2f})")
            reasons_ar.append(f"انخفاض في قطعة ST في الجانب {terr_ar} ({lead}: ST60={st_60:+.2f})")

        if t_r_ratio >= 0.75:
            reasons_en.append(f"Prominent hyperacute T-wave morphology in {lead} (T/R={t_r_ratio:.2f})")
            reasons_ar.append(f"موجة T بارزة/حادة نسبياً في {lead} (T/R={t_r_ratio:.2f})")
        elif t_r_ratio <= -0.35:
            reasons_en.append(f"T-wave inversion pattern in {lead} (T/R={t_r_ratio:.2f})")
            reasons_ar.append(f"انقلاب في موجة T في {lead} (T/R={t_r_ratio:.2f})")

    if hr_bpm >= 105.0:
        reasons_en.append(f"Elevated resting heart rate ({hr_bpm:.0f} bpm)")
        reasons_ar.append(f"تسارع في معدل ضربات القلب ({hr_bpm:.0f} نبضة/دقيقة)")
    elif 1.0 <= hr_bpm < 50.0:
        reasons_en.append(f"Low heart rate / bradycardia ({hr_bpm:.0f} bpm)")
        reasons_ar.append(f"تباطؤ في معدل ضربات القلب ({hr_bpm:.0f} نبضة/دقيقة)")

    culprit_summary: Optional[Dict[str, Any]] = None
    if culprit_probs:
        artery_scores = {
            k: round(_safe_float(v, 0.0), 4)
            for k, v in culprit_probs.items()
            if k in ("LAD", "LCx", "RCA")
        }
        vf_vt_score = round(_safe_float(culprit_probs.get("VF_VT"), 0.0), 4)
        top_art = max(artery_scores.items(), key=lambda kv: kv[1]) if artery_scores else ("", 0.0)
        culprit_summary = {
            "probs": {k: round(_safe_float(v, 0.0), 4) for k, v in culprit_probs.items()},
            "top_artery": top_art[0] if top_art[1] >= 0.45 else None,
            "top_prob": top_art[1] if top_art[0] else 0.0,
            "vf_vt_watch": bool(vf_vt_score >= 0.45),
        }
        if prob >= thr and top_art[0] and top_art[1] >= 0.45:
            reasons_en.append(
                f"Suspected culprit artery: {top_art[0]} ({top_art[1]*100:.0f}%)"
            )
            reasons_ar.append(
                f"اشتباه الشريان المسدود: {top_art[0]} ({top_art[1]*100:.0f}%)"
            )
        if vf_vt_score >= 0.45:
            reasons_en.append(
                f"Elevated lethal arrhythmia risk watch: VF/VT ({vf_vt_score*100:.0f}%)"
            )
            reasons_ar.append(
                f"تحذير ارتفاع خطر اضطراب النبض الخطير: VF/VT ({vf_vt_score*100:.0f}%)"
            )

    arrhythmia_summary: Optional[Dict[str, Any]] = None
    if arrhythmia_probs:
        arr_clean = {k: round(_safe_float(v, 0.0), 4) for k, v in arrhythmia_probs.items()}
        afib_p = _safe_float(arrhythmia_probs.get("AFIB_AFLT"), 0.0)
        arrhythmia_summary = {
            "probs": arr_clean,
            "afib_detected": bool(afib_p >= 0.50),
        }
        if afib_p >= 0.50:
            reasons_en.append(
                f"AFib/AFlutter co-screen positive ({afib_p*100:.0f}%)"
            )
            reasons_ar.append(
                f"رصد محتمل للرفرفة الأذينية AFib/AFlutter ({afib_p*100:.0f}%)"
            )

    if conformal_status == "UNCERTAIN_RETAKE":
        reasons_en.insert(0, "Uncertain scan — hold still 10s and retake")
        reasons_ar.insert(0, "قياس غير حاسم — يرجى الثبات 10 ثوانٍ وإعادة الفحص")

    if not reasons_en:
        if prob >= thr:
            reasons_en.append(
                f"Subtle multi-lead morphology pattern flagged by neural model (p={prob:.2f} >= {thr:.2f})"
            )
            reasons_ar.append(
                f"نمط كهربائي دقيق عبر عدة أقطاب رصده الذكاء الاصطناعي (احتمال={prob:.2f})"
            )
        else:
            reasons_en.append("No significant ST/T deviation detected across analyzed leads.")
            reasons_ar.append("لم يتم رصد تغيّرات ملحوظة في قطعة ST أو موجة T عبر الأقطاب.")

    result: Dict[str, Any] = {
        "model_prob": round(prob, 4),
        "threshold": round(thr, 4),
        "risk_tier": tier,
        "is_flat_or_invalid": False,
        "reasons_en": reasons_en,
        "reasons_ar": reasons_ar,
        "vitals": {
            "hr_bpm": round(hr_bpm, 2),
            "rmssd_ms": round(rmssd_ms, 2),
            "sdnn_ms": round(sdnn_ms, 2),
            "n_beats": n_beats,
        },
        "per_lead_summary": per_lead,
    }
    if conformal_status is not None:
        result["conformal_status"] = conformal_status
    if culprit_summary is not None:
        result["culprit_artery"] = culprit_summary
    if arrhythmia_summary is not None:
        result["arrhythmia_coscreen"] = arrhythmia_summary
    return result
