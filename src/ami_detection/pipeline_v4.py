"""Unified end-to-end runtime pipeline for Ischa v4 (CardioGuard Band).

Wires every standalone module in ``src/ami_detection/`` into a single clean,
typed orchestrator that loads quantized INT8 weights directly from the tracked
C99 headers in ``exports/esp32_s3/`` (zero ``.pt`` or PTB-XL dependency).

Strict clinical execution order:
  1. IMU motion gate (``check_imu_rest``)
  2. Tightened Signal Quality Index gate (``assess_signal_quality``)
  3. 500 Hz Median-Beat ST/T/HRV feature summary (``extract_median_beat_features``)
  4. Stage2-4L backbone -> 128-d embedding + raw logit
  5. PersonalBaselineDeltaHead + Temperature scaling (T=1.373191)
  6. Mondrian Conformal Gate (alpha=0.02, [0.2365, 0.7398])
  7. Culprit Artery + Arrhythmia Co-Screen multi-task heads
  8. Dynamic Triage (ST-Trend + Severity Grade 0-3) + OMI Equivalents + PAT Shock
  9. 3-Tier Clinical Safety Policy (never says "normal", Troponin warning)
 10. Optional 1D Grad-CAM explanation payload
 11. Offline ER Handoff JSON/FHIR-ready packet
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from ami_detection.architectures import EdgeStudentResNetSE
from ami_detection.decision_engine import check_imu_rest
from ami_detection.dynamic_triage_v4 import (
    StTrendTracker,
    evaluate_clinical_safety_policy,
    evaluate_dynamic_triage,
    evaluate_omi_equivalent,
    summarize_triage_dict,
)
from ami_detection.er_handoff import build_er_handoff_packet, serialize_er_handoff_json
from ami_detection.gradcam_1d import compute_stage2_gradcam_1d, export_gradcam_demo_payload
from ami_detection.median_beat import extract_median_beat_features
from ami_detection.multitask_heads_v4 import EmbeddingMultiLabelHead
from ami_detection.pat_shock_v4 import SHOCK_NONE, SHOCK_LABELS, evaluate_pat_shock_risk
from ami_detection.personal_baseline_v3 import PersonalBaselineDeltaHead
from ami_detection.sqi import apply_temperature_scaling, assess_signal_quality, sigmoid_np

# Canonical v4.1-conformal002 operating point (mirrors metrics_manifest.json)
DELTA_TEMP = 1.373191
STAGE2_TEMP = 1.891253
CONF_LOW = 0.2365
CONF_HIGH = 0.7398
VF_VT_THR = 0.24

CULPRIT_NAMES = ("LAD", "RCA", "LCx", "VF_VT")
ARRHYTHMIA_NAMES = ("AFIB_AFLT", "TACHY", "BRADY", "CONDUCTION")
CONFORMAL_LABELS = {0: "NO_CLEAR_AMI", 1: "RETAKE", 2: "AMI"}

DEFAULT_EXPORT_DIR = Path(__file__).resolve().parents[2] / "exports" / "esp32_s3"

_ARR_RE = re.compile(
    r"static\s+const\s+(int8_t|float)\s+([A-Za-z0-9_]+)\s*\[\s*(\d+)\s*\]\s*=\s*\{([^}]*)\}\s*;"
)
_SCALAR_RE = re.compile(
    r"static\s+const\s+float\s+([A-Za-z0-9_]+)\s*=\s*([+-]?[0-9.eE+-]+)f?\s*;"
)


def _parse_c99_header(path: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    text = path.read_text(encoding="utf-8")
    arrays: Dict[str, np.ndarray] = {}
    scalars: Dict[str, float] = {}
    for dtype_s, name, size_s, body in _ARR_RE.findall(text):
        expected = int(size_s)
        dt = np.int8 if dtype_s == "int8_t" else np.float32
        vals = np.fromstring(body.replace("f", ""), sep=",", dtype=dt)
        if vals.size != expected:
            raise ValueError(f"{path.name}: {name} expected {expected} elems, got {vals.size}")
        arrays[name] = vals
    for name, val_s in _SCALAR_RE.findall(text):
        scalars[name] = float(val_s)
    return arrays, scalars


def _load_stage2(path: Path) -> EdgeStudentResNetSE:
    arrs, _ = _parse_c99_header(path)
    prefix = "cg_stage2_chest_4lead_v4_"
    model = EdgeStudentResNetSE(in_channels=4, base_channels=32, num_classes=1, dropout=0.0).eval()
    sd = model.state_dict()
    for key in list(sd.keys()):
        sym = prefix + key.replace(".", "_")
        if key.endswith("num_batches_tracked"):
            if sym in arrs:
                sd[key] = torch.tensor(int(arrs[sym][0]), dtype=sd[key].dtype)
            continue
        q_sym = f"{sym}__q"
        s_sym = f"{sym}__scale"
        if q_sym in arrs and s_sym in arrs:
            deq = arrs[q_sym].astype(np.float32) * float(arrs[s_sym][0])
            sd[key] = torch.from_numpy(deq.reshape(sd[key].shape))
        elif sym in arrs:
            sd[key] = torch.from_numpy(arrs[sym].astype(np.float32).reshape(sd[key].shape))
        else:
            raise KeyError(f"Missing symbol {sym} in {path.name}")
    model.load_state_dict(sd, strict=True)
    return model


def _load_delta(path: Path) -> PersonalBaselineDeltaHead:
    arrs, scalars = _parse_c99_header(path)
    prefix = "ischa_personal_delta_v3_"
    model = PersonalBaselineDeltaHead(emb_dim=128, hidden_dim=64, dropout=0.0).eval()
    sd = model.state_dict()
    for key in list(sd.keys()):
        sym = prefix + key.replace(".", "_")
        scale_sym = f"{sym}_scale"
        deq = arrs[sym].astype(np.float32) * scalars[scale_sym]
        sd[key] = torch.from_numpy(deq.reshape(sd[key].shape))
    model.load_state_dict(sd, strict=True)
    return model


def _load_multitask(path: Path, prefix: str) -> EmbeddingMultiLabelHead:
    arrs, scalars = _parse_c99_header(path)
    model = EmbeddingMultiLabelHead(emb_dim=128, num_outputs=4, hidden_dim=64, dropout=0.0).eval()
    sd = model.state_dict()
    sd["norm.weight"] = torch.from_numpy(arrs[f"{prefix}_ln_w"].astype(np.float32))
    sd["norm.bias"] = torch.from_numpy(arrs[f"{prefix}_ln_b"].astype(np.float32))
    sd["fc1.weight"] = torch.from_numpy(
        (arrs[f"{prefix}_fc1_w"].astype(np.float32) * scalars[f"{prefix}_fc1_scale"]).reshape(64, 128)
    )
    sd["fc1.bias"] = torch.from_numpy(arrs[f"{prefix}_fc1_b"].astype(np.float32))
    sd["fc2.weight"] = torch.from_numpy(
        (arrs[f"{prefix}_fc2_w"].astype(np.float32) * scalars[f"{prefix}_fc2_scale"]).reshape(4, 64)
    )
    sd["fc2.bias"] = torch.from_numpy(arrs[f"{prefix}_fc2_b"].astype(np.float32))
    model.load_state_dict(sd, strict=True)
    return model


def _classify_conformal(prob: float) -> int:
    if prob >= CONF_HIGH:
        return 2
    if prob <= CONF_LOW:
        return 0
    return 1


class IschaV4Pipeline:
    """Single end-to-end inference & safety orchestrator for Ischa v4."""

    def __init__(
        self,
        stage2: EdgeStudentResNetSE,
        delta_head: PersonalBaselineDeltaHead,
        culprit_head: EmbeddingMultiLabelHead,
        arrhythmia_head: EmbeddingMultiLabelHead,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.stage2 = stage2.to(self.device).eval()
        self.delta_head = delta_head.to(self.device).eval()
        self.culprit_head = culprit_head.to(self.device).eval()
        self.arrhythmia_head = arrhythmia_head.to(self.device).eval()

    @classmethod
    def from_headers(
        cls,
        export_dir: Optional[str | Path] = None,
        device: str = "cpu",
    ) -> "IschaV4Pipeline":
        exp = Path(export_dir) if export_dir is not None else DEFAULT_EXPORT_DIR
        return cls(
            stage2=_load_stage2(exp / "cardioguard_stage2_chest_4lead_v4_int8.h"),
            delta_head=_load_delta(exp / "ischa_personal_delta_v3_int8.h"),
            culprit_head=_load_multitask(exp / "ischa_culprit_artery_v4_int8.h", "ischa_culprit_v4"),
            arrhythmia_head=_load_multitask(exp / "ischa_arrhythmia_coscreen_v4_int8.h", "ischa_arrhythmia_v4"),
            device=device,
        )

    def extract_embedding(self, ecg_4xL: np.ndarray) -> np.ndarray:
        arr = np.asarray(ecg_4xL, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != 4:
            raise ValueError(f"Expected ecg_4xL shape (4, L), got {arr.shape}.")
        with torch.no_grad():
            x = torch.from_numpy(arr).unsqueeze(0).to(self.device)
            emb = self.stage2.extract_embedding(x).squeeze(0).cpu().numpy()
        return emb.astype(np.float32)

    def run(
        self,
        ecg_4xL: np.ndarray,
        fs: float = 500.0,
        baseline_embedding: Optional[np.ndarray] = None,
        accel_xyz: Optional[np.ndarray] = None,
        pat_ms: Optional[float] = None,
        baseline_pat_ms: Optional[float] = None,
        patient_has_symptoms: bool = False,
        consecutive_retakes: int = 0,
        confirmed_2of3: bool = False,
        include_gradcam: bool = False,
        gradcam_downsample: int = 10,
        device_id: str = "ISCHA-ESP32S3-001",
        trend_tracker: Optional[StTrendTracker] = None,
        omi_features: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        arr = np.asarray(ecg_4xL, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != 4:
            raise ValueError(f"Expected ecg_4xL shape (4, L), got {arr.shape}.")

        # 1. IMU motion gate
        imu = check_imu_rest(accel_xyz)
        if not imu["is_stationary"]:
            return {
                "status": "REJECTED_MOTION",
                "imu": imu,
                "sqi": None,
                "er_handoff": None,
                "er_handoff_json": None,
            }

        # 2. Tightened Signal Quality Index gate
        sqi = assess_signal_quality(arr, fs=int(round(fs)))
        if not sqi["is_acceptable"]:
            return {
                "status": "REJECTED_SQI",
                "imu": imu,
                "sqi": sqi,
                "er_handoff": None,
                "er_handoff_json": None,
            }

        # 3. 500 Hz Median-Beat morphology summary (graceful fallback on synthetic inputs)
        try:
            mb = extract_median_beat_features(arr, fs=float(fs))
        except Exception:
            mb = {}

        # 4. Stage2-4L backbone -> embedding + raw logit
        with torch.no_grad():
            x = torch.from_numpy(arr).unsqueeze(0).to(self.device)
            emb_t = self.stage2.extract_embedding(x)
            s2_logit = float(self.stage2.head(emb_t).squeeze().item())
            s2_prob = float(apply_temperature_scaling(np.array([s2_logit]), STAGE2_TEMP)[0])

            # 5. Personal Baseline Delta + Temperature calibration
            if baseline_embedding is None:
                base_emb_t = emb_t
                baseline_mode = "self_reference"
            else:
                base_emb_t = torch.as_tensor(
                    np.asarray(baseline_embedding, dtype=np.float32).reshape(1, 128),
                    device=self.device,
                )
                baseline_mode = "personal_baseline"

            delta_logit = float(self.delta_head(emb_t, base_emb_t).squeeze().item())
            ami_prob = float(apply_temperature_scaling(np.array([delta_logit]), DELTA_TEMP)[0])

            # 7. Multi-task heads reusing the exact same 128-d embedding
            culprit_raw = self.culprit_head(emb_t).squeeze(0).cpu().numpy()
            arr_raw = self.arrhythmia_head(emb_t).squeeze(0).cpu().numpy()

        culprit_probs = {
            name: round(float(p), 4)
            for name, p in zip(CULPRIT_NAMES, sigmoid_np(culprit_raw))
        }
        arrhythmia_probs = {
            name: round(float(p), 4)
            for name, p in zip(ARRHYTHMIA_NAMES, sigmoid_np(arr_raw))
        }

        # 6. Mondrian Conformal Uncertainty Gate
        conf_status = _classify_conformal(ami_prob)

        # 8. Dynamic triage, OMI equivalents, and PAT shock-risk monitor
        st_feats = omi_features or {}
        st60_mv = float(st_feats.get("st60_mv", mb.get("max_abs_st60", 0.0)))
        t_to_r = float(st_feats.get("t_to_r_ratio", mb.get("min_t_r_ratio", 0.3)))
        j_to_r = float(st_feats.get("j_to_r_ratio", 0.0))
        tracker = trend_tracker if trend_tracker is not None else StTrendTracker()
        triage_res = evaluate_dynamic_triage(tracker, st60_mv=st60_mv, t_to_r_ratio=t_to_r, j_to_r_ratio=j_to_r)

        omi_code, omi_label, omi_en, omi_ar = evaluate_omi_equivalent(
            qrs_ms=int(st_feats.get("qrs_ms", 92)),
            st_j_mv=float(st_feats.get("st_j_mv", st60_mv)),
            st60_mv=st60_mv,
            r_amp_mv=float(st_feats.get("r_amp_mv", 0.8)),
            s_amp_mv=float(st_feats.get("s_amp_mv", -0.25)),
            t_amp_mv=float(st_feats.get("t_amp_mv", 0.25)),
            is_v2=bool(st_feats.get("is_v2", True)),
        )

        if pat_ms is not None and baseline_pat_ms is not None:
            hr_bpm = float(st_feats.get("hr_bpm", mb.get("hr_bpm", 78.0)))
            pat_res = evaluate_pat_shock_risk(
                pat_ms=float(pat_ms),
                baseline_pat_ms=float(baseline_pat_ms),
                hr_bpm=hr_bpm,
                ami_alert_active=(conf_status == 2),
            )
            delta_pat_ms: Optional[float] = pat_res.delta_pat_ms
            shock_label = pat_res.risk_label
            shock_escalate = pat_res.priority_escalate
        else:
            delta_pat_ms = None
            shock_label = SHOCK_LABELS[SHOCK_NONE]
            shock_escalate = False

        # 9. 3-Tier Clinical Safety Policy
        safety = evaluate_clinical_safety_policy(
            conformal_status=conf_status,
            consecutive_retakes=consecutive_retakes,
            patient_has_symptoms=patient_has_symptoms,
            confirmed_2of3=confirmed_2of3,
            vf_vt_prob=culprit_probs["VF_VT"],
            vf_vt_thr=VF_VT_THR,
            st_i=float(st_feats.get("st_i", 0.0)),
            st_ii=float(st_feats.get("st_ii", 0.0)),
            st_v2=float(st_feats.get("st_v2", 0.0)),
            st_v5=float(st_feats.get("st_v5", 0.0)),
        )

        # 10. Optional 1D Grad-CAM attribution
        gradcam_payload: Optional[Dict[str, Any]] = None
        if include_gradcam:
            gc = compute_stage2_gradcam_1d(self.stage2, arr, device=self.device, fs=fs)
            gradcam_payload = export_gradcam_demo_payload(arr, gc, fs=fs, downsample=gradcam_downsample)

        # 11. Offline ER Handoff JSON/FHIR-ready packet
        handoff = build_er_handoff_packet(
            device_id=device_id,
            ami_prob=ami_prob,
            conformal_status=conf_status,
            confirmed_2of3=confirmed_2of3,
            alert_level=safety.alert_level,
            patient_message_en=safety.patient_message_en,
            patient_message_ar=safety.patient_message_ar,
            trend_label=triage_res.trend_label,
            dst_dt_mv_per_min=triage_res.dst_dt_mv_per_min,
            severity_grade=triage_res.severity_grade,
            omi_equivalent=omi_label,
            pat_ms=pat_ms,
            delta_pat_ms=delta_pat_ms,
            shock_risk_label=shock_label,
            culprit_probs={k: culprit_probs[k] for k in ("LAD", "RCA", "LCx")},
            vf_vt_er_report_note=safety.vf_vt_er_report_note,
            arrhythmia_probs=arrhythmia_probs,
            sqi_score=float(sqi["sqi_score"]),
            serial_recheck_min=safety.serial_recheck_min,
        )

        return {
            "status": "OK",
            "baseline_mode": baseline_mode,
            "imu": imu,
            "sqi": sqi,
            "stage2_logit": round(s2_logit, 5),
            "stage2_prob": round(s2_prob, 5),
            "delta_logit": round(delta_logit, 5),
            "ami_prob": round(ami_prob, 5),
            "conformal_status": conf_status,
            "conformal_label": CONFORMAL_LABELS[conf_status],
            "culprit_probs": culprit_probs,
            "arrhythmia_probs": arrhythmia_probs,
            "dynamic_triage": summarize_triage_dict(triage_res),
            "omi_equivalent": {
                "code": omi_code,
                "label": omi_label,
                "advisory_en": omi_en,
                "advisory_ar": omi_ar,
            },
            "pat_shock": {
                "pat_ms": pat_ms,
                "delta_pat_ms": delta_pat_ms,
                "risk_label": shock_label,
                "priority_escalate": shock_escalate,
            },
            "safety_policy": {
                "alert_level": safety.alert_level,
                "serial_recheck_min": safety.serial_recheck_min,
                "vf_vt_er_report_note": safety.vf_vt_er_report_note,
                "diff_flag": safety.diff_flag,
                "virtual_12l_tag": safety.virtual_12l_tag,
                "patient_message_en": safety.patient_message_en,
                "patient_message_ar": safety.patient_message_ar,
            },
            "gradcam": gradcam_payload,
            "er_handoff": handoff,
            "er_handoff_json": serialize_er_handoff_json(handoff, compact=True),
        }
