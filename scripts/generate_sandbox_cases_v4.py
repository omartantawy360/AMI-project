"""Generate 5 Judge Sandbox demonstration cases using real IschaV4Pipeline weights.

Outputs ``web-v1/public/sandbox_cases_v4.json`` with clearly labeled synthetic
demonstration waveforms scored offline by the quantized C99 INT8 headers in
``exports/esp32_s3/``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
for _p in (str(ROOT_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ami_detection.dry_electrode_noise import inject_noise_at_snr, synthesize_dry_electrode_noise
from ami_detection.dynamic_triage_v4 import StTrendTracker
from ami_detection.pipeline_v4 import IschaV4Pipeline


def _build_ecg(
    fs: float = 500.0,
    sec: float = 10.0,
    st_i: float = 0.0,
    st_ii: float = 0.0,
    st_v2: float = 0.0,
    st_v5: float = 0.0,
    t_v2: float = 0.32,
    hr_bpm: float = 68.0,
    seed: int = 0,
) -> np.ndarray:
    t = np.arange(int(fs * sec), dtype=np.float32) / fs
    out = np.zeros((4, len(t)), dtype=np.float32)
    rr = 60.0 / hr_bpm
    gains = [
        (0.65, st_i, 0.18),
        (0.85, st_ii, 0.22),
        (1.10, st_v2, t_v2),
        (0.90, st_v5, 0.24),
    ]
    c = 0.45
    while c + 0.32 < sec:
        for ch, (r_g, st_g, t_g) in enumerate(gains):
            out[ch] += -0.18 * r_g * np.exp(-0.5 * ((t - (c - 0.032)) / 0.009) ** 2)
            out[ch] += r_g * np.exp(-0.5 * ((t - c) / 0.015) ** 2)
            out[ch] += -0.26 * r_g * np.exp(-0.5 * ((t - (c + 0.030)) / 0.010) ** 2)
            out[ch] += st_g * np.exp(-0.5 * ((t - (c + 0.11)) / 0.055) ** 2)
            out[ch] += t_g * np.exp(-0.5 * ((t - (c + 0.24)) / 0.045) ** 2)
        c += rr
    rng = np.random.default_rng(seed)
    for ch in range(4):
        out[ch] += 0.03 * np.sin(2.0 * np.pi * (0.28 + 0.03 * ch) * t + ch * 0.7)
        out[ch] += rng.normal(0.0, 0.004, size=len(t)).astype(np.float32)
    out -= out.mean(axis=1, keepdims=True)
    return out


def build_sandbox_cases(pipeline: IschaV4Pipeline) -> List[Dict[str, Any]]:
    fs = 500.0
    step = 10
    clean_base = _build_ecg(fs=fs, seed=10)
    base_emb = pipeline.extract_embedding(clean_base)

    # Case 1: Clean resting sinus
    c1_ecg = _build_ecg(fs=fs, seed=11)
    c1_res = pipeline.run(c1_ecg, fs=fs, baseline_embedding=base_emb, include_gradcam=True, gradcam_downsample=step)

    # Case 2: Anterior STEMI-like + evolving ST trend + symptoms + PAT shock watch
    c2_ecg = _build_ecg(fs=fs, st_v2=0.28, st_v5=0.10, t_v2=0.52, hr_bpm=108.0, seed=22)
    tr2 = StTrendTracker()
    tr2.push(0.08, 0.0)
    tr2.push(0.18, 120.0)
    tr2.push(0.28, 240.0)
    c2_res = pipeline.run(
        c2_ecg,
        fs=fs,
        baseline_embedding=base_emb,
        pat_ms=262.0,
        baseline_pat_ms=220.0,
        patient_has_symptoms=True,
        confirmed_2of3=True,
        include_gradcam=True,
        gradcam_downsample=step,
        trend_tracker=tr2,
        omi_features={"qrs_ms": 96, "st_j_mv": 0.24, "st60_mv": 0.28, "t_to_r_ratio": 0.52, "j_to_r_ratio": 0.22, "r_amp_mv": 1.1, "s_amp_mv": -0.28, "t_amp_mv": 0.52, "is_v2": True, "hr_bpm": 108.0, "st_v2": 0.28, "st_v5": 0.10},
    )

    # Case 3: Chronic stable baseline shift (Personal Baseline compares against itself)
    c3_base = _build_ecg(fs=fs, st_v2=0.14, seed=30)
    c3_cur = _build_ecg(fs=fs, st_v2=0.145, seed=31)
    c3_emb = pipeline.extract_embedding(c3_base)
    tr3 = StTrendTracker()
    tr3.push(0.14, 0.0)
    tr3.push(0.142, 120.0)
    tr3.push(0.145, 240.0)
    c3_res = pipeline.run(c3_cur, fs=fs, baseline_embedding=c3_emb, include_gradcam=True, gradcam_downsample=step, trend_tracker=tr3)

    # Case 4: OMI Equivalent (De Winter pattern)
    c4_ecg = _build_ecg(fs=fs, st_v2=-0.16, t_v2=0.72, hr_bpm=98.0, seed=44)
    c4_res = pipeline.run(
        c4_ecg,
        fs=fs,
        baseline_embedding=base_emb,
        patient_has_symptoms=True,
        include_gradcam=True,
        gradcam_downsample=step,
        omi_features={"qrs_ms": 94, "st_j_mv": -0.18, "st60_mv": -0.05, "r_amp_mv": 0.45, "s_amp_mv": -0.30, "t_amp_mv": 0.68, "is_v2": True, "hr_bpm": 98.0},
    )

    # Case 5: Severe 0 dB dry-electrode noise (rejected by tightened SQI gate)
    rng = np.random.default_rng(55)
    noise = synthesize_dry_electrode_noise(clean_base.shape, fs=fs, mode="mixed", rng=rng)
    c5_ecg = inject_noise_at_snr(clean_base, noise, snr_db=0.0)
    c5_res = pipeline.run(c5_ecg, fs=fs, baseline_embedding=base_emb)

    specs = [
        ("clean_sinus", "Clean Resting Sinus", "نبض طبيعي هادئ", "Synthetic demo waveform matching personal baseline.", c1_ecg, c1_res),
        ("anterior_stemi", "Anterior STEMI-like + PAT", "اشتباه جلطة أمامية + PAT", "V2 ST elevation with evolving trend, chest pain, and ΔPAT shift.", c2_ecg, c2_res),
        ("chronic_stable", "Chronic Stable Baseline", "مريض قلب مزمن مستقر", "Fixed baseline offset compared against patient's own resting fingerprint.", c3_cur, c3_res),
        ("de_winter_omi", "De Winter OMI Equivalent", "مكافئ De Winter (V2)", "Upsloping V2 ST depression + tall hyperacute T-wave heuristic.", c4_ecg, c4_res),
        ("noise_0db", "Severe 0 dB Dry-Electrode Noise", "ضوضاء أقطاب جافة 0 dB", "Mixed bw+ma+em artifact caught & blocked by tightened SQI gate.", c5_ecg, c5_res),
    ]

    cases: List[Dict[str, Any]] = []
    for cid, title_en, title_ar, desc, ecg, res in specs:
        entry: Dict[str, Any] = {
            "id": cid,
            "title_en": title_en,
            "title_ar": title_ar,
            "description": desc,
            "synthetic_demo": True,
            "leads": ["I", "II", "V2", "V5"],
            "effective_fs_hz": round(fs / step, 1),
            "ecg_preview": [[round(float(v), 4) for v in ch[::step]] for ch in ecg],
            "result": res,
        }
        cases.append(entry)
    return cases


def main() -> None:
    pipeline = IschaV4Pipeline.from_headers(device="cpu")
    cases = build_sandbox_cases(pipeline)
    payload = {
        "schema": "ischa.sandbox_cases.v4",
        "model_source": "exports/esp32_s3/*_v4_int8.h (real quantized weights)",
        "disclaimer": "Synthetic demonstration waveforms scored by real Ischa v4 INT8 header weights. Not clinical patient data.",
        "cases": cases,
    }
    out_path = ROOT_DIR / "web-v1" / "public" / "sandbox_cases_v4.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {len(cases)} cases)")
    for c in cases:
        r = c["result"]
        print(f"  - {c['id']}: status={r['status']}, conf={r.get('conformal_label', '—')}, omi={r.get('omi_equivalent', {}).get('label', '—')}")


if __name__ == "__main__":
    main()
