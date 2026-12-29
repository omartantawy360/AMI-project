"""Structural tests for Phase 4 C99 on-device signal feature extractor header."""

from __future__ import annotations

from pathlib import Path

HDR_PATH = Path(__file__).resolve().parents[1] / "exports" / "esp32_s3" / "ischa_signal_features_v4.h"


def test_c99_signal_features_header_exports_expected_symbols() -> None:
    text = HDR_PATH.read_text(encoding="utf-8")
    for sym in (
        "ISCHA_SIGNAL_FEATURES_V4_H",
        "IschaBeatMorphology",
        "ischa_detect_r_peak_idx",
        "ischa_extract_beat_st_t",
        "ischa_detect_ppg_foot_sec",
    ):
        assert sym in text, f"Missing symbol {sym} in {HDR_PATH.name}"
    assert "malloc(" not in text
    assert "calloc(" not in text
    assert "realloc(" not in text
