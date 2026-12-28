"""Dry-electrode ECG noise synthesis & MIT-BIH NSTDB-compatible injection.

Supports stress-testing Ischa v4 across controlled SNR levels (e.g., 24, 18, 12,
6, 0 dB) using either real MIT-BIH Noise Stress Test Database (NSTDB) records
(`bw`, `ma`, `em`) when available locally/on Kaggle, or physiologically
matched synthetic counterparts when NSTDB is absent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, resample_poly

VALID_MODES = ("bw", "ma", "em", "mixed")


def _bandpass(x: np.ndarray, fs: float, low_hz: float, high_hz: float, order: int = 2) -> np.ndarray:
    nyq = 0.5 * fs
    lo = max(1e-4, low_hz / nyq)
    hi = min(0.99, high_hz / nyq)
    if lo >= hi:
        return x
    b, a = butter(order, [lo, hi], btype="band")
    return filtfilt(b, a, x, axis=-1)


def _lowpass(x: np.ndarray, fs: float, cutoff_hz: float, order: int = 2) -> np.ndarray:
    nyq = 0.5 * fs
    cut = min(0.99, max(1e-4, cutoff_hz / nyq))
    b, a = butter(order, cut, btype="low")
    return filtfilt(b, a, x, axis=-1)


def synthesize_dry_electrode_noise(
    shape: Tuple[int, ...],
    fs: float = 500.0,
    mode: str = "mixed",
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Synthesize dry-electrode artifact waveforms matching NSTDB categories.

    Modes:
      - ``bw``: Baseline wander (< 0.5 Hz respiratory + slow electrode drift).
      - ``ma``: Muscle artifact (bursty 20-120 Hz EMG, capped below Nyquist).
      - ``em``: Electrode motion (low-freq 0.5-5 Hz step/impulsive bursts).
      - ``mixed``: Weighted sum of ``bw``, ``ma``, and ``em``.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported noise mode '{mode}'. Expected one of {VALID_MODES}.")
    if rng is None:
        rng = np.random.default_rng(42)

    if len(shape) == 1:
        n_ch, length = 1, shape[0]
        squeeze = True
    elif len(shape) == 2:
        n_ch, length = shape
        squeeze = False
    else:
        raise ValueError(f"Expected 1D or 2D shape, got {shape}.")

    t = np.arange(length, dtype=np.float64) / float(fs)
    out = np.zeros((n_ch, length), dtype=np.float64)

    def _unit_std(arr: np.ndarray) -> np.ndarray:
        s = np.std(arr)
        return arr / s if s > 1e-12 else arr

    for c in range(n_ch):
        parts = []
        if mode in ("bw", "mixed"):
            f1 = rng.uniform(0.12, 0.35)
            f2 = rng.uniform(0.03, 0.10)
            p1 = rng.uniform(0.0, 2.0 * np.pi)
            p2 = rng.uniform(0.0, 2.0 * np.pi)
            bw = np.sin(2.0 * np.pi * f1 * t + p1) + 0.6 * np.sin(2.0 * np.pi * f2 * t + p2)
            bw += 0.3 * _lowpass(rng.normal(0.0, 1.0, size=length), fs, cutoff_hz=0.45)
            parts.append((0.40, _unit_std(bw)))

        if mode in ("ma", "mixed"):
            raw = rng.normal(0.0, 1.0, size=length)
            hi_hz = min(120.0, 0.45 * fs)
            lo_hz = min(20.0, 0.25 * fs)
            emg = _bandpass(raw, fs, low_hz=lo_hz, high_hz=hi_hz)
            # Modulate with smooth burst envelope to mimic intermittent muscle tension
            env = 0.35 + 0.65 * np.abs(np.sin(2.0 * np.pi * rng.uniform(0.3, 1.2) * t + rng.uniform(0, np.pi)))
            parts.append((0.35, _unit_std(emg * env)))

        if mode in ("em", "mixed"):
            raw_em = rng.normal(0.0, 1.0, size=length)
            em = _bandpass(raw_em, fs, low_hz=0.5, high_hz=min(5.0, 0.35 * fs))
            # Add 1-3 localized motion bumps (dry-electrode slip)
            n_bumps = int(rng.integers(1, 4))
            for _ in range(n_bumps):
                center = rng.uniform(0.1 * t[-1], 0.9 * t[-1])
                width = rng.uniform(0.15, 0.55)
                amp = rng.uniform(1.5, 3.0) * rng.choice([-1.0, 1.0])
                em += amp * np.exp(-0.5 * ((t - center) / width) ** 2)
            parts.append((0.45, _unit_std(em)))

        if mode == "mixed":
            combined = sum(w * sig for w, sig in parts)
        else:
            combined = parts[0][1]
        out[c] = _unit_std(combined)

    return out[0].astype(np.float32) if squeeze else out.astype(np.float32)


def inject_noise_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix ``noise`` into ``clean`` at exact per-lead ``snr_db``.

    ``clean`` and ``noise`` may be shape ``(L,)`` or ``(C, L)``. If ``noise`` is
    1D and ``clean`` is 2D, the noise is broadcast across channels.
    """
    x = np.asarray(clean, dtype=np.float64)
    n = np.asarray(noise, dtype=np.float64)
    if x.ndim == 1:
        x_2d = x[np.newaxis, :]
        squeeze = True
    elif x.ndim == 2:
        x_2d = x
        squeeze = False
    else:
        raise ValueError(f"Expected 1D or 2D clean signal, got {x.shape}.")

    if n.ndim == 1:
        n_2d = np.broadcast_to(n[np.newaxis, :], x_2d.shape).copy()
    elif n.ndim == 2:
        if n.shape != x_2d.shape:
            raise ValueError(f"Noise shape {n.shape} does not match clean shape {x_2d.shape}.")
        n_2d = n
    else:
        raise ValueError(f"Expected 1D or 2D noise signal, got {n.shape}.")

    ratio = 10.0 ** (-float(snr_db) / 20.0)
    noisy = np.empty_like(x_2d)
    for c in range(x_2d.shape[0]):
        sig_power = float(np.mean(x_2d[c] ** 2))
        noise_power = float(np.mean(n_2d[c] ** 2))
        if sig_power <= 1e-18 or noise_power <= 1e-18:
            noisy[c] = x_2d[c]
            continue
        scale = np.sqrt(sig_power / noise_power) * ratio
        noisy[c] = x_2d[c] + scale * n_2d[c]

    return noisy[0].astype(np.float32) if squeeze else noisy.astype(np.float32)


def _try_load_nstdb_record(nstdb_dir: Path, rec_name: str, length: int, fs: float, rng: np.random.Generator) -> Optional[np.ndarray]:
    """Load a random slice from an MIT-BIH NSTDB record if ``wfdb`` and files exist."""
    hea = nstdb_dir / f"{rec_name}.hea"
    if not hea.exists():
        return None
    try:
        import wfdb  # type: ignore

        rec = wfdb.rdrecord(str(nstdb_dir / rec_name))
        sig = np.asarray(rec.p_signal, dtype=np.float64).T  # (n_ch, N)
        src_fs = float(rec.fs)
        if abs(src_fs - fs) > 1e-3:
            up = int(round(fs))
            down = int(round(src_fs))
            g = int(np.gcd(up, down))
            sig = resample_poly(sig, up // g, down // g, axis=-1)
        if sig.shape[1] < length:
            return None
        start = int(rng.integers(0, sig.shape[1] - length + 1))
        ch = int(rng.integers(0, sig.shape[0]))
        return sig[ch, start : start + length].astype(np.float32)
    except Exception:
        return None


def load_nstdb_or_synthetic_noise(
    nstdb_dir: Optional[str | Path],
    length: int,
    fs: float = 500.0,
    mode: str = "mixed",
    n_channels: int = 4,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, str]:
    """Return ``(noise_CxL, source_label)`` from NSTDB if present, else synthetic."""
    if rng is None:
        rng = np.random.default_rng(42)

    if nstdb_dir is not None:
        nd = Path(nstdb_dir)
        if nd.exists():
            rec_modes = ("bw", "ma", "em") if mode == "mixed" else (mode,)
            loaded = []
            for m in rec_modes:
                arr = _try_load_nstdb_record(nd, m, length, fs, rng)
                if arr is not None:
                    loaded.append(arr)
            if len(loaded) == len(rec_modes):
                # Build per-channel linear combination so each lead has slightly different phase/gain
                out = np.zeros((n_channels, length), dtype=np.float32)
                for c in range(n_channels):
                    comb = np.zeros(length, dtype=np.float64)
                    for base in loaded:
                        shift = int(rng.integers(0, max(1, length // 4)))
                        gain = float(rng.uniform(0.7, 1.3))
                        comb += gain * np.roll(base, shift)
                    std = float(np.std(comb))
                    out[c] = (comb / std).astype(np.float32) if std > 1e-12 else comb.astype(np.float32)
                return out, "nstdb"

    synth = synthesize_dry_electrode_noise((n_channels, length), fs=fs, mode=mode, rng=rng)
    return synth, "synthetic"
