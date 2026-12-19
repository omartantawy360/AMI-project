"""ECG signal preprocessing module.

Includes signal validation, anti-aliased filtering, resampling, normalization,
and synthetic ECG generation for unit testing.
"""

from typing import Optional, Tuple, Union
import numpy as np
from scipy import signal


def validate_signal_shape(
    data: np.ndarray,
    expected_channels: Optional[int] = 12,
    expected_samples: Optional[int] = None,
) -> np.ndarray:
    """Validate and ensure ECG signal array has shape (channels, samples).

    Accepts (channels, samples) or (samples, channels) and transposes to (channels, samples).

    Raises:
        ValueError: If input is not 2-dimensional or channel count doesn't match expected.
    """
    if not isinstance(data, np.ndarray):
        data = np.asarray(data, dtype=np.float32)

    if data.ndim != 2:
        raise ValueError(f"ECG signal must be a 2D array, got shape {data.shape}")

    # Standardize orientation: if shape is (samples, channels) where samples > channels
    if expected_channels is not None:
        if data.shape[0] != expected_channels and data.shape[1] == expected_channels:
            data = data.T
        elif data.shape[0] != expected_channels and data.shape[1] != expected_channels:
            raise ValueError(
                f"Expected {expected_channels} channels, but signal shape is {data.shape}"
            )

    if expected_samples is not None and data.shape[1] != expected_samples:
        raise ValueError(
            f"Expected {expected_samples} samples, but signal has {data.shape[1]} samples"
        )

    return data.astype(np.float32)


def check_missing_and_artifacts(
    ecg: np.ndarray,
    max_missing_ratio: float = 0.1,
    handle_missing: str = "zero_fill",
    min_variance: float = 1e-6,
) -> Tuple[np.ndarray, dict]:
    """Check for NaN/Inf values, flatline leads, and handle missing values.

    Args:
        ecg: 2D array of shape (channels, samples).
        max_missing_ratio: Maximum tolerable ratio of non-finite values before raising error.
        handle_missing: 'zero_fill' or 'error'.
        min_variance: Minimum signal variance per lead to detect flatlined/disconnected leads.

    Returns:
        Processed signal and a dictionary with signal quality diagnostics.
    """
    total_elements = ecg.size
    nan_mask = np.isnan(ecg)
    inf_mask = np.isinf(ecg)
    invalid_count = int(np.sum(nan_mask | inf_mask))
    invalid_ratio = invalid_count / total_elements

    if invalid_ratio > max_missing_ratio:
        raise ValueError(
            f"Signal contains {invalid_ratio:.2%} invalid samples (NaN/Inf), "
            f"exceeding max threshold {max_missing_ratio:.2%}"
        )

    out = ecg.copy()
    if invalid_count > 0:
        if handle_missing == "zero_fill":
            out[nan_mask | inf_mask] = 0.0
        elif handle_missing == "error":
            raise ValueError(f"Signal contains {invalid_count} NaN/Inf values")

    # Lead flatline detection
    channel_variances = np.var(out, axis=1)
    flatlined_channels = np.where(channel_variances < min_variance)[0].tolist()

    diagnostics = {
        "invalid_count": invalid_count,
        "invalid_ratio": invalid_ratio,
        "flatlined_channels": flatlined_channels,
        "channel_variances": channel_variances.tolist(),
    }
    return out, diagnostics


def apply_bandpass_filter(
    data: np.ndarray,
    fs: float,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """Apply zero-phase Butterworth bandpass filter along the sample axis (axis=1).

    Args:
        data: Array of shape (channels, samples).
        fs: Sampling frequency in Hz.
        lowcut: Lower cutoff frequency in Hz (typically 0.5 Hz for baseline drift).
        highcut: Upper cutoff frequency in Hz (typically 40 Hz for high-frequency noise).
        order: Filter order.

    Returns:
        Filtered signal array of same shape.
    """
    nyquist = 0.5 * fs
    if highcut >= nyquist:
        raise ValueError(
            f"Highcut frequency ({highcut} Hz) must be less than Nyquist frequency ({nyquist} Hz)"
        )
    if lowcut <= 0:
        raise ValueError(f"Lowcut frequency ({lowcut} Hz) must be positive")
    if lowcut >= highcut:
        raise ValueError(f"Lowcut ({lowcut} Hz) must be strictly less than highcut ({highcut} Hz)")

    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = signal.butter(order, [low, high], btype="bandpass")
    # Apply zero-phase forward-backward filtering to avoid phase distortion
    filtered = signal.filtfilt(b, a, data, axis=-1)
    return filtered.astype(np.float32)


def apply_notch_filter(
    data: np.ndarray,
    fs: float,
    notch_freq: float = 50.0,
    quality_factor: float = 30.0,
) -> np.ndarray:
    """Apply IIR notch filter to remove power-line interference (e.g. 50 Hz or 60 Hz)."""
    nyquist = 0.5 * fs
    if notch_freq >= nyquist:
        raise ValueError(
            f"Notch frequency ({notch_freq} Hz) must be less than Nyquist ({nyquist} Hz)"
        )
    b, a = signal.iirnotch(notch_freq / nyquist, quality_factor)
    filtered = signal.filtfilt(b, a, data, axis=-1)
    return filtered.astype(np.float32)


def resample_signal(
    data: np.ndarray,
    fs_in: float,
    fs_out: float,
) -> np.ndarray:
    """Resample ECG signal using polyphase anti-aliased filtering.

    Args:
        data: Array of shape (channels, samples).
        fs_in: Source sampling frequency in Hz.
        fs_out: Target sampling frequency in Hz.

    Returns:
        Resampled signal array.
    """
    if fs_in == fs_out:
        return data.copy()

    # Calculate integer up and down factors
    gcd = np.gcd(int(fs_out), int(fs_in))
    up = int(fs_out) // gcd
    down = int(fs_in) // gcd

    resampled = signal.resample_poly(data, up, down, axis=-1)
    return resampled.astype(np.float32)


def standardize_signal_length(
    data: np.ndarray,
    target_samples: int,
) -> np.ndarray:
    """Crop or zero-pad signal along axis 1 to guarantee exact target sample length."""
    channels, current_samples = data.shape
    if current_samples == target_samples:
        return data
    elif current_samples > target_samples:
        # Crop symmetrically from center
        start = (current_samples - target_samples) // 2
        return data[:, start : start + target_samples]
    else:
        # Zero-pad symmetrically
        pad_total = target_samples - current_samples
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        return np.pad(data, ((0, 0), (pad_left, pad_right)), mode="constant")


def normalize_record(
    data: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """Normalize each channel independently to zero mean and unit variance.

    Per-record normalization avoids data leakage between train and test splits.
    """
    mean = np.mean(data, axis=-1, keepdims=True)
    std = np.std(data, axis=-1, keepdims=True)
    return ((data - mean) / (std + eps)).astype(np.float32)


def preprocess_ecg(
    ecg: np.ndarray,
    fs: float = 100.0,
    expected_channels: int = 12,
    target_samples: Optional[int] = 1000,
    apply_bandpass: bool = True,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    apply_notch: bool = False,
    notch_freq: float = 50.0,
    normalize: bool = True,
) -> Tuple[np.ndarray, dict]:
    """Execute complete reproducible preprocessing pipeline on a single ECG recording."""
    # 1. Shape validation
    data = validate_signal_shape(ecg, expected_channels=expected_channels)

    # 2. Missing value & artifact check
    data, diagnostics = check_missing_and_artifacts(data)

    # 3. Filtering
    if apply_bandpass:
        data = apply_bandpass_filter(data, fs=fs, lowcut=lowcut, highcut=highcut)

    if apply_notch:
        data = apply_notch_filter(data, fs=fs, notch_freq=notch_freq)

    # 4. Length standardization
    if target_samples is not None:
        data = standardize_signal_length(data, target_samples)

    # 5. Normalization
    if normalize:
        data = normalize_record(data)

    return data, diagnostics


def generate_synthetic_ecg(
    n_channels: int = 12,
    n_samples: int = 1000,
    fs: float = 100.0,
    heart_rate_bpm: float = 60.0,
    noise_std: float = 0.02,
    ami_pattern: bool = False,
    random_seed: Optional[int] = None,
) -> np.ndarray:
    """Generate realistic synthetic multichannel ECG signal for software verification.

    DISCLAIMER: For unit testing and pipeline validation ONLY.
    Never treat as genuine medical data or clinical evidence.
    """
    if random_seed is not None:
        rng = np.random.RandomState(random_seed)
    else:
        rng = np.random.RandomState()

    duration = n_samples / fs
    t = np.linspace(0, duration, n_samples, endpoint=False)
    rr_interval = 60.0 / heart_rate_bpm

    signals = np.zeros((n_channels, n_samples), dtype=np.float32)

    # Synthesize P-QRS-T complexes across heartbeats
    num_beats = int(np.ceil(duration / rr_interval)) + 1
    beat_times = [i * rr_interval for i in range(num_beats)]

    for ch in range(n_channels):
        channel_signal = np.zeros(n_samples, dtype=np.float32)
        # Lead-dependent amplitude modulation
        amp_scale = 1.0 if ch < 6 else 1.2

        for t_beat in beat_times:
            # P wave: small Gaussian
            channel_signal += 0.15 * amp_scale * np.exp(-((t - (t_beat + 0.15)) ** 2) / (2 * (0.025**2)))
            # Q wave: small negative deflection
            channel_signal -= 0.10 * amp_scale * np.exp(-((t - (t_beat + 0.22)) ** 2) / (2 * (0.010**2)))
            # R wave: tall sharp positive deflection
            channel_signal += 1.00 * amp_scale * np.exp(-((t - (t_beat + 0.25)) ** 2) / (2 * (0.015**2)))
            # S wave: negative deflection
            channel_signal -= 0.25 * amp_scale * np.exp(-((t - (t_beat + 0.28)) ** 2) / (2 * (0.010**2)))

            # ST segment and T wave
            if ami_pattern and ch in [0, 1, 6, 7, 8]:  # Leads I, II, V1, V2, V3 (anterior/lateral)
                # STEMI-like elevated ST segment & tall peaked T-wave
                st_elev = 0.35 * amp_scale * np.exp(-((t - (t_beat + 0.35)) ** 2) / (2 * (0.040**2)))
                t_wave = 0.45 * amp_scale * np.exp(-((t - (t_beat + 0.45)) ** 2) / (2 * (0.050**2)))
                channel_signal += st_elev + t_wave
            else:
                # Normal T wave
                channel_signal += 0.25 * amp_scale * np.exp(-((t - (t_beat + 0.42)) ** 2) / (2 * (0.040**2)))

        # Add Gaussian noise
        noise = rng.normal(0, noise_std, size=n_samples).astype(np.float32)
        signals[ch] = channel_signal + noise

    return signals
