"""ECG signal preprocessing module with zero-phase filtering and patient-isolated scaling.

CRITICAL BIOMEDICAL SIGNAL PROCESSING PRINCIPLE:
Bandpass filtering uses exclusively zero-phase forward-backward filtering (`scipy.signal.filtfilt`).
Standard causal IIR filters introduce non-linear phase delay tau(w) = -d theta/dw,
which distorts the S-wave trough and shifts the J-point, creating artificial ST elevation
or concealing true ischemic ST depression. Zero-phase filtering mathematically ensures
theta(w) = 0 across all frequencies, preserving true J-point amplitude and ST slope.

Includes:
- Zero-phase Butterworth bandpass filter (scipy.signal.filtfilt).
- Zero-phase power-line notch filter (50/60 Hz).
- select_leads for lead-subset investigations (all_12, lead_I, reduced_3).
- ECGStandardScaler fitted strictly on training data to guarantee zero leakage.
- Missing value, artifact, and shape validation utilities.
"""

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import signal

logger = logging.getLogger(__name__)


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
    padlen: Optional[int] = None,
) -> np.ndarray:
    """Apply zero-phase Butterworth bandpass filter along the sample axis (axis=-1).

    Uses scipy.signal.filtfilt exclusively to guarantee zero phase distortion
    (theta(w) = 0), safeguarding J-point amplitude and ST segment morphology.

    Args:
        data: Array of shape (channels, samples) or (samples,).
        fs: Sampling frequency in Hz.
        lowcut: Lower cutoff frequency in Hz (typically 0.5 Hz for baseline wander).
        highcut: Upper cutoff frequency in Hz (typically 40.0 Hz for HF EMG noise).
        order: Filter order (default 4).
        padlen: Padding length for filtfilt boundary condition (default None).

    Returns:
        Filtered signal array of identical shape and float32 dtype.
    """
    nyquist = 0.5 * fs
    if highcut >= nyquist:
        raise ValueError(
            f"Highcut frequency ({highcut} Hz) must be strictly less than Nyquist frequency ({nyquist} Hz)"
        )
    if lowcut <= 0:
        raise ValueError(f"Lowcut frequency ({lowcut} Hz) must be strictly positive")
    if lowcut >= highcut:
        raise ValueError(f"Lowcut ({lowcut} Hz) must be strictly less than highcut ({highcut} Hz)")

    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = signal.butter(order, [low, high], btype="bandpass")

    # Forward-backward zero-phase filtering along sample dimension
    filtered = signal.filtfilt(b, a, data, axis=-1, padlen=padlen)
    return filtered.astype(np.float32)


def apply_notch_filter(
    data: np.ndarray,
    fs: float,
    notch_freq: float = 50.0,
    quality_factor: float = 30.0,
) -> np.ndarray:
    """Apply zero-phase IIR notch filter to remove power-line interference (50/60 Hz)."""
    nyquist = 0.5 * fs
    if notch_freq >= nyquist:
        raise ValueError(
            f"Notch frequency ({notch_freq} Hz) must be less than Nyquist ({nyquist} Hz)"
        )
    b, a = signal.iirnotch(notch_freq / nyquist, quality_factor)
    filtered = signal.filtfilt(b, a, data, axis=-1)
    return filtered.astype(np.float32)


def select_leads(
    signal_arr: np.ndarray,
    lead_names: Sequence[str],
    target_leads: Sequence[str],
) -> np.ndarray:
    """Select a specific subset of ECG leads from a multi-channel signal array.

    Enables systematic simulation of reduced-lead configurations:
    - 'all_12': Full 12-lead standard ECG.
    - 'lead_I': Single-lead smartwatch baseline.
    - 'reduced_3': E.g. ['I', 'II', 'V2'].

    Args:
        signal_arr: ECG array of shape (channels, samples).
        lead_names: List/tuple of channel names in signal_arr order.
        target_leads: List/tuple of target channel names to select.

    Returns:
        Subsampled ECG array of shape (len(target_leads), samples).

    Raises:
        ValueError: If any target lead is not found in lead_names.
    """
    if signal_arr.ndim != 2:
        raise ValueError(f"Expected 2D array of shape (channels, samples), got {signal_arr.shape}")

    if signal_arr.shape[0] != len(lead_names):
        raise ValueError(
            f"Channel count in signal ({signal_arr.shape[0]}) does not match "
            f"number of lead names provided ({len(lead_names)})."
        )

    indices = []
    for lead in target_leads:
        try:
            idx = list(lead_names).index(lead)
            indices.append(idx)
        except ValueError:
            raise ValueError(
                f"Target lead '{lead}' not present in signal lead names: {list(lead_names)}"
            )

    return signal_arr[indices, :].copy()


class ECGStandardScaler:
    """Standardizes ECG signals by removing mean and scaling to unit variance.

    CRITICAL LEAKAGE RULE:
    The scaler MUST be fitted strictly on the training set (e.g. Folds 1-8).
    Transform is then applied to validation (Fold 9) and test (Fold 10) sets
    using the learned training statistics, preventing data leakage.

    Supports:
    - Per-channel normalization (calculates mean & std for each ECG lead independently).
    - Global normalization (calculates global mean & std across all leads).
    """

    def __init__(self, per_channel: bool = True, epsilon: float = 1e-8):
        """
        Args:
            per_channel: If True, computes separate statistics per lead channel.
            epsilon: Small constant added to denominator to prevent division by zero.
        """
        self.per_channel = per_channel
        self.epsilon = epsilon
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.is_fitted_: bool = False

    def fit(self, X: Union[np.ndarray, Sequence[np.ndarray]]) -> "ECGStandardScaler":
        """Fit scaler on training data signals.

        Args:
            X: 3D array of shape (n_records, channels, samples),
               or 2D array of shape (channels, samples),
               or sequence of 2D arrays.

        Returns:
            Self (fitted scaler).
        """
        if isinstance(X, (list, tuple)):
            # Sequence of 2D arrays (channels, samples)
            stacked = np.stack(X, axis=0)  # (n_records, channels, samples)
        elif isinstance(X, np.ndarray):
            if X.ndim == 2:
                # Single record or concatenated records along sample axis
                stacked = X[np.newaxis, ...]  # (1, channels, samples)
            elif X.ndim == 3:
                stacked = X
            else:
                raise ValueError(f"Expected 2D or 3D array, got ndim={X.ndim}")
        else:
            raise TypeError(f"Unsupported data type for fit: {type(X)}")

        if self.per_channel:
            # Compute mean and std over records (axis 0) and samples (axis 2)
            # Resulting shape: (channels, 1)
            self.mean_ = np.mean(stacked, axis=(0, 2), keepdims=True)[0]  # (channels, 1)
            self.std_ = np.std(stacked, axis=(0, 2), keepdims=True)[0]   # (channels, 1)
        else:
            # Global scalar across all channels and samples
            self.mean_ = np.array([[np.mean(stacked)]], dtype=np.float32)
            self.std_ = np.array([[np.std(stacked)]], dtype=np.float32)

        self.is_fitted_ = True
        return self

    def transform(self, X: Union[np.ndarray, Sequence[np.ndarray]]) -> Union[np.ndarray, List[np.ndarray]]:
        """Transform ECG signals using fitted training statistics.

        Args:
            X: 2D array (channels, samples), 3D array (n_records, channels, samples),
               or sequence of 2D arrays.

        Returns:
            Standardized array(s) of identical shape.
        """
        if not self.is_fitted_ or self.mean_ is None or self.std_ is None:
            raise RuntimeError("ECGStandardScaler must be fitted on training data before transform.")

        denom = self.std_ + self.epsilon

        if isinstance(X, (list, tuple)):
            return [
                ((arr - self.mean_) / denom).astype(np.float32)
                for arr in X
            ]
        elif isinstance(X, np.ndarray):
            if X.ndim == 2:
                # (channels, samples)
                return ((X - self.mean_) / denom).astype(np.float32)
            elif X.ndim == 3:
                # (n_records, channels, samples)
                # Reshape mean_ and std_ for broadcasting: (1, channels, 1)
                mean_3d = self.mean_[np.newaxis, ...]
                std_3d = denom[np.newaxis, ...]
                return ((X - mean_3d) / std_3d).astype(np.float32)
            else:
                raise ValueError(f"Expected 2D or 3D array, got ndim={X.ndim}")
        else:
            raise TypeError(f"Unsupported data type for transform: {type(X)}")

    def fit_transform(self, X: Union[np.ndarray, Sequence[np.ndarray]]) -> Union[np.ndarray, List[np.ndarray]]:
        """Fit scaler and transform training signals in one call."""
        return self.fit(X).transform(X)

    def inverse_transform(self, X: Union[np.ndarray, Sequence[np.ndarray]]) -> Union[np.ndarray, List[np.ndarray]]:
        """Reverse the standardization to recover original scale."""
        if not self.is_fitted_ or self.mean_ is None or self.std_ is None:
            raise RuntimeError("ECGStandardScaler must be fitted before inverse_transform.")

        denom = self.std_ + self.epsilon

        if isinstance(X, (list, tuple)):
            return [
                ((arr * denom) + self.mean_).astype(np.float32)
                for arr in X
            ]
        elif isinstance(X, np.ndarray):
            if X.ndim == 2:
                return ((X * denom) + self.mean_).astype(np.float32)
            elif X.ndim == 3:
                mean_3d = self.mean_[np.newaxis, ...]
                std_3d = denom[np.newaxis, ...]
                return ((X * std_3d) + mean_3d).astype(np.float32)
            else:
                raise ValueError(f"Expected 2D or 3D array, got ndim={X.ndim}")
        else:
            raise TypeError(f"Unsupported data type for inverse_transform: {type(X)}")


def resample_signal(
    signal_data: np.ndarray,
    fs_in: float,
    fs_out: float,
) -> np.ndarray:
    """Resample ECG signal using polyphase filtering to avoid aliasing."""
    if fs_in == fs_out:
        return signal_data.copy()

    orig_samples = signal_data.shape[-1]
    target_samples = int(round(orig_samples * fs_out / fs_in))
    resampled = signal.resample(signal_data, target_samples, axis=-1)
    return resampled.astype(np.float32)


def standardize_signal_length(
    signal_data: np.ndarray,
    target_samples: int,
    pad_mode: str = "edge",
) -> np.ndarray:
    """Standardize sample length by cropping or edge-padding."""
    current_samples = signal_data.shape[-1]
    if current_samples == target_samples:
        return signal_data

    if current_samples > target_samples:
        return signal_data[..., :target_samples].copy()

    pad_width = [(0, 0)] * (signal_data.ndim - 1) + [(0, target_samples - current_samples)]
    return np.pad(signal_data, pad_width, mode=pad_mode)


def preprocess_ecg(
    signal_data: np.ndarray,
    fs: float,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    order: int = 4,
    apply_notch: bool = False,
    notch_freq: float = 50.0,
    expected_channels: Optional[int] = None,
    expected_samples: Optional[int] = None,
) -> np.ndarray:
    """Complete zero-phase preprocessing pipeline for a single ECG record.

    Steps:
    1. Validate dimensions and orientation -> (channels, samples).
    2. Check missing values and flatlines.
    3. Apply zero-phase Butterworth bandpass filter.
    4. Optional zero-phase notch filter.
    """
    data = validate_signal_shape(
        signal_data,
        expected_channels=expected_channels,
        expected_samples=expected_samples,
    )
    clean_data, _ = check_missing_and_artifacts(data)
    filtered = apply_bandpass_filter(clean_data, fs=fs, lowcut=lowcut, highcut=highcut, order=order)
    if apply_notch and fs > (2.0 * notch_freq):
        filtered = apply_notch_filter(filtered, fs=fs, notch_freq=notch_freq)
    return filtered.astype(np.float32)


def generate_synthetic_ecg(
    n_channels: int = 12,
    n_samples: int = 1000,
    fs: float = 100.0,
    heart_rate_bpm: float = 60.0,
    ami_pattern: bool = False,
    random_seed: Optional[int] = None,
) -> np.ndarray:
    """Generate reproducible synthetic multi-lead ECG waveform for testing.

    Includes realistic P-Q-R-S-T complexes and optional ST-elevation AMI morphology.
    """
    if random_seed is not None:
        rng = np.random.RandomState(random_seed)
    else:
        rng = np.random.RandomState()

    duration_sec = n_samples / fs
    t = np.linspace(0, duration_sec, n_samples, endpoint=False)
    rr_sec = 60.0 / heart_rate_bpm
    n_beats = int(np.ceil(duration_sec / rr_sec)) + 1
    r_peaks = np.array([i * rr_sec + 0.2 for i in range(n_beats)])

    signals = np.zeros((n_channels, n_samples), dtype=np.float32)

    for ch in range(n_channels):
        lead_scale = 1.0 + 0.1 * (ch % 3)
        lead_sig = np.zeros(n_samples, dtype=np.float32)

        for rp in r_peaks:
            dt = t - rp
            # P wave
            lead_sig += 0.15 * lead_scale * np.exp(-((dt + 0.16) ** 2) / (2 * 0.02**2))
            # Q wave
            lead_sig -= 0.15 * lead_scale * np.exp(-((dt + 0.03) ** 2) / (2 * 0.008**2))
            # R peak
            lead_sig += 1.20 * lead_scale * np.exp(-(dt**2) / (2 * 0.015**2))
            # S wave
            lead_sig -= 0.25 * lead_scale * np.exp(-((dt - 0.035) ** 2) / (2 * 0.010**2))

            # ST segment and T wave
            if ami_pattern and ch in [0, 1, 6, 7, 8]:  # Anterior / Lateral leads
                # Pronounced ST elevation (Tombstone / STEMI morphology)
                lead_sig += 0.50 * lead_scale * np.exp(-((dt - 0.08) ** 2) / (2 * 0.04**2))
                # Hyperacute T wave
                lead_sig += 0.65 * lead_scale * np.exp(-((dt - 0.22) ** 2) / (2 * 0.06**2))
            else:
                # Normal T wave
                lead_sig += 0.30 * lead_scale * np.exp(-((dt - 0.20) ** 2) / (2 * 0.05**2))

        # Add small physiological noise
        noise = rng.normal(0, 0.015, size=n_samples)
        signals[ch, :] = lead_sig + noise

    return signals.astype(np.float32)
