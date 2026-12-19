"""Handcrafted ECG feature extraction module for baseline machine learning models."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy import stats

from ami_detection.data_loader import PTBXL_LEAD_NAMES, load_wfdb_signal
from ami_detection.preprocessing import preprocess_ecg


def extract_lead_features(lead_signal: np.ndarray, lead_name: str = "Lead") -> Dict[str, float]:
    """Extract interpretable statistical and morphological features from a single lead.

    Features extracted:
        - mean, std, var: Basic distribution moments
        - min, max, peak_to_peak: Amplitude range
        - rms: Root mean square energy
        - skewness: Asymmetry of waveform deflections (QRS / T-wave asymmetry)
        - kurtosis: Sharpness of QRS peaks
        - zero_crossings: Frequency indicator
        - energy: Total signal energy
        - q75_minus_q25: Interquartile range
        - upper_envelope_mean: Proxy for positive deflections (R/T waves)
    """
    signal = np.asarray(lead_signal, dtype=np.float64)
    n = len(signal)
    if n == 0:
        return {}

    mean_val = float(np.mean(signal))
    std_val = float(np.std(signal))
    min_val = float(np.min(signal))
    max_val = float(np.max(signal))
    ptp_val = max_val - min_val
    rms_val = float(np.sqrt(np.mean(signal**2)))

    # Moments
    skew_val = float(stats.skew(signal)) if std_val > 1e-7 else 0.0
    kurt_val = float(stats.kurtosis(signal)) if std_val > 1e-7 else 0.0

    # Zero crossings
    zero_crossings = int(np.sum(np.diff(np.signbit(signal)) != 0))

    # Quantiles
    q25, q50, q75 = np.percentile(signal, [25, 50, 75])
    iqr_val = float(q75 - q25)

    # Segment energy
    energy_val = float(np.sum(signal**2))

    # Upper 10% deflection mean (proxy for R/T peak amplitudes)
    upper_threshold = float(np.percentile(signal, 90))
    upper_mean = float(np.mean(signal[signal >= upper_threshold])) if np.any(signal >= upper_threshold) else 0.0

    return {
        f"{lead_name}_mean": mean_val,
        f"{lead_name}_std": std_val,
        f"{lead_name}_min": min_val,
        f"{lead_name}_max": max_val,
        f"{lead_name}_ptp": ptp_val,
        f"{lead_name}_rms": rms_val,
        f"{lead_name}_skew": skew_val,
        f"{lead_name}_kurt": kurt_val,
        f"{lead_name}_zero_cross": zero_crossings,
        f"{lead_name}_iqr": iqr_val,
        f"{lead_name}_energy": energy_val,
        f"{lead_name}_upper_mean": upper_mean,
    }


def extract_multichannel_features(
    ecg: np.ndarray,
    lead_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Extract features from all channels in an ECG recording.

    Args:
        ecg: Array of shape (channels, samples).
        lead_names: Optional list of channel names (defaults to standard 12-lead names).

    Returns:
        Flat dictionary of extracted features across all leads.
    """
    n_channels = ecg.shape[0]
    if lead_names is None:
        lead_names = PTBXL_LEAD_NAMES[:n_channels] if n_channels <= 12 else [f"ch_{i}" for i in range(n_channels)]

    features = {}
    for ch_idx, lead_name in enumerate(lead_names):
        lead_feat = extract_lead_features(ecg[ch_idx], lead_name=lead_name)
        features.update(lead_feat)

    return features


def extract_dataset_features(
    metadata_df: pd.DataFrame,
    dataset_dir: Union[str, Path],
    sampling_rate: int = 100,
    expected_channels: int = 12,
    target_samples: int = 1000,
    apply_bandpass: bool = True,
    normalize: bool = True,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[int]]:
    """Extract tabular features for all records in a metadata dataframe.

    Returns:
        X: Feature matrix of shape (n_samples, n_features).
        y: Binary labels array of shape (n_samples,).
        feature_names: List of feature names.
        ecg_ids: List of corresponding ECG record IDs.
    """
    dataset_path = Path(dataset_dir)
    filename_col = "filename_lr" if sampling_rate == 100 else "filename_hr"

    features_list = []
    labels_list = []
    ecg_ids = []

    for ecg_id, row in metadata_df.iterrows():
        rel_path = row[filename_col]
        full_path = dataset_path / rel_path

        raw_sig = load_wfdb_signal(full_path)
        proc_sig, _ = preprocess_ecg(
            raw_sig,
            fs=float(sampling_rate),
            expected_channels=expected_channels,
            target_samples=target_samples,
            apply_bandpass=apply_bandpass,
            normalize=normalize,
        )

        feat_dict = extract_multichannel_features(proc_sig)
        features_list.append(feat_dict)
        labels_list.append(int(row["target"]))
        ecg_ids.append(int(ecg_id))

    features_df = pd.DataFrame(features_list)
    feature_names = features_df.columns.tolist()
    X = features_df.values.astype(np.float32)
    y = np.array(labels_list, dtype=np.int32)

    return X, y, feature_names, ecg_ids
