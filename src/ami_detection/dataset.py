"""PyTorch Dataset and DataLoader abstractions for ECG signals."""

from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from ami_detection.data_loader import load_wfdb_signal
from ami_detection.preprocessing import preprocess_ecg


class PTBXLECGDataset(Dataset):
    """PyTorch Dataset for multichannel ECG waveforms from PTB-XL.

    Yields:
        signal: FloatTensor of shape (channels, samples), e.g. (12, 1000).
        target: FloatTensor of shape (1,) with binary classification label (0.0 or 1.0).
        info: Dictionary containing record metadata (ecg_id, patient_id).
    """

    def __init__(
        self,
        metadata_df: pd.DataFrame,
        dataset_dir: Union[str, Path],
        sampling_rate: int = 100,
        expected_channels: int = 12,
        target_samples: int = 1000,
        apply_bandpass: bool = True,
        lowcut_hz: float = 0.5,
        highcut_hz: float = 40.0,
        normalize: bool = True,
        transform: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        cache_in_memory: bool = True,
        selected_leads: Optional[List[str]] = None,
    ):
        self.metadata = metadata_df.copy().reset_index()
        self.dataset_dir = Path(dataset_dir)
        self.sampling_rate = sampling_rate
        self.expected_channels = expected_channels
        self.target_samples = target_samples
        self.apply_bandpass = apply_bandpass
        self.lowcut_hz = lowcut_hz
        self.highcut_hz = highcut_hz
        self.normalize = normalize
        self.transform = transform
        self.cache_in_memory = cache_in_memory
        self.selected_leads = selected_leads
        if self.selected_leads is not None:
            from ami_detection.data_loader import PTBXL_LEAD_NAMES
            self.lead_indices = [PTBXL_LEAD_NAMES.index(l) for l in self.selected_leads]
        else:
            self.lead_indices = None
        self._cache = {}

        self.filename_col = "filename_lr" if sampling_rate == 100 else "filename_hr"
        if self.filename_col not in self.metadata.columns:
            raise ValueError(f"Column '{self.filename_col}' missing from metadata.")

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        row = self.metadata.iloc[idx]
        ecg_id = row["ecg_id"]
        patient_id = row["patient_id"]
        target = float(row["target"])

        if self.cache_in_memory and idx in self._cache:
            proc_signal = self._cache[idx]
        else:
            rel_path = row[self.filename_col]
            full_path = self.dataset_dir / rel_path
            # Load raw signal from WFDB
            raw_signal = load_wfdb_signal(full_path)

            # Preprocess signal
            proc_signal, _ = preprocess_ecg(
                ecg=raw_signal,
                fs=float(self.sampling_rate),
                expected_channels=self.expected_channels,
                target_samples=self.target_samples,
                apply_bandpass=self.apply_bandpass,
                lowcut=self.lowcut_hz,
                highcut=self.highcut_hz,
                normalize=self.normalize,
            )
            if self.lead_indices is not None:
                proc_signal = proc_signal[self.lead_indices, :]

            if self.cache_in_memory:
                self._cache[idx] = proc_signal

        if self.transform is not None:
            proc_signal = self.transform(proc_signal)

        signal_tensor = torch.from_numpy(proc_signal).float()
        target_tensor = torch.tensor([target], dtype=torch.float32)

        info = {
            "ecg_id": int(ecg_id),
            "patient_id": int(patient_id),
        }
        return signal_tensor, target_tensor, info


def build_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dataset_dir: Union[str, Path],
    batch_size: int = 32,
    num_workers: int = 0,  # 0 is recommended on Windows to avoid spawn issues
    sampling_rate: int = 100,
    expected_channels: int = 12,
    target_samples: int = 1000,
    selected_leads: Optional[List[str]] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Construct PyTorch DataLoaders for training, validation, and testing."""
    train_ds = PTBXLECGDataset(
        metadata_df=train_df,
        dataset_dir=dataset_dir,
        sampling_rate=sampling_rate,
        expected_channels=expected_channels,
        target_samples=target_samples,
        selected_leads=selected_leads,
    )
    val_ds = PTBXLECGDataset(
        metadata_df=val_df,
        dataset_dir=dataset_dir,
        sampling_rate=sampling_rate,
        expected_channels=expected_channels,
        target_samples=target_samples,
        selected_leads=selected_leads,
    )
    test_ds = PTBXLECGDataset(
        metadata_df=test_df,
        dataset_dir=dataset_dir,
        sampling_rate=sampling_rate,
        expected_channels=expected_channels,
        target_samples=target_samples,
        selected_leads=selected_leads,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    return train_loader, val_loader, test_loader
