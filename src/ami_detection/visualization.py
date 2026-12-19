"""ECG signal visualization and training trajectory plotting module."""

from pathlib import Path
from typing import Dict, List, Optional, Union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ami_detection.data_loader import PTBXL_LEAD_NAMES
from ami_detection.utils import ensure_dir


def plot_multichannel_ecg(
    ecg: np.ndarray,
    fs: float = 100.0,
    lead_names: Optional[List[str]] = None,
    title: str = "12-Lead ECG Recording",
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Plot multichannel ECG signals in stacked rows.

    Args:
        ecg: Array of shape (channels, samples).
        fs: Sampling rate in Hz.
        lead_names: Names of channels.
        title: Plot title.
        save_path: Optional path to save image file.
    """
    n_channels, n_samples = ecg.shape
    if lead_names is None:
        lead_names = PTBXL_LEAD_NAMES[:n_channels] if n_channels <= 12 else [f"Lead {i+1}" for i in range(n_channels)]

    time_sec = np.arange(n_samples) / fs

    fig, axes = plt.subplots(n_channels, 1, figsize=(12, 1.2 * n_channels), sharex=True)
    if n_channels == 1:
        axes = [axes]

    for i in range(n_channels):
        ax = axes[i]
        ax.plot(time_sec, ecg[i], color="#111111", lw=0.9)
        ax.set_ylabel(lead_names[i], fontsize=10, rotation=0, labelpad=20, va="center")
        ax.grid(True, which="major", color="#ffcccc", linestyle="-", linewidth=0.7)
        ax.grid(True, which="minor", color="#ffeeee", linestyle=":", linewidth=0.5)
        ax.minorticks_on()
        ax.tick_params(axis="both", which="both", labelsize=8)

    axes[-1].set_xlabel("Time (seconds)", fontsize=10)
    fig.suptitle(title, fontsize=12, y=0.995)
    plt.tight_layout()

    if save_path:
        p = Path(save_path)
        ensure_dir(p.parent)
        plt.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_filter_comparison(
    raw_signal: np.ndarray,
    filtered_signal: np.ndarray,
    fs: float = 100.0,
    channel_idx: int = 0,
    lead_name: str = "Lead I",
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Plot raw and filtered ECG waveforms side-by-side to verify filter effects."""
    n_samples = raw_signal.shape[1] if raw_signal.ndim == 2 else len(raw_signal)
    raw_ch = raw_signal[channel_idx] if raw_signal.ndim == 2 else raw_signal
    filt_ch = filtered_signal[channel_idx] if filtered_signal.ndim == 2 else filtered_signal
    time_sec = np.arange(n_samples) / fs

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)

    ax1.plot(time_sec, raw_ch, color="#c0392b", lw=1.0)
    ax1.set_title(f"Raw Signal ({lead_name})", fontsize=11)
    ax1.set_ylabel("Amplitude", fontsize=10)
    ax1.grid(True, alpha=0.3)

    ax2.plot(time_sec, filt_ch, color="#2980b9", lw=1.0)
    ax2.set_title(f"Filtered Signal ({lead_name} - Bandpassed 0.5-40 Hz)", fontsize=11)
    ax2.set_ylabel("Amplitude", fontsize=10)
    ax2.set_xlabel("Time (seconds)", fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        p = Path(save_path)
        ensure_dir(p.parent)
        plt.savefig(p, dpi=200)
    plt.close(fig)


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Union[str, Path],
    title: str = "1D CNN Training & Validation Curves",
) -> None:
    """Plot training and validation loss and AUROC across epochs."""
    p = Path(save_path)
    ensure_dir(p.parent)

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    # Loss curve
    ax1.plot(epochs, history["train_loss"], "o-", label="Train Loss", color="#1f77b4")
    ax1.plot(epochs, history["val_loss"], "s--", label="Val Loss", color="#ff7f0e")
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Binary Cross Entropy Loss", fontsize=10)
    ax1.set_title("Loss Trajectory", fontsize=11)
    ax1.legend(frameon=True)
    ax1.grid(True, alpha=0.3)

    # AUROC curve if tracked
    if "val_auroc" in history and len(history["val_auroc"]) > 0:
        ax2.plot(epochs, history["val_auroc"], "^-", label="Val AUROC", color="#2ca02c")
        ax2.set_xlabel("Epoch", fontsize=10)
        ax2.set_ylabel("AUROC", fontsize=10)
        ax2.set_title("Validation AUROC", fontsize=11)
        ax2.set_ylim([0.45, 1.02])
        ax2.legend(frameon=True)
        ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(p, dpi=200)
    plt.close(fig)
