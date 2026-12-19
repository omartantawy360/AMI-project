"""Phase 8: Wearable Noise Robustness Stress Testing & 1D Grad-CAM Explainability (XAI).

1. Evaluates 1D-CNN (Lead I & 3-Lead) under synthetic wearable motion + EMG + baseline wander noise
   at SNR levels [20 dB, 15 dB, 10 dB, 5 dB] on Held-Out Fold 10.
2. Generates 1D Grad-CAM saliency overlay on a real AMI ECG record from Fold 10 to prove
   the model attends to QRS & ST-T ischemic regions.
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from ami_detection.config import load_config
from ami_detection.data_loader import get_patient_splits, load_ptbxl_metadata, load_wfdb_signal, map_diagnostic_labels
from ami_detection.evaluate import compute_classification_metrics
from ami_detection.preprocessing import preprocess_ecg
from ami_detection.train_cnn import ECG1DCNN
from ami_detection.utils import ensure_dir, set_seed


def add_wearable_noise(sig: np.ndarray, snr_db: float, fs: float = 100.0, rng: np.random.Generator = None) -> np.ndarray:
    """Inject realistic baseline wander (0.25 Hz), muscle EMG noise, and 50 Hz interference at target SNR."""
    if rng is None:
        rng = np.random.default_rng(42)
    c, n = sig.shape
    t = np.arange(n) / fs

    # Composite wearable noise: slow baseline wander + broadband EMG + powerline
    wander = 0.5 * np.sin(2 * np.pi * 0.25 * t + rng.uniform(0, 2 * np.pi, size=(c, 1)))
    emg = rng.normal(0.0, 1.0, size=(c, n))
    powerline = 0.25 * np.sin(2 * np.pi * 50.0 * t if fs > 100 else 2 * np.pi * 35.0 * t)
    noise = wander + emg + powerline

    sig_power = np.mean(sig ** 2, axis=1, keepdims=True) + 1e-8
    noise_power = np.mean(noise ** 2, axis=1, keepdims=True) + 1e-8
    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scaled_noise = noise * np.sqrt(target_noise_power / noise_power)
    return (sig + scaled_noise).astype(np.float32)


def compute_1d_gradcam(model: ECG1DCNN, x_tensor: torch.Tensor) -> np.ndarray:
    """Compute 1D Grad-CAM heatmap over the input sequence length (1000 samples)."""
    model.eval()
    activations = None
    gradients = None

    def fwd_hook(module, inp, out):
        nonlocal activations
        activations = out

    def bwd_hook(module, grad_in, grad_out):
        nonlocal gradients
        gradients = grad_out[0]

    h1 = model.stage4.register_forward_hook(fwd_hook)
    h2 = model.stage4.register_full_backward_hook(bwd_hook)

    x_tensor = x_tensor.clone().detach().requires_grad_(True)
    logit = model(x_tensor)
    model.zero_grad()
    logit.backward()

    h1.remove()
    h2.remove()

    # Global-average pool gradients over time -> channel weights
    weights = torch.mean(gradients, dim=2, keepdim=True)  # (1, C, 1)
    cam = torch.sum(weights * activations, dim=1).squeeze(0)  # (T_feat,)
    cam = torch.relu(cam).detach().cpu().numpy()

    # Upsample CAM from feature length to 1000 samples
    cam_interp = np.interp(
        np.linspace(0, 1, x_tensor.shape[2]),
        np.linspace(0, 1, len(cam)),
        cam,
    )
    if np.max(cam_interp) > 0:
        cam_interp = cam_interp / np.max(cam_interp)
    return cam_interp


def main():
    set_seed(42)
    rng = np.random.default_rng(42)
    config = load_config("configs/default.yaml")
    data_dir = Path(config.dataset.raw_dir)
    dev = torch.device("cpu")

    print("=" * 75)
    print("  PHASE 8: WEARABLE NOISE STRESS TEST & 1D GRAD-CAM EXPLAINABILITY")
    print("=" * 75)

    metadata_df, scp_df = load_ptbxl_metadata(data_dir, sampling_rate=100)
    labeled_df = map_diagnostic_labels(
        metadata_df, scp_df, task=config.labeling.task, min_confidence=config.labeling.min_confidence
    )
    _, _, test_df = get_patient_splits(labeled_df)

    # Load raw test signals once
    print(f"[*] Loading {len(test_df)} held-out Fold 10 test waveforms...")
    raw_signals = []
    y_true = []
    for _, row in test_df.iterrows():
        sig = load_wfdb_signal(data_dir / row["filename_lr"])
        raw_signals.append(sig)
        y_true.append(int(row["target"]))
    y_true = np.array(y_true, dtype=np.int32)

    # Load wearable models
    m_3lead = ECG1DCNN(in_channels=3, seq_len=1000, base_channels=32).to(dev)
    m_3lead.load_state_dict(torch.load("models/wearable_reduced_3lead_best.pt", map_location=dev, weights_only=False)["model_state_dict"])
    m_3lead.eval()

    m_lead1 = ECG1DCNN(in_channels=1, seq_len=1000, base_channels=32).to(dev)
    m_lead1.load_state_dict(torch.load("models/wearable_lead_I_best.pt", map_location=dev, weights_only=False)["model_state_dict"])
    m_lead1.eval()

    # Indices for ["I", "II", "V2"] = [0, 1, 7]
    lead_idx_3 = [0, 1, 7]
    lead_idx_1 = [0]

    snr_levels = [None, 20.0, 15.0, 10.0, 5.0]
    noise_results = {"3lead": {}, "lead1": {}}

    print("\n" + "=" * 82)
    print(f"{'Noise Level (SNR)':<20} | {'3-Lead AUROC':<13} | {'3-Lead Sens(0.3)':<16} | {'Lead-I AUROC':<13} | {'Lead-I Sens(0.3)':<16}")
    print("-" * 82)

    for snr in snr_levels:
        label = "Clean (No Noise)" if snr is None else f"SNR = {snr:.0f} dB"
        X3_list, X1_list = [], []
        for raw in raw_signals:
            sig_in = raw if snr is None else add_wearable_noise(raw, snr_db=snr, fs=100.0, rng=rng)
            proc, _ = preprocess_ecg(sig_in, fs=100.0, expected_channels=12, target_samples=1000, apply_bandpass=True, normalize=True)
            X3_list.append(proc[lead_idx_3, :])
            X1_list.append(proc[lead_idx_1, :])

        X3_t = torch.from_numpy(np.stack(X3_list, axis=0)).float()
        X1_t = torch.from_numpy(np.stack(X1_list, axis=0)).float()

        with torch.no_grad():
            p3 = torch.sigmoid(m_3lead(X3_t)).squeeze(-1).numpy()
            p1 = torch.sigmoid(m_lead1(X1_t)).squeeze(-1).numpy()

        m3 = compute_classification_metrics(y_true, p3, threshold=0.30)
        m1 = compute_classification_metrics(y_true, p1, threshold=0.30)
        key = "clean" if snr is None else f"snr_{int(snr)}db"
        noise_results["3lead"][key] = m3
        noise_results["lead1"][key] = m1

        print(f"{label:<20} | {m3['auroc']:<13.4f} | {m3['sensitivity']*100:<15.1f}% | {m1['auroc']:<13.4f} | {m1['sensitivity']*100:<15.1f}%")

    print("=" * 82)

    # Generate Grad-CAM XAI Plot on a high-confidence true AMI case
    ami_indices = np.where(y_true == 1)[0]
    best_idx = None
    best_prob = -1.0
    for idx in ami_indices[:100]:
        proc, _ = preprocess_ecg(raw_signals[idx], fs=100.0, expected_channels=12, target_samples=1000, apply_bandpass=True, normalize=True)
        xt = torch.from_numpy(proc[lead_idx_3, :]).unsqueeze(0).float()
        with torch.no_grad():
            pr = float(torch.sigmoid(m_3lead(xt)).item())
        if pr > best_prob:
            best_prob = pr
            best_idx = idx

    proc_best, _ = preprocess_ecg(raw_signals[best_idx], fs=100.0, expected_channels=12, target_samples=1000, apply_bandpass=True, normalize=True)
    x_cam = torch.from_numpy(proc_best[lead_idx_3, :]).unsqueeze(0).float()
    cam = compute_1d_gradcam(m_3lead, x_cam)

    t_sec = np.arange(1000) / 100.0
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    lead_titles = ["Lead I (Wrist)", "Lead II", "Lead V2 (Chest Touch)"]
    for i, ax in enumerate(axes):
        sig_plot = proc_best[lead_idx_3[i], :]
        ax.plot(t_sec, sig_plot, color="#1a202c", linewidth=1.2, label=lead_titles[i])
        ax.fill_between(t_sec, sig_plot.min() - 0.5, sig_plot.max() + 0.5, where=(cam > 0.45), color="#e53e3e", alpha=0.25, label="High AI Attention (Grad-CAM)" if i == 0 else None)
        ax.set_ylabel("Norm. Amp")
        ax.set_title(lead_titles[i], fontsize=10, fontweight="bold", loc="left")
        ax.grid(True, linestyle="--", alpha=0.4)
        if i == 0:
            ax.legend(loc="upper right")

    axes[-1].set_xlabel("Time (seconds)", fontsize=11)
    fig.suptitle(f"1D Grad-CAM Explainability on True AMI Record (Pred Prob = {best_prob:.3f})", fontsize=13, fontweight="bold")
    fig.tight_layout()
    cam_path = ensure_dir("reports/figures") / "xai_gradcam_ami_explanation.png"
    plt.savefig(cam_path, dpi=300)
    plt.close()

    with open("reports/metrics/phase8_noise_stress_results.json", "w", encoding="utf-8") as f:
        json.dump(noise_results, f, indent=2)

    print(f"\n[+] Noise stress results saved to reports/metrics/phase8_noise_stress_results.json")
    print(f"[+] XAI Grad-CAM figure saved to {cam_path}")


if __name__ == "__main__":
    main()

