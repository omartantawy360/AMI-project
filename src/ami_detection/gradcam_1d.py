"""1D Grad-CAM explainability for Ischa v4 Stage2-4L (`EdgeStudentResNetSE`).

Hooks the final residual stage (`model.layer4`), computes ReLU-weighted channel
activations w.r.t. the scalar AMI logit, linearly upsamples back to the full
input length ``L``, normalizes to ``[0, 1]``, and extracts the top-3
non-overlapping salient temporal windows.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F

ArrayLike = Union[np.ndarray, torch.Tensor]
DEFAULT_LEADS = ("I", "II", "V2", "V5")


def _extract_top_windows(
    heatmap: np.ndarray,
    fs: float,
    max_windows: int = 3,
    half_width_sec: float = 0.25,
    min_score: float = 0.10,
) -> List[Dict[str, float]]:
    """Greedy extraction of top non-overlapping salient windows from a 1D heatmap."""
    L = int(heatmap.shape[0])
    if L == 0:
        return []
    half_w = max(1, int(round(half_width_sec * float(fs))))
    work = heatmap.astype(np.float64, copy=True)
    windows: List[Dict[str, float]] = []

    for _ in range(max_windows):
        peak_idx = int(np.argmax(work))
        peak_val = float(work[peak_idx])
        if peak_val < min_score or peak_val <= 0.0:
            break
        start = max(0, peak_idx - half_w)
        end = min(L, peak_idx + half_w)
        windows.append(
            {
                "start_sec": round(start / float(fs), 3),
                "end_sec": round(end / float(fs), 3),
                "peak_score": round(peak_val, 4),
            }
        )
        # Suppress selected window so subsequent picks are non-overlapping
        work[start:end] = -1.0

    windows.sort(key=lambda w: w["start_sec"])
    return windows


def compute_stage2_gradcam_1d(
    model: torch.nn.Module,
    ecg_4xL: ArrayLike,
    device: Optional[Union[str, torch.device]] = None,
    fs: float = 500.0,
) -> Dict[str, Any]:
    """Compute 1D Grad-CAM attribution over ``model.layer4`` for a 4-lead ECG.

    Args:
        model: ``EdgeStudentResNetSE`` (or any 1D CNN exposing ``layer4``).
        ecg_4xL: Input ECG of shape ``(4, L)`` or ``(1, 4, L)``.
        device: Optional torch device; defaults to the model's parameter device.
        fs: Sampling frequency in Hz (used to express top windows in seconds).

    Returns:
        Dict containing ``logit``, ``prob``, ``heatmap`` (``np.ndarray`` float32,
        shape ``(L,)``, range ``[0, 1]``), and ``top_windows`` (up to 3 dicts
        with ``start_sec``, ``end_sec``, ``peak_score``).
    """
    if not hasattr(model, "layer4"):
        raise ValueError("Model must expose a `layer4` attribute for 1D Grad-CAM.")

    if device is None:
        try:
            dev = next(model.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    if isinstance(ecg_4xL, torch.Tensor):
        x = ecg_4xL.detach().to(dev, dtype=torch.float32)
    else:
        x = torch.as_tensor(np.asarray(ecg_4xL, dtype=np.float32), device=dev)

    if x.ndim == 2:
        x = x.unsqueeze(0)
    elif x.ndim != 3 or x.shape[0] != 1:
        raise ValueError(f"Expected ecg_4xL shape (4, L) or (1, 4, L), got {tuple(x.shape)}.")

    seq_len = int(x.shape[-1])
    captured: Dict[str, torch.Tensor] = {}

    def _fwd_hook(_module: torch.nn.Module, _inp: Any, out: torch.Tensor) -> None:
        captured["acts"] = out

    def _bwd_hook(_module: torch.nn.Module, _grad_inp: Any, grad_out: Any) -> None:
        captured["grads"] = grad_out[0]

    was_training = model.training
    model.eval()
    h_fwd = model.layer4.register_forward_hook(_fwd_hook)
    h_bwd = model.layer4.register_full_backward_hook(_bwd_hook)
    try:
        x = x.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        out = model(x)
        logit = out.reshape(-1)[0]
        logit.backward()

        if "acts" not in captured or "grads" not in captured:
            raise RuntimeError("Grad-CAM hooks did not capture layer4 activations/gradients.")

        acts = captured["acts"].detach()   # (1, C, T)
        grads = captured["grads"].detach() # (1, C, T)
        weights = grads.mean(dim=-1, keepdim=True)  # (1, C, 1)
        cam = torch.relu((weights * acts).sum(dim=1, keepdim=True))  # (1, 1, T)
        cam_up = F.interpolate(cam, size=seq_len, mode="linear", align_corners=False)
        heatmap = cam_up.squeeze(0).squeeze(0)  # (L,)

        max_val = float(heatmap.max().item())
        if max_val > 1e-12:
            heatmap = heatmap / max_val
        else:
            heatmap = torch.zeros_like(heatmap)

        heatmap_np = np.clip(heatmap.cpu().numpy().astype(np.float32), 0.0, 1.0)
        logit_val = float(logit.detach().item())
        prob_val = float(1.0 / (1.0 + np.exp(-np.clip(logit_val, -60.0, 60.0))))
    finally:
        h_fwd.remove()
        h_bwd.remove()
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()

    return {
        "logit": round(logit_val, 5),
        "prob": round(prob_val, 5),
        "heatmap": heatmap_np,
        "top_windows": _extract_top_windows(heatmap_np, fs=fs, max_windows=3),
    }


def export_gradcam_demo_payload(
    ecg_4xL: ArrayLike,
    gradcam_res: Dict[str, Any],
    fs: float = 500.0,
    downsample: int = 5,
    leads: Sequence[str] = DEFAULT_LEADS,
) -> Dict[str, Any]:
    """Export a compact JSON-serializable Grad-CAM payload for web/UI demos."""
    if isinstance(ecg_4xL, torch.Tensor):
        ecg = ecg_4xL.detach().cpu().numpy().astype(np.float32)
    else:
        ecg = np.asarray(ecg_4xL, dtype=np.float32)
    if ecg.ndim == 3:
        ecg = ecg[0]

    step = max(1, int(downsample))
    heatmap = np.asarray(gradcam_res["heatmap"], dtype=np.float32)

    ecg_ds = [[round(float(v), 4) for v in ch[::step]] for ch in ecg]
    hm_ds = [round(float(v), 4) for v in heatmap[::step]]

    return {
        "fs_hz": float(fs),
        "effective_fs_hz": round(float(fs) / float(step), 2),
        "downsample": step,
        "leads": list(leads),
        "logit": float(gradcam_res["logit"]),
        "prob": float(gradcam_res["prob"]),
        "ecg": ecg_ds,
        "heatmap": hm_ds,
        "top_windows": list(gradcam_res["top_windows"]),
    }
