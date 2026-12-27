"""4-Lead -> Virtual 12-Lead Clinical Strip Reconstructor (Ischa v4 Companion Model).

Combines:
  1. Exact Einthoven / Goldberger physics laws in mV space for the 4 limb leads
     (`III`, `aVR`, `aVL`, `aVF`) from measured `(I, II)`.
  2. Lightweight 1D Residual Encoder-Decoder (`Virtual12LeadPrecordialNet`, ~250 KB)
     reconstructing the 4 missing precordial leads `(V1, V3, V4, V6)` from
     measured `(I, II, V2, V5)` with residual skip from `(V2, V5)`.
Intended for companion app / ER doctor dashboard display (NOT ESP32-S3 MCU).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from ami_detection.data_loader import PTBXL_LEAD_NAMES
from ami_detection.utils import save_json, set_seed


MEASURED_4_LEADS: List[str] = ["I", "II", "V2", "V5"]
RECONSTRUCTED_PRECORDIALS: List[str] = ["V1", "V3", "V4", "V6"]
MEASURED_IDX: List[int] = [PTBXL_LEAD_NAMES.index(l) for l in MEASURED_4_LEADS]
TARGET_PREC_IDX: List[int] = [PTBXL_LEAD_NAMES.index(l) for l in RECONSTRUCTED_PRECORDIALS]


def reconstruct_limb_leads_exact(lead_I: np.ndarray, lead_II: np.ndarray) -> Dict[str, np.ndarray]:
    """Exact Einthoven & Goldberger derivations valid in physical voltage (mV) space."""
    I = np.asarray(lead_I, dtype=np.float32)
    II = np.asarray(lead_II, dtype=np.float32)
    return {
        "III": (II - I).astype(np.float32),
        "aVR": (-0.5 * (I + II)).astype(np.float32),
        "aVL": (I - 0.5 * II).astype(np.float32),
        "aVF": (II - 0.5 * I).astype(np.float32),
    }


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 7) -> None:
        super().__init__()
        p = k // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=k, padding=p, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Conv1d(out_ch, out_ch, kernel_size=k, padding=p, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
        )
        self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class Virtual12LeadPrecordialNet(nn.Module):
    """Lightweight 1D U-Net predicting [V1, V3, V4, V6] from [I, II, V2, V5]."""

    def __init__(self, base_ch: int = 24) -> None:
        super().__init__()
        c = int(base_ch)
        self.enc1 = _ConvBlock(4, c, k=7)
        self.enc2 = _ConvBlock(c, c * 2, k=7)
        self.enc3 = _ConvBlock(c * 2, c * 4, k=5)
        self.bot = _ConvBlock(c * 4, c * 4, k=5)
        self.dec2 = _ConvBlock(c * 4 + c * 2, c * 2, k=5)
        self.dec1 = _ConvBlock(c * 2 + c, c, k=7)
        self.out_conv = nn.Conv1d(c, 4, kernel_size=3, padding=1)
        # Learnable skip matrix mapping [I, II, V2, V5] -> [V1, V3, V4, V6]
        self.linear_skip = nn.Conv1d(4, 4, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        p1 = F.avg_pool1d(e1, kernel_size=2, stride=2)
        e2 = self.enc2(p1)
        p2 = F.avg_pool1d(e2, kernel_size=2, stride=2)
        e3 = self.enc3(p2)
        b = self.bot(e3)

        u2 = F.interpolate(b, size=e2.shape[-1], mode="linear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-1], mode="linear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        return self.out_conv(d1) + self.linear_skip(x)


def _pearson_corr_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pm = pred - pred.mean(dim=-1, keepdim=True)
    tm = target - target.mean(dim=-1, keepdim=True)
    num = (pm * tm).sum(dim=-1)
    den = torch.sqrt((pm ** 2).sum(dim=-1) * (tm ** 2).sum(dim=-1) + 1e-8)
    corr = num / den
    return (1.0 - corr).mean()


def _downsample_time(arr: np.ndarray, target_len: int) -> np.ndarray:
    if arr.shape[-1] == target_len:
        return arr.astype(np.float32)
    step = max(1, int(round(arr.shape[-1] / target_len)))
    out = arr[..., ::step]
    if out.shape[-1] >= target_len:
        return out[..., :target_len].astype(np.float32)
    pad = target_len - out.shape[-1]
    return np.pad(out, ((0, 0), (0, 0), (0, pad)), mode="edge").astype(np.float32)


def reconstruct_full_12lead_from_4lead_mv(
    ecg_4l_mv: np.ndarray,
    model: Virtual12LeadPrecordialNet,
    device: torch.device = torch.device("cpu"),
) -> np.ndarray:
    """Reconstruct full 12-lead ECG in mV from measured [I, II, V2, V5].

    Limb leads (III, aVR, aVL, aVF) use exact Einthoven/Goldberger physics;
    precordials (V1, V3, V4, V6) use the neural model with global scale restore.
    """
    arr = np.asarray(ecg_4l_mv, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != 4:
        raise ValueError(f"Expected (4, L) mV array [I, II, V2, V5], got {arr.shape}")
    limb = reconstruct_limb_leads_exact(arr[0], arr[1])

    mean = np.mean(arr, axis=-1, keepdims=True)
    std = np.std(arr, axis=-1, keepdims=True)
    safe_std = np.where(std < 1e-6, 1.0, std)
    x_norm = (arr - mean) / safe_std

    model.eval()
    with torch.no_grad():
        pred_norm = model(torch.from_numpy(x_norm[None, ...]).to(device))[0].cpu().numpy()

    # Global scale estimate from measured precordials (V2, V5)
    prec_scale = float(0.5 * (safe_std[2, 0] + safe_std[3, 0]))
    pred_mv = pred_norm * prec_scale

    full = np.zeros((12, arr.shape[1]), dtype=np.float32)
    full[0] = arr[0]            # I
    full[1] = arr[1]            # II
    full[2] = limb["III"]       # III (physics exact)
    full[3] = limb["aVR"]       # aVR (physics exact)
    full[4] = limb["aVL"]       # aVL (physics exact)
    full[5] = limb["aVF"]       # aVF (physics exact)
    full[6] = pred_mv[0]        # V1
    full[7] = arr[2]            # V2
    full[8] = pred_mv[1]        # V3
    full[9] = pred_mv[2]        # V4
    full[10] = arr[3]           # V5
    full[11] = pred_mv[3]       # V6
    return full


def train_and_eval_virtual_12lead(
    X_ptb_tr_12l: np.ndarray,
    X_ptb_va_12l: np.ndarray,
    X_ptb_te_12l: np.ndarray,
    device: torch.device,
    models_dir: Path,
    reports_dir: Path,
    work_len: int = 2500,
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 2e-3,
    seed: int = 42,
    demo_indices: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Train & evaluate Virtual12LeadPrecordialNet reusing existing 12-lead PTB-XL cache."""
    set_seed(seed)
    X_tr = _downsample_time(X_ptb_tr_12l, work_len)
    X_va = _downsample_time(X_ptb_va_12l, work_len)
    X_te = _downsample_time(X_ptb_te_12l, work_len)

    in_tr, tg_tr = X_tr[:, MEASURED_IDX, :], X_tr[:, TARGET_PREC_IDX, :]
    in_va, tg_va = X_va[:, MEASURED_IDX, :], X_va[:, TARGET_PREC_IDX, :]
    in_te, tg_te = X_te[:, MEASURED_IDX, :], X_te[:, TARGET_PREC_IDX, :]

    model = Virtual12LeadPrecordialNet(base_ch=24).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-4)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(in_tr), torch.from_numpy(tg_tr)),
        batch_size=batch_size,
        shuffle=True,
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = models_dir / "virtual_12lead_v4_best.pt"
    best_val_loss = float("inf")

    print(f"\n[+] Training Virtual 12-Lead Reconstructor (len={work_len}, ep={epochs}, n={len(in_tr)})...", flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(bx)
                loss = F.l1_loss(pred, by) + 0.5 * _pearson_corr_loss(pred.float(), by.float())
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss.item()) * len(bx)
        sched.step()

        model.eval()
        val_l = 0.0
        with torch.no_grad():
            for s in range(0, len(in_va), batch_size):
                bx = torch.from_numpy(in_va[s : s + batch_size]).to(device)
                by = torch.from_numpy(tg_va[s : s + batch_size]).to(device)
                pred = model(bx)
                val_l += float((F.l1_loss(pred, by) + 0.5 * _pearson_corr_loss(pred, by)).item()) * len(bx)
        val_l /= max(1, len(in_va))
        if val_l < best_val_loss:
            best_val_loss = val_l
            torch.save({"work_len": work_len, "base_ch": 24, "model_state_dict": model.state_dict()}, ckpt_path)
        if ep == 1 or ep % 4 == 0 or ep == epochs:
            print(f"  [V12L] Ep {ep:02d}/{epochs} | tr_loss={tot/max(1,len(in_tr)):.4f} | va_loss={val_l:.4f}", flush=True)

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"])
    model.eval()

    preds: List[np.ndarray] = []
    with torch.no_grad():
        for s in range(0, len(in_te), batch_size):
            bx = torch.from_numpy(in_te[s : s + batch_size]).to(device)
            preds.append(model(bx).float().cpu().numpy())
    P_te = np.concatenate(preds, axis=0)

    per_lead: Dict[str, Any] = {}
    corrs: List[float] = []
    for li, lname in enumerate(RECONSTRUCTED_PRECORDIALS):
        gt_l = tg_te[:, li, :]
        pr_l = P_te[:, li, :]
        rmse = float(np.sqrt(np.mean((pr_l - gt_l) ** 2)))
        gm = gt_l - np.mean(gt_l, axis=-1, keepdims=True)
        pm = pr_l - np.mean(pr_l, axis=-1, keepdims=True)
        den = np.sqrt(np.sum(gm ** 2, axis=-1) * np.sum(pm ** 2, axis=-1)) + 1e-8
        r_vals = np.sum(gm * pm, axis=-1) / den
        mean_r = float(np.mean(r_vals))
        med_r = float(np.median(r_vals))
        corrs.append(mean_r)
        per_lead[lname] = {
            "pearson_r_mean": round(mean_r, 4),
            "pearson_r_median": round(med_r, 4),
            "rmse": round(rmse, 4),
        }

    # Save 3 compact demo strips downsampled to 125 Hz (625 points for 5s or 1250 for 10s)
    demo_path = reports_dir / "virtual_12lead_demo_samples.json"
    idxs = demo_indices if demo_indices else list(range(min(3, len(X_te))))
    demo_samples: List[Dict[str, Any]] = []
    for idx in idxs[:3]:
        if idx < 0 or idx >= len(X_te):
            continue
        gt_strip = _downsample_time(X_te[idx : idx + 1], 625)[0]
        pr_strip = _downsample_time(P_te[idx : idx + 1], 625)[0]
        demo_samples.append({
            "test_index": int(idx),
            "measured_leads": MEASURED_4_LEADS,
            "reconstructed_precordials": RECONSTRUCTED_PRECORDIALS,
            "ground_truth_12l": {l: [round(float(v), 4) for v in gt_strip[PTBXL_LEAD_NAMES.index(l)]] for l in RECONSTRUCTED_PRECORDIALS},
            "predicted_precordials": {l: [round(float(v), 4) for v in pr_strip[i]] for i, l in enumerate(RECONSTRUCTED_PRECORDIALS)},
        })
    save_json({"samples": demo_samples, "per_lead_metrics": per_lead}, demo_path)

    return {
        "checkpoint_path": str(ckpt_path),
        "demo_samples_path": str(demo_path),
        "work_len": work_len,
        "measured_leads": MEASURED_4_LEADS,
        "physics_exact_limb_leads": ["III", "aVR", "aVL", "aVF"],
        "mean_precordial_pearson_r": round(float(np.mean(corrs)), 4),
        "per_lead_precordials": per_lead,
        "note": (
            "Limb leads III/aVR/aVL/aVF are exact Einthoven/Goldberger derivations in mV space. "
            "Reported Pearson r evaluates the 4 learned precordial leads (V1, V3, V4, V6) on held-out PTB-XL Fold 10."
        ),
    }
