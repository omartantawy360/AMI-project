"""Siamese Delta-ECG architecture, zero-leakage pair dataset, and INT8 export.

Compares a patient's current ECG scan against their personal resting baseline
embedding so chronic baseline abnormalities (LVH, LBBB, old ST-T changes) are
suppressed unless a sharp acute upward shift occurs.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from ami_detection.preprocessing import normalize_record
from ami_detection.train_cnn import ConvBlock1D


class SharedECGBackbone(nn.Module):
    """Shared 1D-CNN encoder producing compact per-scan ECG embeddings."""

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.emb_dim = base_channels * 8

        self.stage1 = ConvBlock1D(in_channels, base_channels, kernel_size=7, pool_size=2, dropout=dropout * 0.5)
        self.stage2 = ConvBlock1D(base_channels, base_channels * 2, kernel_size=5, pool_size=2, dropout=dropout * 0.7)
        self.stage3 = ConvBlock1D(base_channels * 2, base_channels * 4, kernel_size=5, pool_size=2, dropout=dropout)
        self.stage4 = ConvBlock1D(base_channels * 4, self.emb_dim, kernel_size=3, pool_size=2, dropout=dropout)
        self.global_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stage1(x)
        feat = self.stage2(feat)
        feat = self.stage3(feat)
        feat = self.stage4(feat)
        return self.global_pool(feat).squeeze(-1)


class SiameseDeltaECG(nn.Module):
    """Siamese Delta-ECG network for patient-specific acute shift detection.

    Supports:
        - Paired mode: forward(x_curr, x_base)
        - Cached-embedding mode (ESP32-S3 friendly): encode() once, store baseline
          vector in Flash/NVS, then classify_from_embeddings(emb_curr, emb_base).
        - Uncalibrated fallback: forward(x_curr, None) uses a zero baseline vector.
        - Auxiliary single-scan head: return_aux=True keeps encoder discriminative.
    """

    def __init__(
        self,
        in_channels: int = 3,
        seq_len: int = 1000,
        base_channels: int = 32,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.seq_len = seq_len
        self.backbone = SharedECGBackbone(in_channels=in_channels, base_channels=base_channels, dropout=dropout)
        emb_dim = self.backbone.emb_dim

        self.delta_head = nn.Sequential(
            nn.Linear(emb_dim * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )
        self.single_head = nn.Sequential(
            nn.Linear(emb_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    @property
    def emb_dim(self) -> int:
        return self.backbone.emb_dim

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode ECG tensor (B, C, L) into embedding (B, emb_dim)."""
        return self.backbone(x)

    def classify_from_embeddings(self, emb_curr: torch.Tensor, emb_base: torch.Tensor) -> torch.Tensor:
        """Compute delta AMI logit from current and baseline embeddings."""
        diff = emb_curr - emb_base
        fused = torch.cat([emb_curr, diff, torch.abs(diff), emb_curr * emb_base], dim=-1)
        return self.delta_head(fused)

    def forward(
        self,
        x_curr: torch.Tensor,
        x_base: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        emb_curr = self.encode(x_curr)
        if x_base is None:
            emb_base = torch.zeros_like(emb_curr)
        else:
            emb_base = self.encode(x_base)

        delta_logit = self.classify_from_embeddings(emb_curr, emb_base)
        if return_aux:
            aux_logit = self.single_head(emb_curr)
            return delta_logit, aux_logit
        return delta_logit


def augment_resting_drift(
    signal: np.ndarray,
    rng: np.random.Generator,
    fs: float = 100.0,
) -> np.ndarray:
    """Simulate realistic longitudinal dry-electrode resting variation.

    Applies mild gain jitter (0.92..1.08), small circular time shift (±25 samples),
    low-amplitude baseline wander (0.15..0.35 Hz), and light Gaussian EMG floor,
    then applies per-channel z-score normalization.
    """
    arr = np.asarray(signal, dtype=np.float32).copy()
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D ECG array (channels, samples), got shape {arr.shape}")

    n_channels, n_samples = arr.shape
    gain = float(rng.uniform(0.92, 1.08))
    arr *= gain

    max_shift = min(25, max(1, n_samples // 20))
    shift = int(rng.integers(-max_shift, max_shift + 1))
    if shift != 0:
        arr = np.roll(arr, shift=shift, axis=-1)

    t = np.arange(n_samples, dtype=np.float32) / float(fs)
    wander_freq = float(rng.uniform(0.15, 0.35))
    wander_amp = float(rng.uniform(0.03, 0.08))
    phase = rng.uniform(0.0, 2.0 * np.pi, size=(n_channels, 1)).astype(np.float32)
    wander = wander_amp * np.sin(2.0 * np.pi * wander_freq * t[None, :] + phase)

    emg_noise = rng.normal(0.0, 0.03, size=arr.shape).astype(np.float32)
    arr = arr + wander + emg_noise
    return normalize_record(arr)


class SiameseECGPairDataset(Dataset):
    """Zero-leakage paired ECG dataset operating strictly within a single split.

    For negative records (label=0):
        Uses another non-MI scan from the same patient if available within this split;
        otherwise synthesizes a resting-drift baseline via `augment_resting_drift`.
    For positive MI records (label=1):
        Uses a non-MI scan from the same patient if available within this split;
        otherwise samples a non-MI baseline from this split's `neg_pool`.
    """

    def __init__(
        self,
        X: Union[np.ndarray, torch.Tensor],
        y: Union[np.ndarray, torch.Tensor],
        patient_ids: Sequence[Any],
        deterministic: bool = False,
        seed: int = 42,
        fs: float = 100.0,
    ):
        if isinstance(X, torch.Tensor):
            X_np = X.detach().cpu().numpy().astype(np.float32)
        else:
            X_np = np.asarray(X, dtype=np.float32)

        if isinstance(y, torch.Tensor):
            y_np = y.detach().cpu().numpy().reshape(-1).astype(np.float32)
        else:
            y_np = np.asarray(y, dtype=np.float32).reshape(-1)

        if len(X_np) != len(y_np) or len(X_np) != len(patient_ids):
            raise ValueError("X, y, and patient_ids must have the exact same length.")

        self.X = X_np
        self.y = y_np
        self.patient_ids = [str(p) for p in patient_ids]
        self.deterministic = bool(deterministic)
        self.seed = int(seed)
        self.fs = float(fs)
        self._train_rng = np.random.default_rng(self.seed)

        self.patient_to_neg_indices: Dict[str, List[int]] = defaultdict(list)
        self.neg_pool: List[int] = []
        for idx, (pid, lbl) in enumerate(zip(self.patient_ids, self.y)):
            if lbl < 0.5:
                self.patient_to_neg_indices[pid].append(idx)
                self.neg_pool.append(idx)

    def __len__(self) -> int:
        return len(self.X)

    def _get_rng(self, idx: int) -> np.random.Generator:
        if self.deterministic:
            return np.random.default_rng(self.seed * 100003 + idx)
        return self._train_rng

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = self._get_rng(idx)
        x_curr = self.X[idx]
        label = float(self.y[idx])
        pid = self.patient_ids[idx]

        same_patient_negs = [j for j in self.patient_to_neg_indices.get(pid, []) if j != idx]

        if label < 0.5:
            if same_patient_negs:
                base_idx = int(same_patient_negs[int(rng.integers(0, len(same_patient_negs)))])
                x_base = self.X[base_idx]
            else:
                x_base = augment_resting_drift(x_curr, rng=rng, fs=self.fs)
        else:
            if same_patient_negs:
                base_idx = int(same_patient_negs[int(rng.integers(0, len(same_patient_negs)))])
                x_base = self.X[base_idx]
            elif self.neg_pool:
                base_idx = int(self.neg_pool[int(rng.integers(0, len(self.neg_pool)))])
                x_base = self.X[base_idx]
            else:
                x_base = np.zeros_like(x_curr)

        return (
            torch.from_numpy(x_curr.copy()).float(),
            torch.from_numpy(x_base.copy()).float(),
            torch.tensor([label], dtype=torch.float32),
        )


def _format_c_identifier(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name)


def export_siamese_int8(
    model: SiameseDeltaECG,
    out_npz: Union[str, Path],
    out_header: Union[str, Path],
    symbol_prefix: str = "cg_siamese_3lead",
    temperature: float = 1.0,
    threshold_medical: float = 0.30,
) -> Dict[str, Any]:
    """Export SiameseDeltaECG weights as symmetric per-tensor INT8 `.npz` and C99 `.h` header."""
    npz_path = Path(out_npz)
    hdr_path = Path(out_header)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    hdr_path.parent.mkdir(parents=True, exist_ok=True)

    cpu_model = SiameseDeltaECG(
        in_channels=model.in_channels,
        seq_len=model.seq_len,
        base_channels=model.backbone.base_channels,
        dropout=0.0,
    )
    cpu_model.load_state_dict(model.state_dict())
    cpu_model.eval()

    quantized_arrays: Dict[str, np.ndarray] = {}
    dequant_state: Dict[str, torch.Tensor] = {}
    total_raw_bytes = 0
    tensor_count = 0

    for name, param in cpu_model.state_dict().items():
        arr = param.detach().cpu().numpy()
        tensor_count += 1
        if arr.dtype in (np.float32, np.float64) and arr.ndim >= 2:
            max_abs = float(np.max(np.abs(arr))) + 1e-8
            scale = max_abs / 127.0
            q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
            quantized_arrays[f"{name}__q"] = q
            quantized_arrays[f"{name}__scale"] = np.array([scale], dtype=np.float32)
            dequant_state[name] = torch.from_numpy((q.astype(np.float32) * scale))
            total_raw_bytes += q.nbytes + 4
        else:
            f32 = arr.astype(np.float32)
            quantized_arrays[name] = f32
            dequant_state[name] = torch.from_numpy(f32.reshape(arr.shape))
            total_raw_bytes += f32.nbytes

    np.savez_compressed(npz_path, **quantized_arrays)

    # Measure FP32 vs dequantized INT8 logit parity on deterministic dummy pairs
    gen = torch.Generator().manual_seed(123)
    dummy_curr = torch.randn(4, cpu_model.in_channels, cpu_model.seq_len, generator=gen)
    dummy_base = torch.randn(4, cpu_model.in_channels, cpu_model.seq_len, generator=gen)
    dequant_model = SiameseDeltaECG(
        in_channels=cpu_model.in_channels,
        seq_len=cpu_model.seq_len,
        base_channels=cpu_model.backbone.base_channels,
        dropout=0.0,
    )
    dequant_model.load_state_dict(dequant_state)
    dequant_model.eval()
    with torch.no_grad():
        fp32_logits = cpu_model(dummy_curr, dummy_base)
        int8_logits = dequant_model(dummy_curr, dummy_base)
        max_logit_diff = float(torch.max(torch.abs(fp32_logits - int8_logits)).item())

    # Write C99 header compatible with exports/esp32_s3/
    guard = f"CARDIOGUARD_{_format_c_identifier(symbol_prefix).upper()}_H"
    macro_prefix = _format_c_identifier(symbol_prefix).upper()
    c_lines = [
        "/* Auto-generated by CardioGuard Siamese Delta-ECG INT8 Exporter */",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <stdint.h>",
        "",
        f"#define {macro_prefix}_IN_CHANNELS {cpu_model.in_channels}",
        f"#define {macro_prefix}_SEQ_LEN {cpu_model.seq_len}",
        f"#define {macro_prefix}_EMB_DIM {cpu_model.emb_dim}",
        f"#define {macro_prefix}_TEMPERATURE {float(temperature):.6f}f",
        f"#define {macro_prefix}_THRESHOLD_MEDICAL {float(threshold_medical):.4f}f",
        "",
    ]

    for key, arr in quantized_arrays.items():
        c_name = f"{_format_c_identifier(symbol_prefix)}_{_format_c_identifier(key)}"
        flat = arr.reshape(-1)
        if arr.dtype == np.int8:
            values = ", ".join(str(int(v)) for v in flat)
            c_lines.append(f"static const int8_t {c_name}[{flat.size}] = {{ {values} }};")
        else:
            values = ", ".join(f"{float(v):.6e}f" for v in flat)
            c_lines.append(f"static const float {c_name}[{flat.size}] = {{ {values} }};")

    c_lines.extend(["", f"#endif // {guard}", ""])
    hdr_path.write_text("\n".join(c_lines), encoding="utf-8")

    return {
        "header_path": str(hdr_path),
        "npz_path": str(npz_path),
        "tensor_count": tensor_count,
        "raw_weight_kb": round(total_raw_bytes / 1024.0, 2),
        "header_file_kb": round(hdr_path.stat().st_size / 1024.0, 2),
        "temperature": round(float(temperature), 6),
        "threshold_medical": round(float(threshold_medical), 4),
        "max_logit_diff": round(max_logit_diff, 6),
    }
