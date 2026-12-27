"""Unified neural architectures & INT8 C99 exporter for Ischa (CardioGuard).

All architectures expose identical top-level backbone attribute names:
    `stem`, `layer1`, `layer2`, `layer3`, `layer4`, `pool`, `head`
so pretrained backbones (e.g. CODE-15% + SPHDB) transfer cleanly across
pre-training, two-stage fine-tuning, and knowledge distillation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple, Union

import numpy as np
import torch
import torch.nn as nn


BACKBONE_PREFIXES = ("stem.", "layer1.", "layer2.", "layer3.", "layer4.")


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation channel attention for 1D ECG feature maps."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(4, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1)
        return x * w


class ResSEBlock1D(nn.Module):
    """Compact residual 1D conv block with SE channel attention."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 7,
        stride: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch, reduction=8)
        self.downsample = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.drop(self.relu(self.bn1(self.conv1(x))))
        out = self.se(self.bn2(self.conv2(out)))
        return self.relu(out + self.downsample(x))


class InceptionSEBlock1D(nn.Module):
    """Parallel multi-scale Inception1D block (k=5, 11, 23, 41) + SE + residual shortcut.

    Captures both sharp QRS/Q-wave spikes (k=5, 11) and broad ST/T domes (k=23, 41).
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        branch_ch = max(1, out_ch // 4)
        rem_ch = out_ch - 3 * branch_ch

        self.b5 = nn.Conv1d(in_ch, branch_ch, kernel_size=5, stride=stride, padding=2, bias=False)
        self.b11 = nn.Conv1d(in_ch, branch_ch, kernel_size=11, stride=stride, padding=5, bias=False)
        self.b23 = nn.Conv1d(in_ch, branch_ch, kernel_size=23, stride=stride, padding=11, bias=False)
        self.b41 = nn.Conv1d(in_ch, rem_ch, kernel_size=41, stride=stride, padding=20, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.se = SEBlock1D(out_ch, reduction=8)
        self.shortcut = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([self.b5(x), self.b11(x), self.b23(x), self.b41(x)], dim=1)
        out = self.se(self.drop(self.bn(out)))
        return self.relu(out + self.shortcut(x))


class MultiScaleInception1D(nn.Module):
    """Multi-scale 1D-Inception-SE architecture for 500 Hz ECG screening."""

    def __init__(
        self,
        in_channels: int = 4,
        base_channels: int = 32,
        num_classes: int = 1,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.arch = "inception1d"
        self.in_channels = int(in_channels)
        self.base_channels = int(base_channels)
        self.num_classes = int(num_classes)

        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = InceptionSEBlock1D(base_channels, base_channels, stride=2, dropout=dropout * 0.5)
        self.layer2 = InceptionSEBlock1D(base_channels, base_channels * 2, stride=2, dropout=dropout * 0.7)
        self.layer3 = InceptionSEBlock1D(base_channels * 2, base_channels * 4, stride=2, dropout=dropout)
        self.layer4 = InceptionSEBlock1D(base_channels * 4, base_channels * 6, stride=2, dropout=dropout)
        self.pool = nn.AdaptiveAvgPool1d(1)
        hidden = 128 if num_classes > 1 else 64
        self.head = nn.Sequential(
            nn.Linear(base_channels * 6, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        return self.head(self.pool(h).squeeze(-1))

    def extract_backbone_state_dict(self) -> Dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu().clone()
            for k, v in self.state_dict().items()
            if k.startswith(BACKBONE_PREFIXES)
        }


class EdgeStudentResNetSE(nn.Module):
    """Compact ESP32-S3-optimized 1D-ResNet-SE student for Knowledge Distillation."""

    def __init__(
        self,
        in_channels: int = 4,
        base_channels: int = 24,
        num_classes: int = 1,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.arch = "edge_student"
        self.in_channels = int(in_channels)
        self.base_channels = int(base_channels)
        self.num_classes = int(num_classes)

        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, kernel_size=13, stride=2, padding=6, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = ResSEBlock1D(base_channels, base_channels, kernel_size=7, stride=2, dropout=dropout * 0.5)
        self.layer2 = ResSEBlock1D(base_channels, base_channels * 2, kernel_size=7, stride=2, dropout=dropout * 0.7)
        self.layer3 = ResSEBlock1D(base_channels * 2, base_channels * 3, kernel_size=5, stride=2, dropout=dropout)
        self.layer4 = ResSEBlock1D(base_channels * 3, base_channels * 4, kernel_size=5, stride=2, dropout=dropout)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(base_channels * 4, 48),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(48, num_classes),
        )

    @property
    def emb_dim(self) -> int:
        return self.base_channels * 4

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        return self.pool(h).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_embedding(x))

    def extract_backbone_state_dict(self) -> Dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu().clone()
            for k, v in self.state_dict().items()
            if k.startswith(BACKBONE_PREFIXES)
        }


class AdaptiveConcatPool1d(nn.Module):
    """Concatenates AdaptiveAvgPool1d(1) and AdaptiveMaxPool1d(1) (`ecg_ptbxl_benchmarking` style)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x.mean(dim=-1, keepdim=True), x.amax(dim=-1, keepdim=True)], dim=1)


class XResNet1DBottleneck(nn.Module):
    """1D XResNet bottleneck block with SE attention (`helme/ecg_ptbxl_benchmarking` inspired)."""

    expansion = 4

    def __init__(self, in_ch: int, mid_ch: int, stride: int = 1, dropout: float = 0.0):
        super().__init__()
        out_ch = mid_ch * self.expansion
        self.conv1 = nn.Conv1d(in_ch, mid_ch, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(mid_ch)
        self.conv2 = nn.Conv1d(mid_ch, mid_ch, kernel_size=5, stride=stride, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(mid_ch)
        self.conv3 = nn.Conv1d(mid_ch, out_ch, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch, reduction=8)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if stride != 1 or in_ch != out_ch:
            layers = []
            if stride != 1:
                layers.append(nn.AvgPool1d(kernel_size=2, stride=stride, ceil_mode=True))
            layers.append(nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm1d(out_ch))
            self.downsample: nn.Module = nn.Sequential(*layers)
        else:
            self.downsample = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.drop(self.relu(self.bn2(self.conv2(out))))
        out = self.se(self.bn3(self.conv3(out)))
        return self.relu(out + self.downsample(x))


class XResNet1D101(nn.Module):
    """1D XResNet-101 (`[3, 4, 23, 3]`) with SE attention and AdaptiveConcatPool1d."""

    def __init__(
        self,
        in_channels: int = 12,
        base_channels: int = 32,
        num_classes: int = 1,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.arch = "xresnet1d101"
        self.in_channels = int(in_channels)
        self.base_channels = int(base_channels)
        self.num_classes = int(num_classes)

        c = base_channels
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, c, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(c),
            nn.ReLU(inplace=True),
            nn.Conv1d(c, c, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(c),
            nn.ReLU(inplace=True),
            nn.Conv1d(c, c * 2, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(c * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        in_cur = c * 2
        self.layer1, in_cur = self._make_stage(in_cur, c, blocks=3, stride=1, dropout=dropout * 0.25)
        self.layer2, in_cur = self._make_stage(in_cur, c * 2, blocks=4, stride=2, dropout=dropout * 0.4)
        self.layer3, in_cur = self._make_stage(in_cur, c * 4, blocks=23, stride=2, dropout=dropout * 0.5)
        self.layer4, in_cur = self._make_stage(in_cur, c * 8, blocks=3, stride=2, dropout=dropout * 0.6)
        self.pool = AdaptiveConcatPool1d()
        self.head = nn.Sequential(
            nn.BatchNorm1d(in_cur * 2),
            nn.Dropout(dropout),
            nn.Linear(in_cur * 2, 128 if num_classes > 1 else 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128 if num_classes > 1 else 64, num_classes),
        )

    @staticmethod
    def _make_stage(in_ch: int, mid_ch: int, blocks: int, stride: int, dropout: float) -> Tuple[nn.Sequential, int]:
        layers = [XResNet1DBottleneck(in_ch, mid_ch, stride=stride, dropout=dropout)]
        out_ch = mid_ch * XResNet1DBottleneck.expansion
        for _ in range(1, blocks):
            layers.append(XResNet1DBottleneck(out_ch, mid_ch, stride=1, dropout=dropout))
        return nn.Sequential(*layers), out_ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        return self.head(self.pool(h).squeeze(-1))

    def extract_backbone_state_dict(self) -> Dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu().clone()
            for k, v in self.state_dict().items()
            if k.startswith(BACKBONE_PREFIXES)
        }


class CODEResNetBlock1D(nn.Module):
    """Wide-kernel (`k=17`) residual block inspired by `antonior92/automatic-ecg-diagnosis`."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 17,
        downsample: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        pad = kernel_size // 2
        self.downsample = int(downsample)
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, stride=1, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=kernel_size, stride=self.downsample, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.skip_pool = nn.MaxPool1d(kernel_size=self.downsample, stride=self.downsample, ceil_mode=True) if self.downsample > 1 else nn.Identity()
        self.skip_conv = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = self.skip_conv(self.skip_pool(x))
        out = self.drop(self.relu(self.bn1(self.conv1(x))))
        out = self.bn2(self.conv2(out))
        if out.shape[-1] != skip.shape[-1]:
            skip = nn.functional.interpolate(skip, size=out.shape[-1], mode="nearest")
        return self.relu(out + skip)


class CODEResNet1D(nn.Module):
    """Ribeiro (Nature Comm. 2020) `automatic-ecg-diagnosis` inspired 1D wide-kernel ResNet."""

    def __init__(
        self,
        in_channels: int = 12,
        base_channels: int = 32,
        num_classes: int = 1,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.arch = "code_resnet1d"
        self.in_channels = int(in_channels)
        self.base_channels = int(base_channels)
        self.num_classes = int(num_classes)

        c = base_channels
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, c, kernel_size=17, stride=1, padding=8, bias=False),
            nn.BatchNorm1d(c),
            nn.ReLU(inplace=True),
        )
        self.layer1 = CODEResNetBlock1D(c, c * 2, kernel_size=17, downsample=4, dropout=dropout * 0.5)
        self.layer2 = CODEResNetBlock1D(c * 2, c * 3, kernel_size=17, downsample=4, dropout=dropout * 0.7)
        self.layer3 = CODEResNetBlock1D(c * 3, c * 4, kernel_size=17, downsample=4, dropout=dropout)
        self.layer4 = CODEResNetBlock1D(c * 4, c * 6, kernel_size=17, downsample=4, dropout=dropout)
        self.pool = nn.AdaptiveAvgPool1d(1)
        hidden = 128 if num_classes > 1 else 64
        self.head = nn.Sequential(
            nn.Linear(c * 6, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        return self.head(self.pool(h).squeeze(-1))

    def extract_backbone_state_dict(self) -> Dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu().clone()
            for k, v in self.state_dict().items()
            if k.startswith(BACKBONE_PREFIXES)
        }


def build_backbone_model(
    arch: str,
    in_channels: int = 4,
    base_channels: int = 32,
    num_classes: int = 1,
    dropout: float = 0.25,
) -> nn.Module:
    """Factory creating `resnet_se`, `inception1d`, `edge_student`, `xresnet1d101`, or `code_resnet1d`."""
    arch_l = str(arch).strip().lower()
    if arch_l == "inception1d":
        return MultiScaleInception1D(
            in_channels=in_channels,
            base_channels=base_channels,
            num_classes=num_classes,
            dropout=dropout,
        )
    if arch_l == "edge_student":
        return EdgeStudentResNetSE(
            in_channels=in_channels,
            base_channels=base_channels,
            num_classes=num_classes,
            dropout=dropout,
        )
    if arch_l == "xresnet1d101":
        return XResNet1D101(
            in_channels=in_channels,
            base_channels=base_channels,
            num_classes=num_classes,
            dropout=dropout,
        )
    if arch_l == "code_resnet1d":
        return CODEResNet1D(
            in_channels=in_channels,
            base_channels=base_channels,
            num_classes=num_classes,
            dropout=dropout,
        )
    if arch_l == "resnet_se":
        from scripts.train_4lead_resnet_chapman_gpu import ECG4Lead500HzResNetSE

        model = ECG4Lead500HzResNetSE(
            in_channels=in_channels,
            base_channels=base_channels,
            dropout=dropout,
        )
        if num_classes != 1:
            hidden = 128
            model.head = nn.Sequential(
                nn.Linear(base_channels * 6, hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden, num_classes),
            )
        model.arch = "resnet_se"  # type: ignore[attr-defined]
        return model
    raise ValueError(f"Unsupported architecture '{arch}'. Choose from: resnet_se, inception1d, edge_student, xresnet1d101, code_resnet1d.")


def _format_c_id(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name)


def build_dequantized_int8_model(
    model: nn.Module,
    arch: str,
    in_channels: int,
    base_channels: int,
    num_classes: int = 1,
) -> Tuple[nn.Module, Dict[str, np.ndarray], int]:
    """Quantize model weights symmetrically per-tensor to INT8 and return dequantized clone."""
    cpu_state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    quantized_arrays: Dict[str, np.ndarray] = {}
    dequant_state: Dict[str, torch.Tensor] = {}
    total_raw_bytes = 0

    for name, arr in cpu_state.items():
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

    dequant_model = build_backbone_model(
        arch=arch,
        in_channels=in_channels,
        base_channels=base_channels,
        num_classes=num_classes,
        dropout=0.0,
    )
    dequant_model.load_state_dict(dequant_state)
    dequant_model.eval()
    return dequant_model, quantized_arrays, total_raw_bytes


def export_model_int8(
    model: nn.Module,
    arch: str,
    in_channels: int,
    seq_len: int,
    base_channels: int,
    out_npz: Union[str, Path],
    out_header: Union[str, Path],
    symbol_prefix: str,
    temperature: float = 1.0,
    threshold_medical: float = 0.35,
    num_classes: int = 1,
) -> Dict[str, Any]:
    """Export any supported architecture as symmetric per-tensor INT8 `.npz` + C99 `.h`."""
    npz_path = Path(out_npz)
    hdr_path = Path(out_header)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    hdr_path.parent.mkdir(parents=True, exist_ok=True)

    cpu_model = build_backbone_model(
        arch=arch,
        in_channels=in_channels,
        base_channels=base_channels,
        num_classes=num_classes,
        dropout=0.0,
    )
    cpu_model.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
    cpu_model.eval()

    dequant_model, quantized_arrays, total_raw_bytes = build_dequantized_int8_model(
        model=cpu_model,
        arch=arch,
        in_channels=in_channels,
        base_channels=base_channels,
        num_classes=num_classes,
    )
    np.savez_compressed(npz_path, **quantized_arrays)

    gen = torch.Generator().manual_seed(123)
    dummy_x = torch.randn(4, in_channels, seq_len, generator=gen)
    with torch.no_grad():
        fp32_logits = cpu_model(dummy_x)
        int8_logits = dequant_model(dummy_x)
        max_logit_diff = float(torch.max(torch.abs(fp32_logits - int8_logits)).item())

    guard = f"CARDIOGUARD_{_format_c_id(symbol_prefix).upper()}_H"
    macro_prefix = _format_c_id(symbol_prefix).upper()
    c_lines = [
        f"/* Auto-generated by CardioGuard INT8 Exporter (arch={arch}) */",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <stdint.h>",
        "",
        f"#define {macro_prefix}_ARCH \"{arch}\"",
        f"#define {macro_prefix}_IN_CHANNELS {int(in_channels)}",
        f"#define {macro_prefix}_SEQ_LEN {int(seq_len)}",
        f"#define {macro_prefix}_TEMPERATURE {float(temperature):.6f}f",
        f"#define {macro_prefix}_THRESHOLD_MEDICAL {float(threshold_medical):.4f}f",
        "",
    ]

    for key, arr in quantized_arrays.items():
        c_name = f"{_format_c_id(symbol_prefix)}_{_format_c_id(key)}"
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
        "arch": arch,
        "header_path": str(hdr_path),
        "npz_path": str(npz_path),
        "raw_weight_kb": round(total_raw_bytes / 1024.0, 2),
        "header_file_kb": round(hdr_path.stat().st_size / 1024.0, 2),
        "temperature": round(float(temperature), 6),
        "threshold_medical": round(float(threshold_medical), 4),
        "max_logit_diff": round(max_logit_diff, 6),
    }
