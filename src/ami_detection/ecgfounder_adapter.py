"""Pure-PyTorch adapter for PKUDigitalHealth/ECGFounder (10M+ ECGs, 12-Lead & 1-Lead).

Architecture matches `net1d.py` from PKUDigitalHealth/ECGFounder (MIT License,
author: Shenda Hong / Jun Li et al., arXiv:2410.04133) verbatim so official
`12_lead_ECGFounder.pth` and `1_lead_ECGFounder.pth` checkpoints load with
exact key compatibility.

Original MIT License attribution:
    PKUDigitalHealth/ECGFounder — https://github.com/PKUDigitalHealth/ECGFounder
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ECGFOUNDER_LEAD_ORDER: List[str] = [
    "I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"
]
ECGFOUNDER_HF_REPO: str = "PKUDigitalHealth/ECGFounder"
ECGFOUNDER_12L_FILE: str = "12_lead_ECGFounder.pth"
ECGFOUNDER_1L_FILE: str = "1_lead_ECGFounder.pth"


class MyConv1dPadSame(nn.Module):
    """1D Convolution with TensorFlow-style SAME padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.groups = groups
        self.conv = nn.Conv1d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            groups=self.groups,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dim = x.shape[-1]
        out_dim = (in_dim + self.stride - 1) // self.stride
        p = max(0, (out_dim - 1) * self.stride + self.kernel_size - in_dim)
        pad_left = p // 2
        pad_right = p - pad_left
        return self.conv(F.pad(x, (pad_left, pad_right), "constant", 0))


class MyMaxPool1dPadSame(nn.Module):
    """1D MaxPool with SAME padding."""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.max_pool = nn.MaxPool1d(kernel_size=self.kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = max(0, self.kernel_size - 1)
        pad_left = p // 2
        pad_right = p - pad_left
        return self.max_pool(F.pad(x, (pad_left, pad_right), "constant", 0))


class Swish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class BasicBlock(nn.Module):
    """ECGFounder Net1D residual SE bottleneck block (exact state_dict compatibility)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        ratio: float,
        kernel_size: int,
        stride: int,
        groups: int,
        downsample: bool,
        is_first_block: bool = False,
        use_bn: bool = True,
        use_do: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.ratio = ratio
        self.kernel_size = kernel_size
        self.groups = groups
        self.downsample = downsample
        self.stride = stride if self.downsample else 1
        self.is_first_block = is_first_block
        self.use_bn = use_bn
        self.use_do = use_do
        self.middle_channels = int(self.out_channels * self.ratio)

        self.bn1 = nn.BatchNorm1d(in_channels)
        self.activation1 = Swish()
        self.do1 = nn.Dropout(p=0.5)
        self.conv1 = MyConv1dPadSame(in_channels, self.middle_channels, kernel_size=1, stride=1, groups=1)

        self.bn2 = nn.BatchNorm1d(self.middle_channels)
        self.activation2 = Swish()
        self.do2 = nn.Dropout(p=0.5)
        self.conv2 = MyConv1dPadSame(
            self.middle_channels, self.middle_channels, kernel_size=self.kernel_size, stride=self.stride, groups=self.groups
        )

        self.bn3 = nn.BatchNorm1d(self.middle_channels)
        self.activation3 = Swish()
        self.do3 = nn.Dropout(p=0.5)
        self.conv3 = MyConv1dPadSame(self.middle_channels, self.out_channels, kernel_size=1, stride=1, groups=1)

        r = 2
        self.se_fc1 = nn.Linear(self.out_channels, self.out_channels // r)
        self.se_fc2 = nn.Linear(self.out_channels // r, self.out_channels)
        self.se_activation = Swish()

        if self.downsample:
            self.max_pool = MyMaxPool1dPadSame(kernel_size=self.stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = x
        if not self.is_first_block:
            if self.use_bn:
                out = self.bn1(out)
            out = self.activation1(out)
            if self.use_do:
                out = self.do1(out)
        out = self.conv1(out)

        if self.use_bn:
            out = self.bn2(out)
        out = self.activation2(out)
        if self.use_do:
            out = self.do2(out)
        out = self.conv2(out)

        if self.use_bn:
            out = self.bn3(out)
        out = self.activation3(out)
        if self.use_do:
            out = self.do3(out)
        out = self.conv3(out)

        se = out.mean(-1)
        se = self.se_fc1(se)
        se = self.se_activation(se)
        se = self.se_fc2(se)
        se = torch.sigmoid(se)
        out = torch.einsum("abc,ab->abc", out, se)

        if self.downsample:
            identity = self.max_pool(identity)
        if self.out_channels != self.in_channels:
            identity = identity.transpose(-1, -2)
            ch1 = (self.out_channels - self.in_channels) // 2
            ch2 = self.out_channels - self.in_channels - ch1
            identity = F.pad(identity, (ch1, ch2), "constant", 0)
            identity = identity.transpose(-1, -2)

        return out + identity


class BasicStage(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        ratio: float,
        kernel_size: int,
        stride: int,
        groups: int,
        i_stage: int,
        m_blocks: int,
        use_bn: bool = True,
        use_do: bool = True,
        verbose: bool = False,
    ) -> None:
        super().__init__()
        self.m_blocks = m_blocks
        self.block_list = nn.ModuleList()
        for i_block in range(self.m_blocks):
            is_first_block = i_stage == 0 and i_block == 0
            if i_block == 0:
                downsample = True
                blk_stride = stride
                tmp_in_channels = in_channels
            else:
                downsample = False
                blk_stride = 1
                tmp_in_channels = out_channels
            self.block_list.append(
                BasicBlock(
                    in_channels=tmp_in_channels,
                    out_channels=out_channels,
                    ratio=ratio,
                    kernel_size=kernel_size,
                    stride=blk_stride,
                    groups=groups,
                    downsample=downsample,
                    is_first_block=is_first_block,
                    use_bn=use_bn,
                    use_do=use_do,
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for net in self.block_list:
            out = net(out)
        return out


class Net1D(nn.Module):
    """Official ECGFounder Net1D backbone."""

    def __init__(
        self,
        in_channels: int,
        base_filters: int,
        ratio: float,
        filter_list: List[int],
        m_blocks_list: List[int],
        kernel_size: int,
        stride: int,
        groups_width: int,
        n_classes: int,
        use_bn: bool = True,
        use_do: bool = True,
        return_features: bool = False,
        verbose: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.base_filters = base_filters
        self.ratio = ratio
        self.filter_list = list(filter_list)
        self.m_blocks_list = list(m_blocks_list)
        self.kernel_size = kernel_size
        self.stride = stride
        self.groups_width = groups_width
        self.n_stages = len(filter_list)
        self.n_classes = n_classes
        self.use_bn = use_bn
        self.use_do = use_do
        self.return_features = return_features
        self.verbose = verbose

        self.first_conv = MyConv1dPadSame(
            in_channels=in_channels,
            out_channels=self.base_filters,
            kernel_size=self.kernel_size,
            stride=2,
        )
        self.first_bn = nn.BatchNorm1d(base_filters)
        self.first_activation = Swish()

        self.stage_list = nn.ModuleList()
        cur_in = self.base_filters
        for i_stage in range(self.n_stages):
            out_ch = self.filter_list[i_stage]
            m_blocks = self.m_blocks_list[i_stage]
            self.stage_list.append(
                BasicStage(
                    in_channels=cur_in,
                    out_channels=out_ch,
                    ratio=self.ratio,
                    kernel_size=self.kernel_size,
                    stride=self.stride,
                    groups=max(1, out_ch // self.groups_width),
                    i_stage=i_stage,
                    m_blocks=m_blocks,
                    use_bn=self.use_bn,
                    use_do=self.use_do,
                    verbose=self.verbose,
                )
            )
            cur_in = out_ch

        self.dense = nn.Linear(cur_in, n_classes)

    def forward(self, x: torch.Tensor):
        out = self.first_conv(x)
        if self.use_bn:
            out = self.first_bn(out)
        out = self.first_activation(out)
        for net in self.stage_list:
            out = net(out)
        deep_features = out.mean(-1)
        logits = self.dense(deep_features)
        if self.return_features:
            return logits, deep_features
        return logits


def build_ecgfounder_net1d(
    in_channels: int = 12,
    n_classes: int = 150,
    return_features: bool = True,
    compact_mock: bool = False,
) -> Net1D:
    """Construct official ECGFounder Net1D (or tiny equivalent for unit tests)."""
    if compact_mock:
        return Net1D(
            in_channels=in_channels,
            base_filters=16,
            ratio=1,
            filter_list=[16, 32, 32, 64, 64, 64, 64],
            m_blocks_list=[1, 1, 1, 1, 1, 1, 1],
            kernel_size=16,
            stride=2,
            groups_width=16,
            use_bn=False,
            use_do=False,
            n_classes=n_classes,
            return_features=return_features,
        )
    return Net1D(
        in_channels=in_channels,
        base_filters=64,
        ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16,
        stride=2,
        groups_width=16,
        use_bn=False,
        use_do=False,
        n_classes=n_classes,
        return_features=return_features,
    )


def load_ecgfounder_backbone(
    ckpt_path: Union[str, Path],
    in_channels: int,
    device: torch.device,
    compact_mock: bool = False,
) -> Tuple[Net1D, Dict[str, Any]]:
    """Load official ECGFounder checkpoint and verify >90% parameter key match."""
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(raw, dict):
        state = raw.get("state_dict") or raw.get("model_state_dict") or raw.get("model") or raw
    else:
        raise ValueError(f"Unexpected checkpoint object type: {type(raw)}")

    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if not isinstance(v, torch.Tensor):
            continue
        nk = k[7:] if k.startswith("module.") else k
        cleaned[nk] = v

    n_classes = int(cleaned["dense.weight"].shape[0]) if "dense.weight" in cleaned else 150
    model = build_ecgfounder_net1d(
        in_channels=in_channels,
        n_classes=n_classes,
        return_features=True,
        compact_mock=compact_mock,
    )
    model_sd = model.state_dict()
    matched_keys = [
        k for k, v in cleaned.items() if k in model_sd and tuple(v.shape) == tuple(model_sd[k].shape)
    ]
    matched = len(matched_keys)
    total = len(model_sd)
    if total == 0 or (matched / total) < 0.90:
        raise RuntimeError(
            f"ECGFounder checkpoint key mismatch for {ckpt_path}: matched {matched}/{total} keys (<90%)."
        )

    model.load_state_dict({k: cleaned[k] for k in matched_keys}, strict=False)
    model.to(device).eval()
    return model, {
        "matched": matched,
        "total": total,
        "n_classes": n_classes,
        "embed_dim": int(model.filter_list[-1]),
        "in_channels": int(in_channels),
    }


def extract_ecgfounder_features(
    model: Net1D,
    X_f16: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    """Extract concatenated [deep_features, sigmoid(logits)] for ECGFounder probing."""
    model.eval()
    use_amp = device.type == "cuda"
    outs: List[np.ndarray] = []
    n = int(len(X_f16))
    with torch.no_grad():
        for s in range(0, n, batch_size):
            arr = X_f16[s : s + batch_size].astype(np.float32)
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            # Safe global per-record z-score normalization matching ECGFounder training
            mean = np.mean(arr, axis=(1, 2), keepdims=True)
            std = np.std(arr, axis=(1, 2), keepdims=True)
            safe_std = np.where(std < 1e-6, 1.0, std)
            arr = (arr - mean) / safe_std

            bx = torch.from_numpy(arr).to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, deep_feats = model(bx)
                probs = torch.sigmoid(logits)
            feat = torch.cat([deep_feats, probs], dim=1).float().cpu().numpy()
            outs.append(feat)
    if not outs:
        return np.zeros((0, int(model.filter_list[-1]) + int(model.n_classes)), dtype=np.float32)
    return np.concatenate(outs, axis=0).astype(np.float32)
