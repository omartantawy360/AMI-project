"""Pure-PyTorch, Python 3.12/3.13-native adapter for `wanglab/ecg-fm` (`bowang-lab/ECG-FM`).

Loads `mimic_iv_ecg_finetuned.pt` and `mimic_iv_ecg_physionet_pretrained.pt` directly
with ZERO `fairseq_signals` dependency, mirroring the exact `ECGTransformerModel` +
`ECGTransformerClassificationModel` module/state_dict key hierarchy.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ECG_FM_LEAD_ORDER: List[str] = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
]

ECG_FM_MIMIC_LABELS: List[str] = [
    "Poor data quality",
    "Sinus rhythm",
    "Premature ventricular contraction",
    "Tachycardia",
    "Ventricular tachycardia",
    "Supraventricular tachycardia with aberrancy",
    "Bradycardia",
    "Infarction",
    "Atrioventricular block",
    "Right bundle branch block",
    "Left bundle branch block",
    "Electronic pacemaker",
    "Atrial fibrillation",
    "Atrial flutter",
    "Accessory pathway conduction",
    "1st degree atrioventricular block",
    "Bifascicular block",
]

ECG_FM_INFARCTION_IDX: int = 7


class _SamePad(nn.Module):
    def __init__(self, kernel_size: int):
        super().__init__()
        self.remove = 1 if kernel_size % 2 == 0 else 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.remove > 0:
            return x[:, :, :-self.remove]
        return x


class _TransposeLast(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(-2, -1)


class _ConvFeatureExtraction(nn.Module):
    """Mirrors `fairseq_signals.modules.ConvFeatureExtraction`."""

    def __init__(
        self,
        conv_layers: List[Tuple[int, int, int]],
        in_d: int = 12,
        dropout: float = 0.0,
        mode: str = "default",
        conv_bias: bool = False,
    ):
        super().__init__()
        self.conv_layers = nn.ModuleList()
        cur_in = int(in_d)
        for i, (dim, k, stride) in enumerate(conv_layers):
            dim, k, stride = int(dim), int(k), int(stride)
            conv = nn.Conv1d(cur_in, dim, k, stride=stride, bias=conv_bias)
            if mode == "layer_norm":
                block = nn.Sequential(
                    conv,
                    nn.Dropout(dropout),
                    nn.Sequential(
                        _TransposeLast(),
                        nn.LayerNorm(dim, elementwise_affine=True),
                        _TransposeLast(),
                    ),
                    nn.GELU(),
                )
            elif mode == "default" and i == 0:
                block = nn.Sequential(
                    conv,
                    nn.Dropout(dropout),
                    nn.GroupNorm(dim, dim, affine=True),
                    nn.GELU(),
                )
            else:
                block = nn.Sequential(conv, nn.Dropout(dropout), nn.GELU())
            self.conv_layers.append(block)
            cur_in = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 3:
            x = x.unsqueeze(1)
        for layer in self.conv_layers:
            x = layer(x)
        return x


class _ConvPositionalEncoding(nn.Module):
    """Mirrors `fairseq_signals.modules.ConvPositionalEncoding`."""

    def __init__(self, embed_dim: int, conv_pos: int = 128, conv_pos_groups: int = 16):
        super().__init__()
        conv = nn.Conv1d(
            embed_dim,
            embed_dim,
            kernel_size=conv_pos,
            padding=conv_pos // 2,
            groups=conv_pos_groups,
        )
        std = math.sqrt(4.0 / (conv_pos * embed_dim))
        nn.init.normal_(conv.weight, mean=0.0, std=std)
        nn.init.constant_(conv.bias, 0.0)
        conv = nn.utils.parametrizations.weight_norm(conv, name="weight", dim=2)
        self.pos_conv = nn.Sequential(conv, _SamePad(conv_pos), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        return self.pos_conv(x.transpose(1, 2)).transpose(1, 2)


class _FairseqMultiHeadAttention(nn.Module):
    """Fast SDPA-based equivalent of `fairseq_signals.modules.MultiHeadAttention`."""

    def __init__(self, embed_dim: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.n_heads = int(n_heads)
        self.head_dim = self.embed_dim // self.n_heads
        self.dropout = float(dropout)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.out_proj(out)


class _FairseqTransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        ffn_dim: int,
        n_heads: int,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        activation_dropout: float = 0.0,
        layer_norm_first: bool = False,
    ):
        super().__init__()
        self.layer_norm_first = bool(layer_norm_first)
        self.self_attn = _FairseqMultiHeadAttention(embed_dim, n_heads, dropout=attention_dropout)
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(activation_dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        if self.layer_norm_first:
            x = self.self_attn_layer_norm(x)
            x = self.dropout1(self.self_attn(x)) + residual
            residual = x
            x = self.final_layer_norm(x)
            x = self.dropout2(F.gelu(self.fc1(x)))
            x = self.dropout3(self.fc2(x)) + residual
        else:
            x = self.dropout1(self.self_attn(x)) + residual
            x = self.self_attn_layer_norm(x)
            residual = x
            x = self.dropout2(F.gelu(self.fc1(x)))
            x = self.dropout3(self.fc2(x)) + residual
            x = self.final_layer_norm(x)
        return x


class _FairseqTransformerEncoder(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        ffn_dim: int,
        n_layers: int,
        n_heads: int,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        activation_dropout: float = 0.0,
        layer_norm_first: bool = False,
    ):
        super().__init__()
        self.layer_norm_first = bool(layer_norm_first)
        self.layers = nn.ModuleList(
            [
                _FairseqTransformerEncoderLayer(
                    embed_dim=embed_dim,
                    ffn_dim=ffn_dim,
                    n_heads=n_heads,
                    dropout=dropout,
                    attention_dropout=attention_dropout,
                    activation_dropout=activation_dropout,
                    layer_norm_first=layer_norm_first,
                )
                for _ in range(n_layers)
            ]
        )
        self.layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        if self.layer_norm_first:
            x = self.layer_norm(x)
        return x


class ECGFMBackbone(nn.Module):
    """Pure-PyTorch equivalent of `ECGTransformerModel`."""

    def __init__(
        self,
        in_d: int = 12,
        conv_layers: Optional[List[Tuple[int, int, int]]] = None,
        extractor_mode: str = "default",
        conv_bias: bool = False,
        embed_dim: int = 1024,
        ffn_dim: int = 4096,
        n_layers: int = 24,
        n_heads: int = 16,
        conv_pos: int = 128,
        conv_pos_groups: int = 16,
        layer_norm_first: bool = False,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        activation_dropout: float = 0.0,
    ):
        super().__init__()
        if conv_layers is None:
            conv_layers = [(256, 2, 2)] * 4
        feat_dim = int(conv_layers[-1][0])
        self.embed_dim = int(embed_dim)
        self.feature_extractor = _ConvFeatureExtraction(
            conv_layers=conv_layers,
            in_d=in_d,
            dropout=0.0,
            mode=extractor_mode,
            conv_bias=conv_bias,
        )
        self.layer_norm = nn.LayerNorm(feat_dim)
        self.post_extract_proj = nn.Linear(feat_dim, embed_dim) if feat_dim != embed_dim else None
        self.conv_pos = _ConvPositionalEncoding(embed_dim, conv_pos=conv_pos, conv_pos_groups=conv_pos_groups)
        self.encoder = _FairseqTransformerEncoder(
            embed_dim=embed_dim,
            ffn_dim=ffn_dim,
            n_layers=n_layers,
            n_heads=n_heads,
            dropout=dropout,
            attention_dropout=attention_dropout,
            activation_dropout=activation_dropout,
            layer_norm_first=layer_norm_first,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T) -> returns sequence features (B, T', embed_dim)
        feats = self.feature_extractor(x).transpose(1, 2)
        feats = self.layer_norm(feats)
        if self.post_extract_proj is not None:
            feats = self.post_extract_proj(feats)
        feats = feats + self.conv_pos(feats)
        return self.encoder(feats)


class ECGFMClassifier(nn.Module):
    """Pure-PyTorch equivalent of `ECGTransformerClassificationModel`."""

    def __init__(self, encoder: ECGFMBackbone, num_labels: Optional[int] = 17):
        super().__init__()
        self.encoder = encoder
        self.num_labels = int(num_labels) if num_labels is not None else 0
        self.proj = nn.Linear(encoder.embed_dim, self.num_labels) if self.num_labels > 0 else None

    def forward(self, source: torch.Tensor) -> Dict[str, Optional[torch.Tensor]]:
        seq = self.encoder(source)
        emb = seq.mean(dim=1)
        logits = self.proj(emb) if self.proj is not None else None
        return {"emb": emb, "logits": logits}


def _remap_fairseq_keys(raw_sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Normalize pretrained vs finetuned prefixes and legacy weight_norm keys."""
    has_enc_prefix = any(k.startswith("encoder.feature_extractor.") for k in raw_sd)
    remapped: Dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        nk = k
        # Strip DDP wrapper if present
        if nk.startswith("module."):
            nk = nk[len("module."):]
        # Add `encoder.` prefix if loading a raw pretrained backbone
        if not has_enc_prefix and (
            nk.startswith("feature_extractor.")
            or nk.startswith("layer_norm.")
            or nk.startswith("post_extract_proj.")
            or nk.startswith("conv_pos.")
            or nk.startswith("encoder.")
        ):
            nk = f"encoder.{nk}"
        # Remap legacy torch.nn.utils.weight_norm keys -> torch.nn.utils.parametrizations.weight_norm
        if ".pos_conv.0.weight_g" in nk:
            nk = nk.replace(".pos_conv.0.weight_g", ".pos_conv.0.parametrizations.weight.original0")
        elif ".pos_conv.0.weight_v" in nk:
            nk = nk.replace(".pos_conv.0.weight_v", ".pos_conv.0.parametrizations.weight.original1")
        # Remap ConvFeatureExtraction LayerNorm wrapper nesting if present
        remapped[nk] = v
    return remapped


def _extract_cfg_dict(payload: Dict[str, Any]) -> Dict[str, Any]:
    cfg = payload.get("cfg") or payload.get("args") or {}
    if isinstance(cfg, dict):
        return cfg
    if hasattr(cfg, "__dict__"):
        return dict(cfg.__dict__)
    return {}


def _infer_arch_from_state_dict(sd: Dict[str, torch.Tensor], cfg: Dict[str, Any]) -> Dict[str, Any]:
    model_cfg = cfg.get("model", {}) if isinstance(cfg.get("model"), dict) else {}
    # Conv layers
    conv_cfg_raw = model_cfg.get("conv_feature_layers")
    conv_layers: List[Tuple[int, int, int]] = []
    if isinstance(conv_cfg_raw, str):
        try:
            parsed = ast.literal_eval(conv_cfg_raw)
            conv_layers = [(int(a), int(b), int(c)) for a, b, c in parsed]
        except Exception:
            conv_layers = []
    if not conv_layers:
        idx = 0
        while f"encoder.feature_extractor.conv_layers.{idx}.0.weight" in sd:
            w = sd[f"encoder.feature_extractor.conv_layers.{idx}.0.weight"]
            out_ch, _, k = int(w.shape[0]), int(w.shape[1]), int(w.shape[2])
            stride = int(k) if k >= 2 else 2
            conv_layers.append((out_ch, k, stride))
            idx += 1
    if not conv_layers:
        conv_layers = [(256, 2, 2)] * 4

    in_d = int(sd["encoder.feature_extractor.conv_layers.0.0.weight"].shape[1]) if "encoder.feature_extractor.conv_layers.0.0.weight" in sd else int(model_cfg.get("in_d", 12))
    conv_bias = "encoder.feature_extractor.conv_layers.0.0.bias" in sd
    extractor_mode = "layer_norm" if "encoder.feature_extractor.conv_layers.1.2.1.weight" in sd else "default"

    # Transformer dims
    layer_indices = []
    for k in sd:
        if k.startswith("encoder.encoder.layers.") and ".fc1.weight" in k:
            parts = k.split(".")
            if len(parts) >= 4 and parts[3].isdigit():
                layer_indices.append(int(parts[3]))
    n_layers = (max(layer_indices) + 1) if layer_indices else int(model_cfg.get("encoder_layers", 24))
    fc1_key = "encoder.encoder.layers.0.fc1.weight"
    if fc1_key in sd:
        ffn_dim, embed_dim = int(sd[fc1_key].shape[0]), int(sd[fc1_key].shape[1])
    else:
        embed_dim = int(model_cfg.get("encoder_embed_dim", 1024))
        ffn_dim = int(model_cfg.get("encoder_ffn_embed_dim", 4096))

    n_heads = int(model_cfg.get("encoder_attention_heads", max(1, embed_dim // 64)))
    if embed_dim % n_heads != 0:
        n_heads = max(1, math.gcd(embed_dim, 16))

    # Conv positional encoding
    pos_key = "encoder.conv_pos.pos_conv.0.parametrizations.weight.original1"
    if pos_key in sd:
        pw = sd[pos_key]
        conv_pos = int(pw.shape[2])
        conv_pos_groups = max(1, embed_dim // int(pw.shape[1]))
    else:
        conv_pos = int(model_cfg.get("conv_pos", 128))
        conv_pos_groups = int(model_cfg.get("conv_pos_groups", 16))

    layer_norm_first = bool(model_cfg.get("layer_norm_first", False))
    num_labels = int(sd["proj.weight"].shape[0]) if "proj.weight" in sd else 0

    return {
        "in_d": in_d,
        "conv_layers": conv_layers,
        "extractor_mode": extractor_mode,
        "conv_bias": conv_bias,
        "embed_dim": embed_dim,
        "ffn_dim": ffn_dim,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "conv_pos": conv_pos,
        "conv_pos_groups": conv_pos_groups,
        "layer_norm_first": layer_norm_first,
        "num_labels": num_labels,
    }


def load_ecg_fm_checkpoint(
    ckpt_path: Union[str, Path],
    device: torch.device,
) -> Tuple[ECGFMClassifier, Dict[str, Any]]:
    """Load `wanglab/ecg-fm` `.pt` checkpoint in pure PyTorch (zero `fairseq_signals`)."""
    ckpt_path = Path(ckpt_path)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        raw_sd = payload.get("model", payload.get("state_dict", payload))
        cfg = _extract_cfg_dict(payload)
    else:
        raise ValueError(f"Unsupported checkpoint payload type: {type(payload)}")

    sd = _remap_fairseq_keys(raw_sd)
    arch_cfg = _infer_arch_from_state_dict(sd, cfg)
    backbone = ECGFMBackbone(
        in_d=arch_cfg["in_d"],
        conv_layers=arch_cfg["conv_layers"],
        extractor_mode=arch_cfg["extractor_mode"],
        conv_bias=arch_cfg["conv_bias"],
        embed_dim=arch_cfg["embed_dim"],
        ffn_dim=arch_cfg["ffn_dim"],
        n_layers=arch_cfg["n_layers"],
        n_heads=arch_cfg["n_heads"],
        conv_pos=arch_cfg["conv_pos"],
        conv_pos_groups=arch_cfg["conv_pos_groups"],
        layer_norm_first=arch_cfg["layer_norm_first"],
    )
    model = ECGFMClassifier(backbone, num_labels=arch_cfg["num_labels"])
    incompatible = model.load_state_dict(sd, strict=False)
    matched = len(model.state_dict()) - len(incompatible.missing_keys)
    info = {
        **arch_cfg,
        "matched_keys": int(matched),
        "total_model_keys": int(len(model.state_dict())),
        "missing_keys": list(incompatible.missing_keys)[:10],
        "unexpected_count": int(len(incompatible.unexpected_keys)),
    }
    model.to(device)
    model.eval()
    return model, info


def prepare_ecgfm_5s_segments(X_12lead_500hz: np.ndarray) -> np.ndarray:
    """Standardize `(N, 12, 5000)` ECGs per-lead and split into `(2*N, 12, 2500)` 5s windows."""
    x = np.asarray(X_12lead_500hz, dtype=np.float32)
    if x.ndim != 3 or x.shape[1] != 12:
        raise ValueError(f"Expected (N, 12, T) input, got shape {x.shape}")
    mean = np.mean(x, axis=-1, keepdims=True)
    std = np.std(x, axis=-1, keepdims=True)
    const_mask = std < 1e-6
    x_norm = np.where(const_mask, 0.0, (x - mean) / np.where(const_mask, 1.0, std)).astype(np.float32)
    x_norm = np.nan_to_num(x_norm, nan=0.0, posinf=0.0, neginf=0.0)
    if x_norm.shape[2] >= 5000:
        w1 = x_norm[:, :, :2500]
        w2 = x_norm[:, :, 2500:5000]
    elif x_norm.shape[2] >= 2500:
        w1 = x_norm[:, :, :2500]
        w2 = x_norm[:, :, -2500:]
    else:
        pad = np.zeros((x_norm.shape[0], 12, 2500), dtype=np.float32)
        pad[:, :, : x_norm.shape[2]] = x_norm
        w1 = pad
        w2 = pad
    # Interleave [r0_w1, r0_w2, r1_w1, r1_w2, ...]
    segs = np.empty((x_norm.shape[0] * 2, 12, 2500), dtype=np.float32)
    segs[0::2] = w1
    segs[1::2] = w2
    return segs


@torch.no_grad()
def extract_ecgfm_features(
    model: ECGFMClassifier,
    X_12lead_500hz: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
    label: str = "ECG-FM",
) -> Dict[str, np.ndarray]:
    """Extract averaged 5s-window embeddings & sigmoid probs for `(N, 12, 5000)` records."""
    segs = prepare_ecgfm_5s_segments(X_12lead_500hz)
    use_amp = device.type == "cuda"
    emb_parts: List[np.ndarray] = []
    prob_parts: List[np.ndarray] = []
    n_segs = len(segs)

    for s in range(0, n_segs, batch_size):
        bx = torch.from_numpy(segs[s : s + batch_size]).to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(bx)
        emb_parts.append(out["emb"].float().cpu().numpy())
        if out["logits"] is not None:
            prob_parts.append(torch.sigmoid(out["logits"].float()).cpu().numpy())
        done = min(s + batch_size, n_segs)
        if n_segs >= 4000 and (done % 4000 < batch_size or done == n_segs):
            print(f"  [{label}] Encoded {done // 2}/{n_segs // 2} records", flush=True)

    emb_all = np.concatenate(emb_parts, axis=0)
    emb_avg = 0.5 * (emb_all[0::2] + emb_all[1::2])
    result: Dict[str, np.ndarray] = {"embeddings": emb_avg.astype(np.float32)}
    if prob_parts:
        probs_all = np.concatenate(prob_parts, axis=0)
        probs_avg = 0.5 * (probs_all[0::2] + probs_all[1::2])
        result["probs"] = probs_avg.astype(np.float32)
    return result
