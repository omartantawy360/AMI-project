"""Multi-task clinical heads on frozen EdgeStudentResNetSE embeddings (Ischa v4).

Runs directly on the 128-d embedding already computed by Stage2-4L v4 on
ESP32-S3 — ZERO extra CNN compute:
  1. Culprit Coronary Artery Localization (`LAD`, `LCx`, `RCA`) + `VF_VT` watch
     trained on angiography-verified ACS/OMI labels.
  2. Arrhythmia Co-Screening (`AFIB_AFLT`, `TACHY`, `BRADY`, `CONDUCTION`)
     trained on PTB-XL diagnostic SCP codes.
Both heads export as ~10 KB INT8 C99 headers with FP32-vs-INT8 parity checks.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ami_detection.architectures import EdgeStudentResNetSE
from ami_detection.utils import set_seed


CULPRIT_CLASSES: List[str] = ["LAD", "LCx", "RCA", "VF_VT"]
ARRHYTHMIA_CLASSES: List[str] = ["AFIB_AFLT", "TACHY", "BRADY", "CONDUCTION"]

_LAD_TOKENS = {"LM", "PLAD", "MLAD", "DLAD", "DB", "LAD"}
_LCX_TOKENS = {"PLCX", "MLCX", "DLCX", "OM", "LCX"}
_RCA_TOKENS = {"PRCA", "MRCA", "DRCA", "RCA"}

_AFIB_CODES = {"AFIB", "AFLT"}
_TACHY_CODES = {"STACH", "SVTAC", "PSVT"}
_BRADY_CODES = {"SBRAD"}
_CONDUCTION_CODES = {"CLBBB", "CRBBB", "ILBBB", "IRBBB", "1AVB", "2AVB", "3AVB", "LAFB", "LPFB"}


class EmbeddingMultiLabelHead(nn.Module):
    """Compact LayerNorm -> Linear -> ReLU -> Dropout -> Linear multi-label head."""

    def __init__(
        self,
        emb_dim: int,
        num_outputs: int,
        hidden_dim: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.num_outputs = int(num_outputs)
        self.hidden_dim = int(hidden_dim)
        self.norm = nn.LayerNorm(self.emb_dim)
        self.fc1 = nn.Linear(self.emb_dim, self.hidden_dim)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(self.hidden_dim, self.num_outputs)

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.fc1(self.norm(emb))))
        return self.fc2(h)


def extract_student_embeddings(
    student: EdgeStudentResNetSE,
    X_f16: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    """Extract (N, emb_dim) float32 embeddings from a frozen EdgeStudentResNetSE."""
    student.eval()
    use_amp = device.type == "cuda"
    outs: List[np.ndarray] = []
    with torch.no_grad():
        for s in range(0, len(X_f16), batch_size):
            bx = torch.from_numpy(X_f16[s : s + batch_size].astype(np.float32)).to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outs.append(student.extract_embedding(bx).float().cpu().numpy())
    if not outs:
        return np.zeros((0, student.emb_dim), dtype=np.float32)
    return np.concatenate(outs, axis=0).astype(np.float32)


def _quantize_sym_int8(arr: np.ndarray) -> Tuple[np.ndarray, float]:
    max_abs = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    scale = max_abs / 127.0 if max_abs > 1e-8 else 1.0
    q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    return q, float(scale)


def _predict_head_logits(head: EmbeddingMultiLabelHead, E: np.ndarray, device: torch.device) -> np.ndarray:
    head.eval()
    with torch.no_grad():
        return head(torch.from_numpy(E.astype(np.float32)).to(device)).float().cpu().numpy()


def _predict_deq_int8_head_logits(head: EmbeddingMultiLabelHead, E: np.ndarray, device: torch.device) -> Tuple[np.ndarray, float]:
    deq = copy.deepcopy(head).cpu().eval()
    raw_bytes = 0
    for layer in (deq.fc1, deq.fc2):
        w = layer.weight.detach().numpy()
        q, scale = _quantize_sym_int8(w)
        layer.weight.data.copy_(torch.from_numpy(q.astype(np.float32) * scale))
        raw_bytes += int(q.nbytes + layer.bias.detach().numpy().astype(np.float32).nbytes)
    deq = deq.to(device)
    with torch.no_grad():
        logits = deq(torch.from_numpy(E.astype(np.float32)).to(device)).float().cpu().numpy()
    fp32_l = _predict_head_logits(head.to(device), E, device)
    max_diff = float(np.max(np.abs(fp32_l - logits))) if len(E) > 0 else 0.0
    return logits, max_diff


def export_mlp_head_int8_c99(
    head: EmbeddingMultiLabelHead,
    out_header: Union[str, Path],
    symbol_prefix: str,
    class_names: Sequence[str],
    thresholds: Sequence[float],
    sample_embeddings: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Export EmbeddingMultiLabelHead with symmetric INT8 Linear weights as a C99 header."""
    path = Path(out_header)
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in head.state_dict().items()}

    ln_w = sd["norm.weight"]
    ln_b = sd["norm.bias"]
    q1, s1 = _quantize_sym_int8(sd["fc1.weight"])
    b1 = sd["fc1.bias"]
    q2, s2 = _quantize_sym_int8(sd["fc2.weight"])
    b2 = sd["fc2.bias"]

    raw_bytes = int(ln_w.nbytes + ln_b.nbytes + q1.nbytes + b1.nbytes + q2.nbytes + b2.nbytes)

    max_diff = 0.0
    if sample_embeddings is not None and len(sample_embeddings) > 0:
        _, max_diff = _predict_deq_int8_head_logits(head, sample_embeddings[:128], torch.device("cpu"))

    def _fmt_f(arr: np.ndarray) -> str:
        return ", ".join(f"{float(v):.6f}f" for v in arr.reshape(-1))

    def _fmt_i8(arr: np.ndarray) -> str:
        return ", ".join(str(int(v)) for v in arr.reshape(-1))

    guard = f"{symbol_prefix.upper()}_H"
    e_dim = head.emb_dim
    h_dim = head.hidden_dim
    n_out = head.num_outputs

    lines = [
        f"/* Auto-generated INT8 multi-task head by Ischa v4 ({symbol_prefix}) */",
        f"#ifndef {guard}",
        f"#define {guard}",
        "#include <stdint.h>",
        "#include <math.h>",
        "",
        f"#define {symbol_prefix.upper()}_EMB_DIM {e_dim}",
        f"#define {symbol_prefix.upper()}_HIDDEN_DIM {h_dim}",
        f"#define {symbol_prefix.upper()}_NUM_OUT {n_out}",
        f"/* Outputs: {', '.join(class_names)} */",
        f"static const float {symbol_prefix}_thresholds[{n_out}] = {{{_fmt_f(np.asarray(thresholds, dtype=np.float32))}}};",
        f"static const float {symbol_prefix}_ln_w[{e_dim}] = {{{_fmt_f(ln_w)}}};",
        f"static const float {symbol_prefix}_ln_b[{e_dim}] = {{{_fmt_f(ln_b)}}};",
        f"static const float {symbol_prefix}_fc1_scale = {s1:.8f}f;",
        f"static const int8_t {symbol_prefix}_fc1_w[{h_dim * e_dim}] = {{{_fmt_i8(q1)}}};",
        f"static const float {symbol_prefix}_fc1_b[{h_dim}] = {{{_fmt_f(b1)}}};",
        f"static const float {symbol_prefix}_fc2_scale = {s2:.8f}f;",
        f"static const int8_t {symbol_prefix}_fc2_w[{n_out * h_dim}] = {{{_fmt_i8(q2)}}};",
        f"static const float {symbol_prefix}_fc2_b[{n_out}] = {{{_fmt_f(b2)}}};",
        "",
        f"static inline void {symbol_prefix}_predict(const float emb[{e_dim}], float out_probs[{n_out}]) {{",
        f"    float mean = 0.0f, var = 0.0f;",
        f"    for (int i = 0; i < {e_dim}; ++i) mean += emb[i];",
        f"    mean /= (float){e_dim};",
        f"    for (int i = 0; i < {e_dim}; ++i) {{ float d = emb[i] - mean; var += d * d; }}",
        f"    float inv_std = 1.0f / sqrtf(var / (float){e_dim} + 1e-5f);",
        f"    float norm_x[{e_dim}];",
        f"    for (int i = 0; i < {e_dim}; ++i) norm_x[i] = (emb[i] - mean) * inv_std * {symbol_prefix}_ln_w[i] + {symbol_prefix}_ln_b[i];",
        f"    float hid[{h_dim}];",
        f"    for (int j = 0; j < {h_dim}; ++j) {{",
        f"        float acc = 0.0f;",
        f"        const int row = j * {e_dim};",
        f"        for (int i = 0; i < {e_dim}; ++i) acc += (float){symbol_prefix}_fc1_w[row + i] * norm_x[i];",
        f"        float v = acc * {symbol_prefix}_fc1_scale + {symbol_prefix}_fc1_b[j];",
        f"        hid[j] = v > 0.0f ? v : 0.0f;",
        f"    }}",
        f"    for (int k = 0; k < {n_out}; ++k) {{",
        f"        float acc = 0.0f;",
        f"        const int row = k * {h_dim};",
        f"        for (int j = 0; j < {h_dim}; ++j) acc += (float){symbol_prefix}_fc2_w[row + j] * hid[j];",
        f"        float z = acc * {symbol_prefix}_fc2_scale + {symbol_prefix}_fc2_b[k];",
        f"        out_probs[k] = z > 30.0f ? 1.0f : (z < -30.0f ? 0.0f : 1.0f / (1.0f + expf(-z)));",
        f"    }}",
        f"}}",
        "",
        f"#endif /* {guard} */",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "header_path": str(path),
        "raw_weight_kb": round(raw_bytes / 1024.0, 2),
        "header_kb": round(path.stat().st_size / 1024.0, 2),
        "max_logit_diff": round(max_diff, 6),
        "class_names": list(class_names),
        "thresholds": [round(float(t), 4) for t in thresholds],
    }


def _safe_auc(y: np.ndarray, p: np.ndarray) -> Optional[float]:
    yb = (np.asarray(y) > 0.5).astype(np.int64)
    if len(np.unique(yb)) < 2:
        return None
    return float(roc_auc_score(yb, p))


def _find_youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    yb = (np.asarray(y) > 0.5).astype(np.int64)
    if len(np.unique(yb)) < 2:
        return 0.50
    best_thr, best_j = 0.50, -2.0
    pos = max(1, int(np.sum(yb == 1)))
    neg = max(1, int(np.sum(yb == 0)))
    for thr in np.linspace(0.10, 0.90, 81):
        pred = p >= thr
        sens = float(np.sum(pred & (yb == 1))) / pos
        spec = float(np.sum((~pred) & (yb == 0))) / neg
        if (sens + spec - 1.0) > best_j:
            best_j = sens + spec - 1.0
            best_thr = float(thr)
    return round(best_thr, 4)


def _train_multilabel_head(
    E_tr: np.ndarray,
    Y_tr: np.ndarray,
    E_va: np.ndarray,
    Y_va: np.ndarray,
    device: torch.device,
    hidden_dim: int = 64,
    epochs: int = 25,
    lr: float = 1.5e-3,
    batch_size: int = 128,
    seed: int = 42,
    macro_cols: Optional[Sequence[int]] = None,
) -> EmbeddingMultiLabelHead:
    set_seed(seed)
    n_out = int(Y_tr.shape[1])
    head = EmbeddingMultiLabelHead(E_tr.shape[1], n_out, hidden_dim=hidden_dim, dropout=0.25).to(device)
    pos_counts = np.maximum(1.0, np.sum(Y_tr > 0.5, axis=0))
    neg_counts = np.maximum(1.0, len(Y_tr) - pos_counts)
    pos_w = np.clip(neg_counts / pos_counts, 1.0, 12.0).astype(np.float32)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.from_numpy(pos_w).to(device))
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=2e-3)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(E_tr.astype(np.float32)), torch.from_numpy(Y_tr.astype(np.float32))),
        batch_size=batch_size,
        shuffle=True,
    )

    cols = list(macro_cols) if macro_cols is not None else list(range(n_out))
    best_score = -1.0
    best_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    for _ in range(epochs):
        head.train()
        for be, by in loader:
            be, by = be.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(head(be), by)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            vp = torch.sigmoid(head(torch.from_numpy(E_va.astype(np.float32)).to(device))).cpu().numpy()
        aucs = [a for c in cols if (a := _safe_auc(Y_va[:, c], vp[:, c])) is not None]
        score = float(np.mean(aucs)) if aucs else 0.0
        if score >= best_score:
            best_score = score
            best_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    head.load_state_dict(best_sd)
    head.eval()
    return head


def build_culprit_artery_targets(df: pd.DataFrame) -> np.ndarray:
    """Map ACS/OMI `culprit_vessel` + `vf_vt` columns -> (N, 4) float32 [LAD, LCx, RCA, VF_VT]."""
    n = len(df)
    Y = np.zeros((n, len(CULPRIT_CLASSES)), dtype=np.float32)
    vessels = df["culprit_vessel"].fillna("").astype(str).tolist() if "culprit_vessel" in df.columns else [""] * n
    vf_vt = pd.to_numeric(df["vf_vt"], errors="coerce").fillna(0).to_numpy() if "vf_vt" in df.columns else np.zeros(n)

    for i, raw_v in enumerate(vessels):
        toks = {t.strip().upper() for t in raw_v.replace(",", "+").replace("/", "+").replace(" ", "+").split("+") if t.strip()}
        if toks & _LAD_TOKENS:
            Y[i, 0] = 1.0
        if toks & _LCX_TOKENS:
            Y[i, 1] = 1.0
        if toks & _RCA_TOKENS:
            Y[i, 2] = 1.0
        if vf_vt[i] > 0:
            Y[i, 3] = 1.0
    return Y


def train_and_eval_culprit_artery_head(
    student: EdgeStudentResNetSE,
    X_acs_tr: np.ndarray,
    acs_tr_df: pd.DataFrame,
    X_acs_va: np.ndarray,
    acs_va_df: pd.DataFrame,
    X_acs_te: np.ndarray,
    acs_te_df: pd.DataFrame,
    device: torch.device,
    export_dir: Path,
    models_dir: Path,
    epochs: int = 25,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train Culprit Coronary Artery (LAD/LCx/RCA) + VF_VT head on ACS/OMI."""
    Y_tr = build_culprit_artery_targets(acs_tr_df)
    Y_va = build_culprit_artery_targets(acs_va_df)
    Y_te = build_culprit_artery_targets(acs_te_df)

    E_tr = extract_student_embeddings(student, X_acs_tr, device)
    E_va = extract_student_embeddings(student, X_acs_va, device)
    E_te = extract_student_embeddings(student, X_acs_te, device)

    head = _train_multilabel_head(
        E_tr, Y_tr, E_va, Y_va, device=device, hidden_dim=64, epochs=epochs, seed=seed, macro_cols=(0, 1, 2)
    )
    ckpt_path = models_dir / "culprit_artery_head_v4_best.pt"
    torch.save({"class_names": CULPRIT_CLASSES, "model_state_dict": head.state_dict()}, ckpt_path)

    va_p = 1.0 / (1.0 + np.exp(-_predict_head_logits(head, E_va, device)))
    te_p_fp32 = 1.0 / (1.0 + np.exp(-_predict_head_logits(head, E_te, device)))
    te_l_i8, max_diff = _predict_deq_int8_head_logits(head, E_te, device)
    te_p_i8 = 1.0 / (1.0 + np.exp(-te_l_i8))

    thresholds = [_find_youden_threshold(Y_va[:, i], va_p[:, i]) for i in range(len(CULPRIT_CLASSES))]
    export_info = export_mlp_head_int8_c99(
        head, export_dir / "ischa_culprit_artery_v4_int8.h",
        symbol_prefix="ischa_culprit_v4", class_names=CULPRIT_CLASSES,
        thresholds=thresholds, sample_embeddings=E_te,
    )

    per_class: Dict[str, Any] = {}
    artery_aucs: List[float] = []
    for i, cname in enumerate(CULPRIT_CLASSES):
        pos_te = int(np.sum(Y_te[:, i] > 0.5))
        auc_fp32 = _safe_auc(Y_te[:, i], te_p_fp32[:, i])
        auc_i8 = _safe_auc(Y_te[:, i], te_p_i8[:, i])
        if i < 3 and auc_i8 is not None:
            artery_aucs.append(auc_i8)
        thr = thresholds[i]
        yb = (Y_te[:, i] > 0.5).astype(np.int64)
        pred = te_p_i8[:, i] >= thr
        sens = round(float(np.mean(pred[yb == 1])), 4) if np.any(yb == 1) else None
        spec = round(float(np.mean(~pred[yb == 0])), 4) if np.any(yb == 0) else None
        entry: Dict[str, Any] = {
            "n_pos_test": pos_te,
            "threshold": thr,
            "auroc_fp32": round(auc_fp32, 4) if auc_fp32 is not None else None,
            "auroc_int8": round(auc_i8, 4) if auc_i8 is not None else None,
            "sens": sens,
            "spec": spec,
        }
        if cname == "VF_VT" and pos_te < 5:
            entry["note"] = "Too few VF/VT events in held-out split (<5) for stable AUROC."
        per_class[cname] = entry

    # MI-Positive Single-Culprit Top-1 Localization Accuracy
    y_mi = acs_te_df["target"].to_numpy(dtype=np.int64) if "target" in acs_te_df.columns else np.ones(len(acs_te_df), dtype=np.int64)
    art_sum = np.sum(Y_te[:, :3], axis=1)
    single_mask = (y_mi == 1) & (art_sum == 1)
    mi_loc: Dict[str, Any] = {"n_single_culprit_mi": int(np.sum(single_mask))}
    if int(np.sum(single_mask)) > 0:
        gt_cls = np.argmax(Y_te[single_mask, :3], axis=1)
        pred_cls = np.argmax(te_p_i8[single_mask, :3], axis=1)
        mi_loc["top1_accuracy"] = round(float(np.mean(gt_cls == pred_cls)), 4)
        for ci, cname in enumerate(("LAD", "LCx", "RCA")):
            cm = gt_cls == ci
            if np.any(cm):
                mi_loc[f"{cname}_recall"] = round(float(np.mean(pred_cls[cm] == ci)), 4)
                mi_loc[f"{cname}_n"] = int(np.sum(cm))

    return {
        "checkpoint_path": str(ckpt_path),
        "int8_export": export_info,
        "max_logit_diff": round(max_diff, 6),
        "macro_artery_auroc_int8": round(float(np.mean(artery_aucs)), 4) if artery_aucs else None,
        "per_class": per_class,
        "mi_positive_localization": mi_loc,
        "te_probs_int8": te_p_i8,
    }


def build_arrhythmia_targets(df: pd.DataFrame, min_confidence: float = 50.0) -> np.ndarray:
    """Map PTB-XL `scp_codes` -> (N, 4) float32 [AFIB_AFLT, TACHY, BRADY, CONDUCTION].

    NOTE: PTB-XL stores rhythm codes (AFIB/AFLT/STACH/SVTAC/PSVT/SBRAD) with
    confidence = 0.0 (binary presence), whereas diagnostic conduction codes carry
    confidence >= 50.0.
    """
    n = len(df)
    Y = np.zeros((n, len(ARRHYTHMIA_CLASSES)), dtype=np.float32)
    if "scp_codes" not in df.columns:
        return Y
    for i, scps in enumerate(df["scp_codes"].tolist()):
        if not isinstance(scps, dict):
            continue
        present = {str(k).strip().upper() for k in scps.keys()}
        active_diag = {str(k).strip().upper() for k, conf in scps.items() if float(conf) >= min_confidence}
        if present & _AFIB_CODES:
            Y[i, 0] = 1.0
        if present & _TACHY_CODES:
            Y[i, 1] = 1.0
        if present & _BRADY_CODES:
            Y[i, 2] = 1.0
        if active_diag & _CONDUCTION_CODES:
            Y[i, 3] = 1.0
    return Y


def train_and_eval_arrhythmia_head(
    student: EdgeStudentResNetSE,
    X_ptb_tr: np.ndarray,
    tr_ptb_df: pd.DataFrame,
    X_ptb_va: np.ndarray,
    va_ptb_df: pd.DataFrame,
    X_ptb_te: np.ndarray,
    te_ptb_df: pd.DataFrame,
    device: torch.device,
    export_dir: Path,
    models_dir: Path,
    epochs: int = 25,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train Arrhythmia Co-Screening head (AFib/AFlutter, Tachy, Brady, Conduction) on PTB-XL."""
    Y_tr = build_arrhythmia_targets(tr_ptb_df)
    Y_va = build_arrhythmia_targets(va_ptb_df)
    Y_te = build_arrhythmia_targets(te_ptb_df)

    E_tr = extract_student_embeddings(student, X_ptb_tr, device)
    E_va = extract_student_embeddings(student, X_ptb_va, device)
    E_te = extract_student_embeddings(student, X_ptb_te, device)

    head = _train_multilabel_head(
        E_tr, Y_tr, E_va, Y_va, device=device, hidden_dim=64, epochs=epochs, seed=seed + 17
    )
    ckpt_path = models_dir / "arrhythmia_coscreen_head_v4_best.pt"
    torch.save({"class_names": ARRHYTHMIA_CLASSES, "model_state_dict": head.state_dict()}, ckpt_path)

    va_p = 1.0 / (1.0 + np.exp(-_predict_head_logits(head, E_va, device)))
    te_p_fp32 = 1.0 / (1.0 + np.exp(-_predict_head_logits(head, E_te, device)))
    te_l_i8, max_diff = _predict_deq_int8_head_logits(head, E_te, device)
    te_p_i8 = 1.0 / (1.0 + np.exp(-te_l_i8))

    thresholds = [_find_youden_threshold(Y_va[:, i], va_p[:, i]) for i in range(len(ARRHYTHMIA_CLASSES))]
    export_info = export_mlp_head_int8_c99(
        head, export_dir / "ischa_arrhythmia_coscreen_v4_int8.h",
        symbol_prefix="ischa_arrhythmia_v4", class_names=ARRHYTHMIA_CLASSES,
        thresholds=thresholds, sample_embeddings=E_te,
    )

    per_class: Dict[str, Any] = {}
    aucs: List[float] = []
    for i, cname in enumerate(ARRHYTHMIA_CLASSES):
        pos_te = int(np.sum(Y_te[:, i] > 0.5))
        auc_fp32 = _safe_auc(Y_te[:, i], te_p_fp32[:, i])
        auc_i8 = _safe_auc(Y_te[:, i], te_p_i8[:, i])
        if auc_i8 is not None:
            aucs.append(auc_i8)
        thr = thresholds[i]
        yb = (Y_te[:, i] > 0.5).astype(np.int64)
        pred = te_p_i8[:, i] >= thr
        sens = round(float(np.mean(pred[yb == 1])), 4) if np.any(yb == 1) else None
        spec = round(float(np.mean(~pred[yb == 0])), 4) if np.any(yb == 0) else None
        per_class[cname] = {
            "n_pos_test": pos_te,
            "threshold": thr,
            "auroc_fp32": round(auc_fp32, 4) if auc_fp32 is not None else None,
            "auroc_int8": round(auc_i8, 4) if auc_i8 is not None else None,
            "sens": sens,
            "spec": spec,
        }

    return {
        "checkpoint_path": str(ckpt_path),
        "int8_export": export_info,
        "max_logit_diff": round(max_diff, 6),
        "macro_auroc_int8": round(float(np.mean(aucs)), 4) if aucs else None,
        "per_class": per_class,
        "te_probs_int8": te_p_i8,
    }
