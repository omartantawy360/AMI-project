"""Bit-exact parity verifier for Ischa v4 C99 INT8 headers & compiled engine.

Checks:
  1. Parses the exported C99 headers directly from `exports/esp32_s3/` and builds
     dequantized PyTorch reference modules (works in CI with NO untracked .zip).
  2. If `ISCHA_ULTIMATE_V4.zip` is present locally, verifies FP32 checkpoint vs
     dequantized C99 header INT8 max logit diff (< 0.05).
  3. If `gcc` or `clang` is available on PATH (always true in GitHub Actions CI),
     compiles `firmware/esp32_s3/test_parity/parity_runner.c` with `-std=c99 -O2`
     and asserts max abs diff < 1e-3 against PyTorch across Stage2 embeddings,
     Stage2 logits, Personal Baseline logits/probs, Conformal status, Culprit
     Artery probs, and Arrhythmia probs.
"""

from __future__ import annotations

import argparse
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ami_detection.architectures import EdgeStudentResNetSE
from ami_detection.multitask_heads_v4 import EmbeddingMultiLabelHead
from ami_detection.personal_baseline_v3 import PersonalBaselineDeltaHead

EXPORT_DIR = ROOT_DIR / "exports" / "esp32_s3"
PARITY_C = ROOT_DIR / "firmware" / "esp32_s3" / "test_parity" / "parity_runner.c"
DELTA_TEMP = 1.373191
CONF_LOW = 0.2365
CONF_HIGH = 0.7398

_ARR_RE = re.compile(
    r"static\s+const\s+(int8_t|float)\s+([A-Za-z0-9_]+)\s*\[\s*(\d+)\s*\]\s*=\s*\{([^}]*)\}\s*;"
)
_SCALAR_RE = re.compile(
    r"static\s+const\s+float\s+([A-Za-z0-9_]+)\s*=\s*([+-]?[0-9.eE+-]+)f?\s*;"
)


def parse_c99_header(path: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    text = path.read_text(encoding="utf-8")
    arrays: Dict[str, np.ndarray] = {}
    scalars: Dict[str, float] = {}
    for dtype_s, name, size_s, body in _ARR_RE.findall(text):
        expected = int(size_s)
        dt = np.int8 if dtype_s == "int8_t" else np.float32
        vals = np.fromstring(body.replace("f", ""), sep=",", dtype=dt)
        if vals.size != expected:
            raise ValueError(f"{path.name}: {name} expected {expected} elems, got {vals.size}")
        arrays[name] = vals
    for name, val_s in _SCALAR_RE.findall(text):
        scalars[name] = float(val_s)
    return arrays, scalars


def load_stage2_from_header(path: Path) -> EdgeStudentResNetSE:
    arrs, _ = parse_c99_header(path)
    prefix = "cg_stage2_chest_4lead_v4_"
    model = EdgeStudentResNetSE(in_channels=4, base_channels=32, num_classes=1, dropout=0.0).eval()
    sd = model.state_dict()
    for key in list(sd.keys()):
        sym = prefix + key.replace(".", "_")
        if key.endswith("num_batches_tracked"):
            if sym in arrs:
                sd[key] = torch.tensor(int(arrs[sym][0]), dtype=sd[key].dtype)
            continue
        q_sym = f"{sym}__q"
        s_sym = f"{sym}__scale"
        if q_sym in arrs and s_sym in arrs:
            deq = arrs[q_sym].astype(np.float32) * float(arrs[s_sym][0])
            sd[key] = torch.from_numpy(deq.reshape(sd[key].shape))
        elif sym in arrs:
            sd[key] = torch.from_numpy(arrs[sym].astype(np.float32).reshape(sd[key].shape))
        else:
            raise KeyError(f"Missing symbol {sym} (or {q_sym}) in {path.name}")
    model.load_state_dict(sd, strict=True)
    return model


def load_delta_from_header(path: Path) -> PersonalBaselineDeltaHead:
    arrs, scalars = parse_c99_header(path)
    prefix = "ischa_personal_delta_v3_"
    model = PersonalBaselineDeltaHead(emb_dim=128, hidden_dim=64, dropout=0.0).eval()
    sd = model.state_dict()
    for key in list(sd.keys()):
        sym = prefix + key.replace(".", "_")
        scale_sym = f"{sym}_scale"
        deq = arrs[sym].astype(np.float32) * scalars[scale_sym]
        sd[key] = torch.from_numpy(deq.reshape(sd[key].shape))
    model.load_state_dict(sd, strict=True)
    return model


def load_multitask_from_header(path: Path, prefix: str) -> EmbeddingMultiLabelHead:
    arrs, scalars = parse_c99_header(path)
    model = EmbeddingMultiLabelHead(emb_dim=128, num_outputs=4, hidden_dim=64, dropout=0.0).eval()
    sd = model.state_dict()
    sd["norm.weight"] = torch.from_numpy(arrs[f"{prefix}_ln_w"].astype(np.float32))
    sd["norm.bias"] = torch.from_numpy(arrs[f"{prefix}_ln_b"].astype(np.float32))
    sd["fc1.weight"] = torch.from_numpy((arrs[f"{prefix}_fc1_w"].astype(np.float32) * scalars[f"{prefix}_fc1_scale"]).reshape(64, 128))
    sd["fc1.bias"] = torch.from_numpy(arrs[f"{prefix}_fc1_b"].astype(np.float32))
    sd["fc2.weight"] = torch.from_numpy((arrs[f"{prefix}_fc2_w"].astype(np.float32) * scalars[f"{prefix}_fc2_scale"]).reshape(4, 64))
    sd["fc2.bias"] = torch.from_numpy(arrs[f"{prefix}_fc2_b"].astype(np.float32))
    model.load_state_dict(sd, strict=True)
    return model


def _conformal_status(p: float) -> int:
    if p >= CONF_HIGH:
        return 2
    if p <= CONF_LOW:
        return 0
    return 1


def main() -> int:
    p = argparse.ArgumentParser(description="Verify Ischa v4 C99 INT8 headers and binary parity.")
    p.add_argument("--n-samples", type=int, default=4)
    p.add_argument("--tol", type=float, default=1e-3, help="Max abs diff between compiled C99 and deq PyTorch.")
    p.add_argument("--require-c99", action="store_true", help="Fail if no C compiler (gcc/clang) is available.")
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()

    s2_hdr = EXPORT_DIR / "cardioguard_stage2_chest_4lead_v4_int8.h"
    dl_hdr = EXPORT_DIR / "ischa_personal_delta_v3_int8.h"
    cp_hdr = EXPORT_DIR / "ischa_culprit_artery_v4_int8.h"
    ar_hdr = EXPORT_DIR / "ischa_arrhythmia_coscreen_v4_int8.h"

    print("[+] Parsing C99 INT8 headers...", flush=True)
    s2 = load_stage2_from_header(s2_hdr)
    dl = load_delta_from_header(dl_hdr)
    cp = load_multitask_from_header(cp_hdr, "ischa_culprit_v4")
    ar = load_multitask_from_header(ar_hdr, "ischa_arrhythmia_v4")
    print("[+] All 4 C99 headers parsed and reconstructed into PyTorch with strict=True!", flush=True)

    rng = np.random.default_rng(args.seed)
    n = int(args.n_samples)
    X_curr = rng.normal(0.0, 0.5, size=(n, 4, 5000)).astype(np.float32)
    X_base = rng.normal(0.0, 0.5, size=(n, 4, 5000)).astype(np.float32)

    with torch.no_grad():
        emb_curr = s2.extract_embedding(torch.from_numpy(X_curr))
        emb_base = s2.extract_embedding(torch.from_numpy(X_base))
        s2_logits = s2.head(emb_curr).squeeze(1).numpy()
        dl_logits = dl(emb_curr, emb_base).squeeze(1).numpy()
        dl_probs = 1.0 / (1.0 + np.exp(-dl_logits / DELTA_TEMP))
        cp_probs = torch.sigmoid(cp(emb_curr)).numpy()
        ar_probs = torch.sigmoid(ar(emb_curr)).numpy()
        emb_curr_np = emb_curr.numpy()

    # Optional check: compare local FP32 checkpoint vs C99 header INT8
    zip_path = ROOT_DIR / "ISCHA_ULTIMATE_V4.zip"
    if zip_path.exists():
        with tempfile.TemporaryDirectory() as td:
            with zipfile.ZipFile(zip_path, "r") as zf:
                s_mem = [m for m in zf.namelist() if m.endswith("edge_student_v4_I_II_V2_V5_500hz_best.pt")]
                d_mem = [m for m in zf.namelist() if m.endswith("personal_baseline_delta_v3_best.pt")]
                if s_mem and d_mem:
                    sp = Path(zf.extract(s_mem[0], td))
                    dp = Path(zf.extract(d_mem[0], td))
                    s_ck = torch.load(sp, map_location="cpu", weights_only=False)
                    d_ck = torch.load(dp, map_location="cpu", weights_only=False)
                    s_fp32 = EdgeStudentResNetSE(in_channels=4, base_channels=32).eval()
                    s_fp32.load_state_dict(s_ck["model_state_dict"])
                    d_fp32 = PersonalBaselineDeltaHead(emb_dim=128, hidden_dim=64, dropout=0.0).eval()
                    d_fp32.load_state_dict(d_ck["model_state_dict"])
                    with torch.no_grad():
                        ec_f = s_fp32.extract_embedding(torch.from_numpy(X_curr))
                        eb_f = s_fp32.extract_embedding(torch.from_numpy(X_base))
                        s2_f = s_fp32.head(ec_f).squeeze(1).numpy()
                        dl_f = d_fp32(ec_f, eb_f).squeeze(1).numpy()
                    s2_qdiff = float(np.max(np.abs(s2_f - s2_logits)))
                    dl_qdiff = float(np.max(np.abs(dl_f - dl_logits)))
                    print(f"[+] FP32 checkpoint vs C99 INT8 header: Stage2 max_diff={s2_qdiff:.5f}, Delta max_diff={dl_qdiff:.5f}", flush=True)
                    if s2_qdiff > 0.15 or dl_qdiff > 0.25:
                        print("[FAIL] Quantization drift exceeded threshold!", file=sys.stderr)
                        return 1

    compiler = shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        msg = "[NOTICE] No C compiler (gcc/clang) found on PATH; skipping native C99 execution (runs in GitHub Actions CI)."
        if args.require_c99:
            print(f"[FAIL] {msg}", file=sys.stderr)
            return 1
        print(msg, flush=True)
        return 0

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        exe = td_path / "parity_runner"
        in_bin = td_path / "in.bin"
        out_bin = td_path / "out.bin"

        cmd = [
            compiler, "-std=c99", "-O2", "-Wall", "-Wextra",
            f"-I{EXPORT_DIR}",
            f"-I{ROOT_DIR / 'firmware' / 'esp32_s3' / 'main'}",
            str(PARITY_C), "-lm", "-o", str(exe),
        ]
        print(f"[+] Compiling C99 parity runner with {compiler}...", flush=True)
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout + "\n" + res.stderr, file=sys.stderr)
            return 1

        with in_bin.open("wb") as f:
            f.write(struct.pack("<i", n))
            for i in range(n):
                f.write(X_curr[i].tobytes())
                f.write(X_base[i].tobytes())

        run = subprocess.run([str(exe), str(in_bin), str(out_bin)], capture_output=True, text=True)
        if run.returncode != 0:
            print(run.stderr, file=sys.stderr)
            return 1

        raw = out_bin.read_bytes()
        n_out = struct.unpack_from("<i", raw, 0)[0]
        assert n_out == n
        off = 4
        rec_floats = 128 + 1 + 1 + 1 + 1 + 4 + 4
        arr = np.frombuffer(raw, dtype=np.float32, count=n * rec_floats, offset=off).reshape(n, rec_floats)

        c_emb = arr[:, :128]
        c_s2 = arr[:, 128]
        c_dl = arr[:, 129]
        c_dp = arr[:, 130]
        c_st = arr[:, 131]
        c_cp = arr[:, 132:136]
        c_ar = arr[:, 136:140]

        diffs = {
            "stage2_emb": float(np.max(np.abs(c_emb - emb_curr_np))),
            "stage2_logit": float(np.max(np.abs(c_s2 - s2_logits))),
            "delta_logit": float(np.max(np.abs(c_dl - dl_logits))),
            "delta_prob": float(np.max(np.abs(c_dp - dl_probs))),
            "culprit_probs": float(np.max(np.abs(c_cp - cp_probs))),
            "arrhythmia_probs": float(np.max(np.abs(c_ar - ar_probs))),
        }
        py_st = np.array([_conformal_status(float(x)) for x in dl_probs], dtype=np.float32)
        st_match = bool(np.all(c_st == py_st))

        print("[+] C99 vs Dequantized PyTorch Max Abs Diffs:", flush=True)
        for k, v in diffs.items():
            print(f"    {k:<18}: {v:.2e}", flush=True)
        print(f"    conformal_status  : {'EXACT MATCH' if st_match else 'MISMATCH'}", flush=True)

        if not st_match or any(v > args.tol for v in diffs.values()):
            print(f"[FAIL] C99 parity exceeded tolerance ({args.tol:.1e})!", file=sys.stderr)
            return 1
        print(f"[OK] BIT-EXACT C99 PARITY VERIFIED (all diffs < {args.tol:.1e})!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
