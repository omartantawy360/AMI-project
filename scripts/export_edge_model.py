"""Export Edge-Ready TorchScript & INT8 Quantized Weights for ESP32-S3 / Mobile Deployment."""

import json
from pathlib import Path
import numpy as np
import torch

from ami_detection.train_cnn import ECG1DCNN
from ami_detection.utils import ensure_dir


def export_model(ckpt_path: str, in_channels: int, prefix: str) -> dict:
    dev = torch.device("cpu")
    model = ECG1DCNN(in_channels=in_channels, seq_len=1000, base_channels=32).to(dev)
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    dummy = torch.randn(1, in_channels, 1000)
    traced = torch.jit.trace(model, dummy)
    ts_path = ensure_dir("models") / f"{prefix}_torchscript.pt"
    traced.save(str(ts_path))

    # Symmetric per-tensor INT8 quantization export for ESP32-S3 TFLite-Micro / C array
    quantized_arrays = {}
    total_int8_bytes = 0
    for name, param in model.state_dict().items():
        arr = param.detach().cpu().numpy()
        if arr.dtype in (np.float32, np.float64) and arr.ndim >= 2:
            max_abs = float(np.max(np.abs(arr))) + 1e-8
            scale = max_abs / 127.0
            q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
            quantized_arrays[f"{name}__q"] = q
            quantized_arrays[f"{name}__scale"] = np.array([scale], dtype=np.float32)
            total_int8_bytes += q.nbytes + 4
        else:
            quantized_arrays[name] = arr.astype(np.float32)
            total_int8_bytes += arr.astype(np.float32).nbytes

    npz_path = ensure_dir("models") / f"{prefix}_int8_weights.npz"
    np.savez_compressed(npz_path, **quantized_arrays)

    # Verify numerical parity between PyTorch and TorchScript
    with torch.no_grad():
        out_pt = float(torch.sigmoid(model(dummy)).item())
        out_ts = float(torch.sigmoid(traced(dummy)).item())

    return {
        "prefix": prefix,
        "in_channels": in_channels,
        "torchscript_path": str(ts_path),
        "int8_weights_path": str(npz_path),
        "int8_uncompressed_kb": round(total_int8_bytes / 1024.0, 2),
        "npz_compressed_kb": round(npz_path.stat().st_size / 1024.0, 2),
        "parity_diff": abs(out_pt - out_ts),
    }


def main():
    print("=" * 70)
    print("  EDGE MODEL EXPORT (TORCHSCRIPT + INT8 QUANTIZED WEIGHTS)")
    print("=" * 70)
    res1 = export_model("models/wearable_lead_I_best.pt", 1, "wearable_lead_I")
    res3 = export_model("models/wearable_reduced_3lead_best.pt", 3, "wearable_3lead")
    manifest = {"lead_I": res1, "reduced_3lead": res3}
    with open("models/esp32_edge_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))
    print("\n[+] Edge manifest saved to models/esp32_edge_manifest.json")


if __name__ == "__main__":
    main()
