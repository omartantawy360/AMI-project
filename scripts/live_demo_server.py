"""Interactive Local Live Demo UI for CardioGuard Wearable AMI Detection.

Zero external web dependencies (uses Python built-in http.server + HTML5 SVG).
Run:
    python scripts/live_demo_server.py
Then open: http://127.0.0.1:8050
"""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import time
from urllib.parse import parse_qs, urlparse
import numpy as np
import torch

from ami_detection.config import load_config
from ami_detection.data_loader import get_patient_splits, load_ptbxl_metadata, load_wfdb_signal, map_diagnostic_labels
from ami_detection.preprocessing import preprocess_ecg
from ami_detection.train_cnn import ECG1DCNN


class DemoEngine:
    def __init__(self):
        cfg = load_config("configs/default.yaml")
        self.data_dir = Path(cfg.dataset.raw_dir)
        meta, scp = load_ptbxl_metadata(self.data_dir, sampling_rate=100)
        labeled = map_diagnostic_labels(meta, scp, task=cfg.labeling.task, min_confidence=cfg.labeling.min_confidence)
        _, _, self.test_df = get_patient_splits(labeled)

        self.dev = torch.device("cpu")
        self.m1 = ECG1DCNN(in_channels=1, seq_len=1000, base_channels=32).to(self.dev)
        self.m1.load_state_dict(torch.load("models/wearable_lead_I_best.pt", map_location=self.dev, weights_only=False)["model_state_dict"])
        self.m1.eval()

        self.m3 = ECG1DCNN(in_channels=3, seq_len=1000, base_channels=32).to(self.dev)
        self.m3.load_state_dict(torch.load("models/wearable_reduced_3lead_best.pt", map_location=self.dev, weights_only=False)["model_state_dict"])
        self.m3.eval()

        # Pre-pick 12 diverse Fold-10 records (AMI & Normal) for quick demo selector
        ami_rows = self.test_df[self.test_df["target"] == 1].head(6)
        norm_rows = self.test_df[self.test_df["target"] == 0].head(6)
        self.samples_df = (
            ami_rows.assign(label_text="True AMI")
            ._append(norm_rows.assign(label_text="Normal"))
        )

    def get_sample_list(self):
        return [
            {
                "ecg_id": int(idx),
                "patient_id": int(row["patient_id"]),
                "ground_truth": row["label_text"],
            }
            for idx, row in self.samples_df.iterrows()
        ]

    def analyze_record(self, ecg_id: int) -> dict:
        row = self.test_df.loc[ecg_id]
        raw = load_wfdb_signal(self.data_dir / row["filename_lr"])
        proc, _ = preprocess_ecg(raw, fs=100.0, expected_channels=12, target_samples=1000, apply_bandpass=True, normalize=True)

        x1 = torch.from_numpy(proc[[0], :]).unsqueeze(0).float()
        x3 = torch.from_numpy(proc[[0, 1, 7], :]).unsqueeze(0).float()

        t0 = time.perf_counter()
        with torch.no_grad():
            p1 = float(torch.sigmoid(self.m1(x1)).item())
            p3 = float(torch.sigmoid(self.m3(x3)).item())
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if p1 < 0.20:
            tier = "Wrist Resolved (Green Zone: Low Risk)"
            final_prob = p1
            escalated = False
        elif p1 > 0.65:
            tier = "Wrist Resolved (Red Zone: Immediate AMI Alert)"
            final_prob = p1
            escalated = False
        else:
            tier = "Escalated to 15s Chest Touch (V2 -> 3-Lead Model)"
            final_prob = p3
            escalated = True

        decision = "AMI ALERT (High Risk)" if final_prob >= 0.30 else "NORMAL (Low Risk)"
        return {
            "ecg_id": int(ecg_id),
            "patient_id": int(row["patient_id"]),
            "ground_truth": "AMI" if int(row["target"]) == 1 else "Normal",
            "lead_i_prob": round(p1, 4),
            "three_lead_prob": round(p3, 4),
            "final_prob": round(final_prob, 4),
            "escalated_to_chest": escalated,
            "tier_status": tier,
            "decision": decision,
            "latency_ms": round(latency_ms, 2),
            "lead_i_wave": proc[0, :500].round(3).tolist(),   # First 5s for crisp display
            "lead_v2_wave": proc[7, :500].round(3).tolist(),
        }


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>CardioGuard Live Demo - Wearable AMI Detection</title>
<style>
  body { font-family: 'Segoe UI', Tahoma, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 20px; }
  .container { max-width: 1100px; margin: 0 auto; }
  .header { display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #38bdf8; padding-bottom: 12px; margin-bottom: 18px; }
  .header h1 { margin: 0; font-size: 22px; color: #38bdf8; }
  .controls { display: flex; gap: 12px; align-items: center; background: #1e293b; padding: 14px; border-radius: 8px; margin-bottom: 18px; }
  select, button { padding: 8px 14px; border-radius: 6px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; font-size: 14px; }
  button { background: #0284c7; border: none; font-weight: bold; cursor: pointer; }
  button:hover { background: #0369a1; }
  .grid { display: grid; grid-template-columns: 1fr 1fr 1fr 1fr; gap: 12px; margin-bottom: 18px; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 14px; }
  .card h4 { margin: 0 0 6px 0; font-size: 12px; color: #94a3b8; text-transform: uppercase; }
  .card .val { font-size: 20px; font-weight: bold; }
  .alert-red { color: #f87171; }
  .alert-green { color: #4ade80; }
  .wave-box { background: #020617; border: 1px solid #334155; border-radius: 8px; padding: 12px; margin-bottom: 14px; }
  svg { width: 100%; height: 150px; display: block; }
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div>
      <h1>CardioGuard Band &bull; Live Multi-Tier AMI Screening Demo</h1>
      <div style="font-size:12px; color:#94a3b8;">PTB-XL Held-Out Fold 10 (Zero Leakage) &bull; Zero-Phase DSP (0.5–40 Hz) &bull; Medical Threshold = 0.30</div>
    </div>
    <div style="font-size:12px; background:#064e3b; color:#6ee7b7; padding:5px 12px; border-radius:14px;">Edge Model Ready (589 KB INT8)</div>
  </div>

  <div class="controls">
    <label for="recSelect"><strong>Select Fold-10 Patient Record:</strong></label>
    <select id="recSelect"></select>
    <button onclick="runAnalysis()">Run Multi-Tier AI Scan</button>
    <span id="statusText" style="color:#94a3b8; font-size:13px;"></span>
  </div>

  <div class="grid">
    <div class="card"><h4>Final AI Decision</h4><div class="val" id="decVal">-</div></div>
    <div class="card"><h4>Multi-Tier Routing</h4><div class="val" id="tierVal" style="font-size:14px;">-</div></div>
    <div class="card"><h4>Wrist (Lead I) / 3-Lead Prob</h4><div class="val" id="probVal">-</div></div>
    <div class="card"><h4>Ground Truth &amp; Latency</h4><div class="val" id="gtVal" style="font-size:15px;">-</div></div>
  </div>

  <div class="wave-box">
    <div style="font-size:12px; color:#38bdf8; margin-bottom:4px;"><strong>Lead I (Wrist Sensor) — Zero-Phase Filtered (First 5s @ 100Hz)</strong></div>
    <svg id="svg1" viewBox="0 0 1000 150"></svg>
  </div>
  <div class="wave-box">
    <div style="font-size:12px; color:#fbbf24; margin-bottom:4px;"><strong>Lead V2 (Chest Touch Escalation) — Zero-Phase Filtered (First 5s @ 100Hz)</strong></div>
    <svg id="svg2" viewBox="0 0 1000 150"></svg>
  </div>
</div>

<script>
async function init() {
  const res = await fetch('/api/samples');
  const data = await res.json();
  const sel = document.getElementById('recSelect');
  data.forEach(s => {
    const opt = document.createElement('option');
    opt.value = s.ecg_id;
    opt.textContent = `ECG #${s.ecg_id} (Patient ${s.patient_id}) — [${s.ground_truth}]`;
    sel.appendChild(opt);
  });
  runAnalysis();
}

function drawWave(svgId, arr, color) {
  const svg = document.getElementById(svgId);
  const min = Math.min(...arr), max = Math.max(...arr);
  const span = (max - min) || 1;
  const pts = arr.map((v, i) => {
    const x = (i / (arr.length - 1)) * 1000;
    const y = 135 - ((v - min) / span) * 120;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  svg.innerHTML = `<polyline fill="none" stroke="${color}" stroke-width="2" points="${pts}" />`;
}

async function runAnalysis() {
  const ecgId = document.getElementById('recSelect').value;
  document.getElementById('statusText').textContent = 'Running inference...';
  const res = await fetch(`/api/analyze?ecg_id=${ecgId}`);
  const d = await res.json();
  document.getElementById('statusText').textContent = '';

  const decEl = document.getElementById('decVal');
  decEl.textContent = d.decision;
  decEl.className = 'val ' + (d.decision.includes('ALERT') ? 'alert-red' : 'alert-green');

  document.getElementById('tierVal').textContent = d.tier_status;
  document.getElementById('probVal').textContent = `${(d.lead_i_prob*100).toFixed(1)}% / ${(d.three_lead_prob*100).toFixed(1)}%`;
  document.getElementById('gtVal').textContent = `True: ${d.ground_truth} (${d.latency_ms} ms)`;

  drawWave('svg1', d.lead_i_wave, '#38bdf8');
  drawWave('svg2', d.lead_v2_wave, '#fbbf24');
}

init();
</script>
</body>
</html>
"""


def make_handler(engine: DemoEngine):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(HTML_PAGE.encode("utf-8"))
            elif parsed.path == "/api/samples":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(engine.get_sample_list()).encode("utf-8"))
            elif parsed.path == "/api/analyze":
                qs = parse_qs(parsed.query)
                ecg_id = int(qs.get("ecg_id", [engine.get_sample_list()[0]["ecg_id"]])[0])
                res = engine.analyze_record(ecg_id)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(res).encode("utf-8"))
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format, *args):
            pass

    return Handler


def main():
    print("Initializing CardioGuard Live Demo Engine (loading Fold 10 & AI checkpoints)...")
    engine = DemoEngine()
    server = HTTPServer(("127.0.0.1", 8050), make_handler(engine))
    print("[+] Live Demo UI running at: http://127.0.0.1:8050")
    print("    Press Ctrl+C to stop.")
    server.serve_forever()


if __name__ == "__main__":
    main()
