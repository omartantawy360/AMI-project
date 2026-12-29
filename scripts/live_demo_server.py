"""Interactive Local Live Demo Server for Ischa v4 (Zero PTB-XL / .pt Dependency).

Loads quantized INT8 weights directly from ``exports/esp32_s3/*.h`` via
``IschaV4Pipeline.from_headers()`` and serves:
  - ``GET /``                   : Lightweight interactive HTML sandbox UI
  - ``GET /api/cases``          : List of 5 synthetic demonstration cases
  - ``GET /api/analyze?case=ID``: Full live IschaV4Pipeline output + ER Handoff JSON

Run:
    python scripts/live_demo_server.py
Then open: http://127.0.0.1:8050
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import parse_qs, urlparse

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
for _p in (str(ROOT_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ami_detection.pipeline_v4 import IschaV4Pipeline
from scripts.generate_sandbox_cases_v4 import build_sandbox_cases

PORT = 8050

INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Ischa v4 — Local Live Demo API</title>
<style>
  body { font-family: system-ui, sans-serif; background: #070C1E; color: #F8FAFC; margin: 0; padding: 2rem; }
  h1 { color: #2DD4BF; margin-bottom: 0.25rem; }
  .note { color: #94A3B8; font-size: 0.9rem; margin-bottom: 1.5rem; }
  .btns { display: flex; flex-wrap: wrap; gap: 0.6rem; margin-bottom: 1.5rem; }
  button { background: #0E1733; color: #F8FAFC; border: 1px solid #2DD4BF55; border-radius: 8px; padding: 0.55rem 1rem; cursor: pointer; font-weight: 600; }
  button:hover, button.active { background: #0D9488; border-color: #2DD4BF; }
  pre { background: #050914; border: 1px solid #1E293B; border-radius: 10px; padding: 1rem; overflow: auto; font-size: 0.82rem; color: #99F6E4; max-height: 68vh; }
</style>
</head>
<body>
  <h1>Ischa v4 — Live Pipeline Demo Server</h1>
  <p class="note">Offline inference via quantized C99 INT8 headers. Synthetic demonstration waveforms only (not clinical patient data).</p>
  <div class="btns" id="btns"></div>
  <pre id="out">Select a case above to inspect full IschaV4Pipeline output...</pre>
  <script>
    const btns = document.getElementById('btns');
    const out = document.getElementById('out');
    fetch('/api/cases').then(r => r.json()).then(d => {
      d.cases.forEach((c, i) => {
        const b = document.createElement('button');
        b.textContent = (i + 1) + '. ' + c.title_en;
        b.onclick = () => {
          document.querySelectorAll('button').forEach(x => x.classList.remove('active'));
          b.classList.add('active');
          fetch('/api/analyze?case=' + encodeURIComponent(c.id))
            .then(r => r.json())
            .then(res => { out.textContent = JSON.stringify(res, null, 2); });
        };
        btns.appendChild(b);
      });
    });
  </script>
</body>
</html>
"""


class DemoEngine:
    """Offline v4 demo engine backed by ``IschaV4Pipeline.from_headers()``."""

    def __init__(self) -> None:
        self.pipeline = IschaV4Pipeline.from_headers(device="cpu")
        self._cases: List[Dict[str, Any]] = build_sandbox_cases(self.pipeline)
        self._by_id: Dict[str, Dict[str, Any]] = {c["id"]: c for c in self._cases}

    def list_cases(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": c["id"],
                "title_en": c["title_en"],
                "title_ar": c["title_ar"],
                "description": c["description"],
                "status": c["result"]["status"],
            }
            for c in self._cases
        ]

    def analyze_case(self, case_id: str) -> Dict[str, Any]:
        if case_id not in self._by_id:
            return {"error": f"Unknown case '{case_id}'", "available": list(self._by_id.keys())}
        return self._by_id[case_id]


def make_handler(engine: DemoEngine):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/":
                raw = INDEX_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if parsed.path == "/api/cases":
                self._send_json(200, {"cases": engine.list_cases()})
                return
            if parsed.path == "/api/analyze":
                qs = parse_qs(parsed.query)
                cid = (qs.get("case") or [""])[0]
                payload = engine.analyze_case(cid)
                self._send_json(404 if "error" in payload else 200, payload)
                return
            self._send_json(404, {"error": "Not found"})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            print(f"[demo] {format % args}", flush=True)

    return Handler


def main() -> None:
    engine = DemoEngine()
    server = HTTPServer(("0.0.0.0", PORT), make_handler(engine))
    print(f"[+] Ischa v4 Live Demo Server running on http://127.0.0.1:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[+] Shutting down.", flush=True)
        server.server_close()


if __name__ == "__main__":
    main()
