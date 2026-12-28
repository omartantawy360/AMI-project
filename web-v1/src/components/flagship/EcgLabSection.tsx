export default function EcgLabSection() {
  return (
      <section id="ecglab" className="relative z-10 bg-carbon text-white py-24 sm:py-32 border-t border-white/10">
          <div className="max-w-[1320px] mx-auto px-6 sm:px-10 grid grid-cols-1 lg:grid-cols-12 gap-12 items-start">

            <div className="lg:col-span-5 space-y-6">
              <div>
                <div className="font-mono text-[11px] uppercase tracking-[0.2em] text-vermilion mb-2">04 / LIVE 4-LEAD ECG &amp; SQI GATE LAB</div>
                <h2 className="font-bold text-3xl sm:text-5xl display-track leading-[1.02]">
                  Zero-Phase Fidelity.<br />Offline Safety Gates.
                </h2>
              </div>

              <div className="flex flex-col gap-2.5">
                <button type="button" data-ecg="normal" className="ecg-btn w-full text-left px-5 py-3.5 rounded-2xl bg-mint text-ink font-mono text-xs font-semibold flex items-center justify-between transition-all">
                  <span>Normal Sinus Rhythm</span><span>0.04 SAFE</span>
                </button>
                <button type="button" data-ecg="stemi" className="ecg-btn w-full text-left px-5 py-3.5 rounded-2xl border border-white/15 bg-white/[0.03] text-white/85 hover:border-vermilion font-mono text-xs font-semibold flex items-center justify-between transition-all">
                  <span>Anterior STEMI (V2 ST-Elevation)</span><span>0.96 AMI ALERT</span>
                </button>
                <button type="button" id="btn-sim-motion" className="w-full text-left px-5 py-3.5 rounded-2xl border border-white/15 bg-white/[0.03] text-white/75 hover:border-white/40 font-mono text-xs flex items-center justify-between transition-all">
                  <span>Simulate Motion Noise (IMU Gate)</span><span id="sim-motion-state">OFF</span>
                </button>
              </div>

              <div className="grid grid-cols-2 gap-2.5 font-mono text-[11px] tabular-nums">
                <div className="p-3 rounded-xl bg-white/[0.03] border border-white/10"><div className="text-white/45 text-[10px]">FILTER</div><div className="text-white mt-0.5">0.5–40 Hz Zero-Phase</div></div>
                <div className="p-3 rounded-xl bg-white/[0.03] border border-white/10"><div className="text-white/45 text-[10px]">SQI GATE</div><div className="text-mint mt-0.5">100% Clean Pass</div></div>
                <div className="p-3 rounded-xl bg-white/[0.03] border border-white/10"><div className="text-white/45 text-[10px]">IMU MOTION</div><div className="text-white mt-0.5">std_g ≤ 0.04</div></div>
                <div className="p-3 rounded-xl bg-white/[0.03] border border-white/10"><div className="text-white/45 text-[10px]">CALIBRATION</div><div className="text-white mt-0.5">ECE 0.0156</div></div>
                <div className="p-3 rounded-xl bg-white/[0.03] border border-white/10"><div className="text-white/45 text-[10px]">BASELINE</div><div className="text-mint mt-0.5">Personal Tracker</div></div>
                <div className="p-3 rounded-xl bg-white/[0.03] border border-white/10"><div className="text-white/45 text-[10px]">CONFIRMATION</div><div className="text-white mt-0.5">2-of-3 Voting</div></div>
              </div>
            </div>

            <div className="lg:col-span-7">
              <div id="ecg-card" className="rounded-2xl border border-white/12 bg-[#040508] overflow-hidden shadow-2xl transition-colors duration-300" dir="ltr">
                {/* Local Clinician Wi-Fi AP Browser Bar (Video 00:24) */}
                <div id="ecg-ap-bar" className="px-4 py-2.5 border-b border-white/10 bg-white/[0.03] flex flex-wrap items-center justify-between gap-2 font-mono text-[10.5px]">
                  <div className="flex items-center gap-2">
                    <span className="w-2.5 h-2.5 rounded-full bg-vermilion/90"></span>
                    <span className="w-2.5 h-2.5 rounded-full bg-amber-400/90"></span>
                    <span className="w-2.5 h-2.5 rounded-full bg-mint/90"></span>
                    <span id="ecg-ap-url" className="ml-2 text-white/55">http://ER Handoff QR — ischa Local Clinician Wi-Fi AP</span>
                  </div>
                  <button type="button" id="btn-ap-theme" className="px-2.5 py-1 rounded-full border border-white/15 bg-white/10 hover:bg-vermilion hover:border-vermilion text-white text-[10px] font-semibold transition-colors">
                    ER Handoff QR PAPER VIEW ↗
                  </button>
                </div>

                <div id="ecg-status-bar" className="px-5 py-3 border-b border-white/10 flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] tabular-nums">
                  <div className="flex items-center gap-2">
                    <span id="sqi-dot" className="w-2.5 h-2.5 rounded-full bg-mint"></span>
                    <span id="sqi-text" className="text-mint font-semibold">SQI GATE: 100% PASS</span>
                  </div>
                  <span id="ai-prob" className="px-2.5 py-0.5 rounded bg-mint/15 text-mint font-semibold">0.04 — SAFE BASELINE</span>
                </div>

                <div id="ecg-wrap" className="relative w-full h-[360px] sm:h-[420px] cursor-crosshair select-none">
                  <canvas id="ecg-canvas" className="w-full h-full block"></canvas>
                  <span id="lbl-lead1" className="pointer-events-none absolute top-3 left-4 font-mono text-[10px] text-white/50">LEAD I (WRIST LATERAL)</span>
                  <span id="lbl-lead2" className="pointer-events-none absolute top-[36%] left-4 font-mono text-[10px] text-white/50">LEAD II (INFERIOR AXIS)</span>
                  <span className="pointer-events-none absolute top-[69%] left-4 font-mono text-[10px] text-vermilion font-semibold">LEAD V2 (CHEST ANTERIOR • ST-ELEVATION)</span>
                  <span id="lbl-shake" className="pointer-events-none absolute bottom-3 right-4 font-mono text-[10px] text-white/40">Shake cursor fast here to trip IMU Gate</span>
                </div>
              </div>
            </div>
          </div>
        </section>
  );
}
