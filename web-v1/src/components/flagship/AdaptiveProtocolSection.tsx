export default function AdaptiveProtocolSection() {
  return (
      <section id="protocol" className="light-section relative z-10 bg-alabaster text-ink py-24 sm:py-32 border-t border-ink/10">
          <div className="max-w-[1320px] mx-auto px-5 sm:px-10">
            <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6 mb-16">
              <div className="max-w-2xl">
                <div className="font-mono text-[11px] uppercase tracking-[0.22em] text-vermilion mb-2.5" data-i18n="pr_tag">03 / ADAPTIVE MULTI-TIER PROTOCOL</div>
                <h2 className="font-bold text-3xl sm:text-5xl display-track leading-[1.03] text-ink" data-i18n="pr_title">
                  Four stages from 24/7 silent guard to offline INT8 offline decision.
                </h2>
              </div>
              <div className="flex flex-wrap items-center gap-2" dir="ltr">
                <button type="button" data-proto-jump="0" className="proto-step-pill is-active">01 GUARD</button>
                <button type="button" data-proto-jump="1" className="proto-step-pill">02 WRIST</button>
                <button type="button" data-proto-jump="2" className="proto-step-pill">03 CHEST V2</button>
                <button type="button" data-proto-jump="3" className="proto-step-pill">04 EDGE-AI</button>
              </div>
            </div>

            {/* Structured Alternating Winding Arterial Timeline (Wide S-Curve Weaving Behind Frosted Cards + Contact Pulse) */}
            <div id="protocol-winding-stage" className="relative space-y-12 lg:space-y-24">

              {/* Layer A (Behind Frosted Cards): Wide Sweeping Catmull-Rom Arterial Snake */}
              <svg id="protocol-svg" className="block pointer-events-none absolute inset-0 w-full h-full overflow-visible z-10" aria-hidden="true">
                {/* Subtle Dashed Guide Track */}
                <path id="arterial-base" d=""
                      stroke="rgba(11,15,23,0.13)" strokeWidth="2" strokeDasharray="6 9" strokeLinecap="round" fill="none" />
                {/* Soft Ambient Arterial Glow */}
                <path id="arterial-glow" d=""
                      stroke="rgba(255,59,48,0.22)" strokeWidth="18" strokeLinecap="round" fill="none" />
                {/* Primary Scroll-Drawn Continuous Arterial Snake */}
                <path id="arterial-path" d=""
                      stroke="#FF3B30" strokeWidth="4.2" strokeLinecap="round" fill="none" />
              </svg>

              {/* Layer B (Over Card Edges): Contact Nodes, Shockwave Ripples & Travelling Pulse Head */}
              <svg id="protocol-nodes-svg" className="hidden lg:block pointer-events-none absolute inset-0 w-full h-full overflow-visible z-20" aria-hidden="true">
                {/* Expanding Shockwave Ripples on Contact */}
                <circle cx="0" cy="0" r="7" fill="none" stroke="#FF3B30" className="proto-ripple-ring" data-ripple="0" />
                <circle cx="0" cy="0" r="7" fill="none" stroke="#FF3B30" className="proto-ripple-ring" data-ripple="1" />
                <circle cx="0" cy="0" r="7" fill="none" stroke="#FF3B30" className="proto-ripple-ring" data-ripple="2" />
                <circle cx="0" cy="0" r="7" fill="none" stroke="#10B981" className="proto-ripple-ring" data-ripple="3" />
                {/* 4 Contact Dock Nodes Locked to Each Card's Inner Edge */}
                <circle cx="0" cy="0" r="6.5" fill="#FF3B30" stroke="#FFFFFF" strokeWidth="2.6" className="proto-svg-node" data-node="0" />
                <circle cx="0" cy="0" r="6.5" fill="rgba(11,15,23,0.22)" stroke="#FFFFFF" strokeWidth="2.6" className="proto-svg-node" data-node="1" />
                <circle cx="0" cy="0" r="6.5" fill="rgba(11,15,23,0.22)" stroke="#FFFFFF" strokeWidth="2.6" className="proto-svg-node" data-node="2" />
                <circle cx="0" cy="0" r="6.5" fill="rgba(11,15,23,0.22)" stroke="#FFFFFF" strokeWidth="2.6" className="proto-svg-node" data-node="3" />
                {/* Travelling Pulse Head (Locked 1:1 to Path Tip) */}
                <circle id="arterial-halo" cx="0" cy="0" r="15" fill="rgba(255,59,48,0.24)" />
                <circle id="arterial-dot" cx="0" cy="0" r="6" fill="#FF3B30" stroke="#FFFFFF" strokeWidth="2.4" />
              </svg>

              {/* ROW 1: STAGE 01 (LEFT) + SWINGING LANYARD PASS (RIGHT) */}
              <div className="relative z-10 grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-8 items-center">
                <div className="lg:col-span-5">
                  <div className="proto-card is-active p-6 sm:p-8" data-stage="0" data-side="left">
                    <div className="flex items-center justify-between gap-2 mb-3">
                      <span className="font-mono text-[11px] text-vermilion font-semibold tracking-wider">STAGE 01 // 24/7 SILENT BACKGROUND GUARD</span>
                      <span className="font-mono text-[10px] px-2.5 py-1 rounded-full bg-ink/5 text-ink/70 font-semibold" dir="ltr">PPG + IMU</span>
                    </div>
                    <h3 className="font-bold text-2xl sm:text-3xl display-track text-ink">Continuous Passive Anomaly Watch</h3>
                    <p className="text-sm text-ink/65 mt-2.5 leading-relaxed">
                      Ultra-low-power optical PPG and 6-axis IMU monitor resting hemodynamics around the clock. When the IMU confirms rest and detects an anomalous pulse shift, ischa silently cues a wrist scan.
                    </p>

                    <div className="mt-5 grid grid-cols-3 gap-2 font-mono text-[10px] text-ink/70 tabular-nums" dir="ltr">
                      <div className="p-2.5 rounded-xl bg-ink/[0.03]"><span className="block text-ink/40 text-[9px]">SENSORS</span>MAX30102 + IMU</div>
                      <div className="p-2.5 rounded-xl bg-ink/[0.03]"><span className="block text-ink/40 text-[9px]">DUTY CYCLE</span>24/7 Ultra-Low</div>
                      <div className="p-2.5 rounded-xl bg-ink/[0.03]"><span className="block text-ink/40 text-[9px]">TRIGGER</span>Rest-State Shift</div>
                    </div>
                  </div>
                </div>

                {/* Swinging Clinical Hardware ID Lanyard Pass (Right Side of Row 1) */}
                <div className="lg:col-span-5 lg:col-start-8 flex flex-col items-center">
                  <div className="relative flex flex-col items-center">
                    <div className="w-16 h-2 rounded-full bg-ink/20 border border-ink/20"></div>
                    <div id="lanyard-pivot" className="relative flex flex-col items-center cursor-grab active:cursor-grabbing select-none -mt-0.5">
                      <div className="w-5 h-14 bg-gradient-to-b from-ink to-ink/80 border-x border-ink/15 flex items-center justify-center">
                        <div className="w-0.5 h-full bg-vermilion/80"></div>
                      </div>
                      <div className="w-10 h-3.5 rounded-full border-2 border-ink/35 bg-white -mt-1 z-10 shadow-sm"></div>

                      {/* Exact White + Obsidian MedTech 2026 Clinical Hardware ID Badge (Video 00:27) */}
                      <div className="relative w-[292px] rounded-2xl bg-white text-ink border border-ink/15 shadow-[0_28px_64px_rgba(11,15,23,0.18)] -mt-1.5 overflow-hidden" dir="ltr">
                        <div id="lanyard-holo"></div>
                        <div className="bg-[#0B0F17] text-white px-5 py-4 border-b-2 border-mint">
                          <div className="w-10 h-1.5 rounded-full bg-white/20 mx-auto mb-3"></div>
                          <div className="font-mono text-[9.5px] tracking-[0.16em] text-white/60">CLINICAL HARDWARE ID // MEDTECH 2026</div>
                          <div className="font-mono text-[9.5px] tracking-[0.14em] text-mint font-semibold mt-0.5">OFFLINE EDGE-AI VERIFIED</div>
                        </div>

                        <div className="relative z-10 p-5 space-y-4">
                          <div className="flex items-center justify-center gap-2.5 py-1">
                            <svg width="26" height="26" viewBox="0 0 100 100" fill="none">
                              <rect x="20" y="45" width="38" height="13" rx="6.5" transform="rotate(-45 39 51.5)" fill="#0B0F17" />
                              <rect x="34" y="59" width="38" height="13" rx="6.5" transform="rotate(-45 53 65.5)" fill="#0B0F17" />
                              <circle cx="73" cy="27" r="7.5" fill="#FF3B30" />
                            </svg>
                            <span className="font-bold text-3xl display-track lowercase leading-none text-ink">ischa</span>
                          </div>

                          <div className="text-xs font-semibold text-ink/85 text-center border-t border-ink/10 pt-3">ischa — Early AMI Screening</div>

                          <div className="flex items-center gap-3">
                            <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#0B0F17] text-white font-mono text-xs font-bold tabular-nums shrink-0">
                              <span className="w-1.5 h-1.5 rounded-full bg-vermilion"></span>
                              $45–$65
                            </span>
                            <div className="font-mono text-[9px] leading-tight text-ink/55">
                              TARGET HARDWARE BOM<br />FOR ACCESSIBLE ACCESS
                            </div>
                          </div>

                          <div className="space-y-1.5 pt-2 border-t border-ink/10 font-mono text-[10px] tabular-nums">
                            <div className="flex justify-between"><span className="text-ink/45">MCU</span><span className="text-ink font-semibold">ESP32-S3 (324 KB INT8)</span></div>
                            <div className="flex justify-between"><span className="text-ink/45">SENSORS</span><span className="text-ink font-semibold">4-LEAD ECG + PPG + IMU</span></div>
                            <div className="flex justify-between"><span className="text-ink/45">ACCURACY</span><span className="text-ink font-semibold">97.86% AUROC (ZERO CLOUD)</span></div>
                          </div>

                          <div className="pt-2">
                            <svg viewBox="0 0 240 28" className="w-full h-6" fill="#0B0F17" aria-hidden="true">
                              <rect x="0" y="0" width="4" height="28"/><rect x="7" y="0" width="2" height="28"/><rect x="12" y="0" width="6" height="28"/>
                              <rect x="22" y="0" width="2" height="28"/><rect x="28" y="0" width="5" height="28"/><rect x="37" y="0" width="3" height="28"/>
                              <rect x="44" y="0" width="2" height="28"/><rect x="50" y="0" width="7" height="28"/><rect x="61" y="0" width="2" height="28"/>
                              <rect x="67" y="0" width="4" height="28"/><rect x="75" y="0" width="3" height="28"/><rect x="82" y="0" width="6" height="28"/>
                              <rect x="92" y="0" width="2" height="28"/><rect x="98" y="0" width="4" height="28"/><rect x="106" y="0" width="2" height="28"/>
                              <rect x="112" y="0" width="7" height="28"/><rect x="123" y="0" width="3" height="28"/><rect x="130" y="0" width="5" height="28"/>
                              <rect x="139" y="0" width="2" height="28"/><rect x="145" y="0" width="4" height="28"/><rect x="153" y="0" width="6" height="28"/>
                              <rect x="163" y="0" width="2" height="28"/><rect x="169" y="0" width="4" height="28"/><rect x="177" y="0" width="3" height="28"/>
                              <rect x="184" y="0" width="6" height="28"/><rect x="194" y="0" width="2" height="28"/><rect x="200" y="0" width="5" height="28"/>
                              <rect x="209" y="0" width="2" height="28"/><rect x="215" y="0" width="4" height="28"/><rect x="223" y="0" width="7" height="28"/>
                              <rect x="234" y="0" width="6" height="28"/>
                            </svg>
                            <div className="flex justify-between font-mono text-[8.5px] tracking-widest text-ink/40 mt-1">
                              <span>CG-01 // 316L</span>
                              <span>GRAB &amp; FLING ↻</span>
                            </div>
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                  <div className="mt-4 text-center font-mono text-[10px] tracking-[0.18em] text-ink/45" dir="ltr">
                    INTERACTIVE HARDWARE PASS • DRAG TO SWING
                  </div>
                </div>
              </div>

              {/* ROW 2: EDITORIAL WATERMARK (LEFT) + STAGE 02 (RIGHT) */}
              <div className="relative z-10 grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
                <div className="hidden lg:flex lg:col-span-5 flex-col items-end text-right pr-6 select-none" dir="ltr">
                  <span className="font-mono text-[10px] tracking-[0.22em] text-mint font-semibold">NODE 02 // WRIST BEZEL</span>
                  <div className="font-bold text-7xl display-track tabular-nums text-ink/12 leading-none mt-1">54.8%</div>
                  <span className="font-mono text-[11px] text-ink/45 mt-1">Resolved instantly on Lead I</span>
                </div>
                <div className="lg:col-span-5 lg:col-start-8">
                  <div className="proto-card p-6 sm:p-8" data-stage="1" data-side="right">
                    <div className="flex items-center justify-between gap-2 mb-3">
                      <span className="font-mono text-[11px] text-vermilion font-semibold tracking-wider">STAGE 02 // 30s WRIST SCAN</span>
                      <span className="font-mono text-[10px] px-2.5 py-1 rounded-full bg-mint/15 text-mint font-semibold" dir="ltr">LEAD I BEZEL</span>
                    </div>
                    <h3 className="font-bold text-2xl sm:text-3xl display-track text-ink">54.8% Resolved on the Wrist</h3>
                    <p className="text-sm text-ink/65 mt-2.5 leading-relaxed">
                      Touching the brushed 316L stainless-steel bezel completes Lead I. Over four-fifths of all scans resolve immediately after Zero-Phase filtering and SQI gating.
                    </p>

                    <div className="mt-5 space-y-2" dir="ltr">
                      <div className="flex justify-between font-mono text-[10px] tabular-nums">
                        <span className="text-mint font-semibold">54.8% INSTANT WRIST CLEAR</span>
                        <span className="text-vermilion font-semibold">45.2% ESCALATE ↓</span>
                      </div>
                      <div className="h-2.5 w-full rounded-full bg-ink/10 overflow-hidden flex">
                        <div className="h-full bg-mint rounded-l-full" style={{ width: '54.8%' }}></div>
                        <div className="h-full bg-vermilion rounded-r-full" style={{ width: '45.2%' }}></div>
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              {/* ROW 3: STAGE 03 (LEFT) + EDITORIAL WATERMARK (RIGHT) */}
              <div className="relative z-10 grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
                <div className="lg:col-span-5">
                  <div className="proto-card p-6 sm:p-8" data-stage="2" data-side="left">
                    <div className="flex items-center justify-between gap-2 mb-3">
                      <span className="font-mono text-[11px] text-vermilion font-semibold tracking-wider">STAGE 03 // 15s CHEST ESCALATION</span>
                      <span className="font-mono text-[10px] px-2.5 py-1 rounded-full bg-vermilion/15 text-vermilion font-semibold" dir="ltr">HAPTIC PROMPT</span>
                    </div>
                    <h3 className="font-bold text-2xl sm:text-3xl display-track text-ink">Bare-Skin V2 / Optional V5 Contact</h3>
                    <p className="text-sm text-ink/65 mt-2.5 leading-relaxed">
                      Only ambiguous gray-zone scans (45.2%) vibrate and guide bare-chest placement, unlocking multi-lead anterior and inferior coronary territory visibility.
                    </p>

                    {/* Video-Accurate Wrist-to-Chest Direct Contact Gesture Diagram (Video 00:23) */}
                    <div className="mt-5 rounded-2xl bg-[#0B0F17] text-white p-4 border border-ink/15 overflow-hidden" dir="ltr">
                      <div className="flex items-center justify-between font-mono text-[9px] tracking-widest text-white/45 mb-2">
                        <span>ERGONOMIC ESCALATION // NO PATCHES OR CABLES</span>
                        <span className="text-mint">IMPEDANCE: OK</span>
                      </div>
                      <svg viewBox="0 0 380 120" fill="none" className="w-full h-auto">
                        {/* Torso Silhouette */}
                        <path d="M 110 116 L 116 42 C 118 26, 134 18, 154 16 L 164 6 M 248 116 L 242 42 C 240 26, 224 18, 204 16 L 194 6" stroke="rgba(255,255,255,0.22)" strokeWidth="1.4" strokeLinecap="round" />
                        <path d="M 156 16 Q 179 26 202 16" stroke="rgba(255,255,255,0.18)" strokeWidth="1.2" />
                        {/* Wrist Origin */}
                        <rect x="74" y="84" width="24" height="30" rx="6" stroke="rgba(255,255,255,0.32)" strokeDasharray="3 3" strokeWidth="1.2" />
                        <text x="64" y="118" fill="rgba(255,255,255,0.45)" fontFamily="JetBrains Mono" fontSize="8">01: WRIST</text>
                        {/* Animated Escalation Arc */}
                        <path d="M 98 92 Q 134 52 184 68" stroke="#FF3B30" strokeWidth="1.8" className="chest-arc-flow" />
                        {/* V2 Chest Placement Band */}
                        <rect x="184" y="56" width="26" height="32" rx="7" fill="#141923" stroke="#10B981" strokeWidth="1.5" />
                        <rect x="190" y="68" width="10" height="3.2" rx="1.6" transform="rotate(-45 195 69.6)" fill="#FFFFFF" />
                        <rect x="193" y="74.5" width="10" height="3.2" rx="1.6" transform="rotate(-45 198 76.1)" fill="#FFFFFF" />
                        <circle cx="203" cy="66" r="2.2" fill="#FF3B30" />
                        <text x="224" y="68" fill="#FF3B30" fontFamily="JetBrains Mono" fontSize="9" fontWeight="600">02: V2 CHEST LOCK (4TH ICS)</text>
                        <text x="224" y="82" fill="#10B981" fontFamily="JetBrains Mono" fontSize="8.5">CONTACT IMPEDANCE: OK</text>
                      </svg>
                    </div>

                    <div className="mt-4 pt-4 border-t border-ink/10 flex flex-wrap items-center gap-2 font-mono text-[10.5px]" dir="ltr">
                      <span className="px-3 py-1 rounded-full bg-ink/5 border border-ink/10 text-ink/75">LEAD I · Lateral</span>
                      <span className="px-3 py-1 rounded-full bg-ink/5 border border-ink/10 text-ink/75">LEAD II · Inferior</span>
                      <span className="px-3 py-1 rounded-full bg-vermilion text-white font-semibold">V2 · Anterior</span>
                      <span className="px-3 py-1 rounded-full bg-vermilion/10 border border-vermilion/30 text-vermilion">V5 · Optional</span>
                    </div>
                  </div>
                </div>
                <div className="hidden lg:flex lg:col-span-5 lg:col-start-8 flex-col items-start pl-6 select-none" dir="ltr">
                  <span className="font-mono text-[10px] tracking-[0.22em] text-vermilion font-semibold">NODE 03 // 4TH ICS CHEST</span>
                  <div className="font-bold text-7xl display-track tabular-nums text-vermilion/15 leading-none mt-1">15s V2</div>
                  <span className="font-mono text-[11px] text-ink/45 mt-1">Anterior &amp; inferior wall unlock</span>
                </div>
              </div>

              {/* ROW 4: EDITORIAL WATERMARK (LEFT) + STAGE 04 (RIGHT) */}
              <div className="relative z-10 grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
                <div className="hidden lg:flex lg:col-span-5 flex-col items-end text-right pr-6 select-none" dir="ltr">
                  <span className="font-mono text-[10px] tracking-[0.22em] text-mint font-semibold">NODE 04 // ESP32-S3 INT8</span>
                  <div className="font-bold text-7xl display-track tabular-nums text-ink/12 leading-none mt-1">INT8 offline</div>
                  <span className="font-mono text-[11px] text-ink/45 mt-1">Offline decision • Zero cloud</span>
                </div>
                <div className="lg:col-span-5 lg:col-start-8">
                  <div className="proto-card p-6 sm:p-8" data-stage="3" data-accent="mint" data-side="right">
                    <div className="flex items-center justify-between gap-2 mb-3">
                      <span className="font-mono text-[11px] text-mint font-semibold tracking-wider">STAGE 04 // INT8 offline OFFLINE EDGE-AI</span>
                      <span className="font-mono text-[10px] px-2.5 py-1 rounded-full bg-mint/15 text-mint font-semibold" dir="ltr">ZERO CLOUD</span>
                    </div>
                    <h3 className="font-bold text-2xl sm:text-3xl display-track text-ink">Zero-Phase → SQI → 2-of-3 Voting</h3>
                    <p className="text-sm text-ink/65 mt-2.5 leading-relaxed">
                      Runs completely offline on ESP32-S3: 0.5–40 Hz Butterworth filter, SQI signal gate, personal baseline drift check, 2-of-3 voting, and local ER Handoff QR clinician ECG export.
                    </p>

                    <div className="mt-5 grid grid-cols-2 sm:grid-cols-4 gap-1.5 font-mono text-[9.5px] text-center text-ink/70" dir="ltr">
                      <div className="py-1.5 rounded-lg bg-ink/5">0.5–40Hz</div>
                      <div className="py-1.5 rounded-lg bg-mint/15 text-mint font-semibold">SQI 100%</div>
                      <div className="py-1.5 rounded-lg bg-ink/5">2-of-3 Vote</div>
                      <div className="py-1.5 rounded-lg bg-ink text-white font-semibold">ER Handoff QR</div>
                    </div>
                  </div>
                </div>
              </div>

            </div>
          </div>
        </section>
  );
}
