export default function TimeIsMuscleSection() {
  return (
      <section id="time-is-muscle" className="relative w-full h-[360vh] tim-grid-bg text-white border-t border-white/10">
          <div className="sticky top-0 w-full h-screen overflow-hidden flex flex-col justify-between pt-20 pb-0">

            {/* Top Architectural Hairline Header */}
            <div className="relative z-20 w-full max-w-[1440px] mx-auto px-5 sm:px-10">
              <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-white/10 font-mono text-[10px] tracking-[0.18em] text-white/45">
                <div className="flex items-center gap-2.5">
                  <span className="w-1.5 h-1.5 rounded-full bg-vermilion animate-pulse"></span>
                  <span className="text-vermilion font-semibold" data-i18n="tim_top_l">TIME IS MUSCLE — WHY EVERY MINUTE OUTSIDE THE HOSPITAL COSTS LIVES</span>
                </div>
                <span className="hidden md:inline" data-i18n="tim_top_r">AHA / WHO CLINICAL REALITY — SCROLL TO ADVANCE OCCLUSION</span>
              </div>
            </div>

            {/* Panoramic Upper Split: Left Stark Chronometer + Vertical Rail | Right Editorial Focal Stage */}
            <div className="relative z-20 w-full max-w-[1440px] mx-auto px-5 sm:px-10 grid grid-cols-1 lg:grid-cols-12 gap-6 lg:gap-12 items-center my-auto py-2">

              {/* Left Column (Col 1–4): Borderless Architectural Occlusion Chronometer */}
              <div className="lg:col-span-4 flex flex-col justify-between space-y-5 lg:border-r lg:border-white/10 lg:pr-8" dir="ltr">
                <div>
                  <div className="flex items-center justify-between font-mono text-[10px] tracking-[0.2em] text-white/45">
                    <span data-i18n="tim_elapsed">ELAPSED CORONARY OCCLUSION</span>
                    <span id="tim-stage-badge" className="text-mint font-semibold">REVERSIBLE</span>
                  </div>

                  <div className="flex items-baseline gap-4 mt-1">
                    <div id="tim-clock" className="font-bold text-6xl sm:text-7xl xl:text-[5.2rem] leading-none display-track tabular-nums text-white">00:00</div>
                    <div className="font-mono text-xs text-white/45 tabular-nums">
                      <span id="tim-ring-pct" className="text-mint font-bold text-lg block leading-tight">100%</span>
                      <span className="text-[9px] tracking-widest">VIABLE</span>
                    </div>
                  </div>

                  {/* Erosional Myocardial Viability Ribbon */}
                  <div className="mt-4 space-y-1.5">
                    <div className="flex justify-between font-mono text-[9.5px] tracking-widest text-white/40">
                      <span data-i18n="tim_viab_lbl">MYOCARDIAL VIABILITY SPECTRUM</span>
                      <span id="tim-st-mv" className="text-mint font-semibold">ΔST +0.00 mV</span>
                    </div>
                    <div id="tim-viab-bars" className="grid gap-1" style={{ gridTemplateColumns: 'repeat(32, minmax(0, 1fr))' }}></div>
                  </div>
                </div>

                {/* Vertical Clickable Milestone Rail */}
                <div className="relative pl-4 border-l border-white/10 space-y-1 hidden sm:block">
                  <div id="tim-prog-fill" className="absolute left-[-1.5px] top-0 w-[2.5px] bg-vermilion rounded-full transition-[height] duration-100" style={{ height: '8%' }}></div>
                  <button type="button" data-tim-jump="0.02" className="tim-rail-btn is-current"><span className="rail-pip"></span><span>00 MIN — GLOBAL BURDEN</span></button>
                  <button type="button" data-tim-jump="0.33" className="tim-rail-btn"><span className="rail-pip"></span><span>20 MIN — NECROSIS ONSET</span></button>
                  <button type="button" data-tim-jump="0.62" className="tim-rail-btn"><span className="rail-pip"></span><span>35 MIN — GOLDEN HOUR LOSS</span></button>
                  <button type="button" data-tim-jump="0.90" className="tim-rail-btn"><span className="rail-pip"></span><span>50 MIN — SMARTWATCH BLIND SPOT</span></button>
                </div>
              </div>

              {/* Right Column (Col 5–12): Breathable Editorial Storytelling Stage */}
              <div className="lg:col-span-8 relative min-h-[240px] sm:min-h-[275px]">

                {/* Beat 0 */}
                <div className="tim-beat active flex flex-col justify-center space-y-3" data-tim-beat="0">
                  <div className="font-mono text-[10.5px] tracking-[0.22em] text-white/40">CHAPTER 01 / 04</div>
                  <div className="font-bold text-5xl sm:text-7xl xl:text-[5.5rem] leading-[0.95] display-track text-white" data-i18n="tim_b1_num">9.5 Million</div>
                  <h3 className="font-semibold text-xl sm:text-2xl text-white/90 max-w-2xl leading-snug" data-i18n="tim_b1_h">
                    Deaths every year globally from Ischemic Heart Disease — the #1 killer on Earth.
                  </h3>
                  <p className="text-sm text-white/55 max-w-xl leading-relaxed" data-i18n="tim_b1_p">
                    Acute Myocardial Infarction strikes silently at home, on the road, or miles from a 12-lead ECG cart. Every minute before diagnosis erodes surviving myocardium.
                  </p>
                </div>

                {/* Beat 1 */}
                <div className="tim-beat flex flex-col justify-center space-y-3" data-tim-beat="1">
                  <div className="font-mono text-[10.5px] tracking-[0.22em] text-vermilion">CHAPTER 02 / 04 • CELL DEATH THRESHOLD</div>
                  <div className="font-bold text-5xl sm:text-7xl xl:text-[5.5rem] leading-[0.95] display-track text-vermilion" data-i18n="tim_b2_num">20 Minutes</div>
                  <h3 className="font-semibold text-xl sm:text-2xl text-white/90 max-w-2xl leading-snug" data-i18n="tim_b2_h">
                    Irreversible heart muscle cell death begins just 20 minutes after occlusion.
                  </h3>
                  <p className="text-sm text-white/55 max-w-xl leading-relaxed" data-i18n="tim_b2_p">
                    Watch the live ECG trace below: as coronary flow stalls, the J-point lifts above the isoelectric line — an unmistakable electrical signature that conventional wearables fail to read.
                  </p>
                </div>

                {/* Beat 2 */}
                <div className="tim-beat flex flex-col justify-center space-y-4" data-tim-beat="2">
                  <div className="font-mono text-[10.5px] tracking-[0.22em] text-amber-400">CHAPTER 03 / 04 • PRE-HOSPITAL DELAY</div>
                  <div className="flex flex-wrap items-end gap-8 sm:gap-12 pt-1" dir="ltr">
                    <div>
                      <div className="font-bold text-5xl sm:text-7xl display-track text-white tabular-nums leading-none">~50%</div>
                      <div className="font-mono text-[10px] tracking-wider text-white/45 mt-2" data-i18n="tim_b3_l1">PRE-HOSPITAL GOLDEN HOUR DEATHS</div>
                    </div>
                    <div className="hidden sm:block w-px h-14 bg-white/15"></div>
                    <div>
                      <div className="font-bold text-5xl sm:text-7xl display-track text-vermilion tabular-nums leading-none">+7.5%</div>
                      <div className="font-mono text-[10px] tracking-wider text-white/55 mt-2" data-i18n="tim_b3_l2">1-YEAR MORTALITY / 30-MIN DELAY</div>
                    </div>
                  </div>
                  <p className="text-sm text-white/60 max-w-xl leading-relaxed pt-1" data-i18n="tim_b3_p">
                    Roughly half of all AMI fatalities occur before the patient ever reaches a hospital. Every 30-minute delay in reperfusion adds ~7.5% to 1-year mortality.
                  </p>
                </div>

                {/* Beat 3: Editorial Copy + Interactive Cardiac Territory Radar SVG */}
                <div className="tim-beat flex flex-col md:flex-row md:items-center justify-between gap-6" data-tim-beat="3">
                  <div className="space-y-3 max-w-lg">
                    <div className="font-mono text-[10.5px] uppercase tracking-[0.22em] text-vermilion" data-i18n="tim_b4_tag">THE SMARTWATCH GAP</div>
                    <h3 className="font-bold text-3xl sm:text-4xl xl:text-[2.65rem] display-track text-white leading-[1.03]" data-i18n="tim_b4_h">
                      Single-Lead Watches Miss ~29–36% of Heart Attacks.
                    </h3>
                    <p className="text-sm text-white/60 leading-relaxed" data-i18n="tim_b4_p">
                      Commercial smartwatches ($400+) only screen for AFib using single-lead wrist ECG (Lead I), leaving inferior and anterior myocardial territories completely blind.
                    </p>
                    <div className="flex flex-wrap items-center gap-3 pt-2" dir="ltr">
                      <button type="button" id="tim-radar-toggle" className="px-5 py-2.5 rounded-full bg-vermilion hover:bg-white hover:text-ink text-white font-mono text-[11px] font-semibold transition-all shadow-[0_10px_30px_rgba(255,59,48,0.35)]">
                        UNLOCK ISCHA 3-LEAD COVERAGE →
                      </button>
                      <span id="tim-radar-status" className="font-mono text-[10.5px] text-white/50">LEAD I ONLY (BLIND TO V2 / II)</span>
                    </div>
                  </div>

                  {/* Interactive SVG Cardiac Vector Radar */}
                  <div className="hidden md:flex flex-col items-center shrink-0 pr-2" dir="ltr">
                    <svg width="208" height="208" viewBox="0 0 220 220" fill="none" className="overflow-visible">
                      <circle cx="110" cy="110" r="92" stroke="rgba(255,255,255,0.10)" strokeWidth="1" strokeDasharray="3 6" />
                      <circle cx="110" cy="110" r="60" stroke="rgba(255,255,255,0.08)" strokeWidth="1" />
                      <line x1="18" y1="110" x2="202" y2="110" stroke="rgba(255,255,255,0.08)" strokeWidth="1" />
                      <line x1="110" y1="18" x2="110" y2="202" stroke="rgba(255,255,255,0.08)" strokeWidth="1" />

                      {/* Lateral (Lead I — always visible) */}
                      <path d="M 110 110 L 182 68 A 84 84 0 0 1 182 152 Z" fill="rgba(16,185,129,0.22)" stroke="#10B981" strokeWidth="1.5" />
                      <text x="168" y="113" fill="#10B981" fontFamily="JetBrains Mono" fontSize="9" fontWeight="600">LEAD I</text>

                      {/* Anterior (V2 — blind until unlocked) */}
                      <path id="radar-v2" className="tim-radar-arc" d="M 110 110 L 42 52 A 86 86 0 0 1 178 52 Z" fill="rgba(255,59,48,0.06)" stroke="rgba(255,59,48,0.35)" strokeDasharray="4 4" strokeWidth="1.5" />
                      <text id="radar-v2-lbl" x="78" y="42" fill="rgba(255,59,48,0.75)" fontFamily="JetBrains Mono" fontSize="9" fontWeight="600">V2 BLIND</text>

                      {/* Inferior (Lead II — blind until unlocked) */}
                      <path id="radar-l2" className="tim-radar-arc" d="M 110 110 L 176 164 A 86 86 0 0 1 44 164 Z" fill="rgba(255,59,48,0.06)" stroke="rgba(255,59,48,0.35)" strokeDasharray="4 4" strokeWidth="1.5" />
                      <text id="radar-l2-lbl" x="73" y="185" fill="rgba(255,59,48,0.75)" fontFamily="JetBrains Mono" fontSize="9" fontWeight="600">II BLIND</text>

                      <circle cx="110" cy="110" r="5" fill="#FFFFFF" />
                    </svg>
                  </div>
                </div>

              </div>
            </div>

            {/* Panoramic Edge-to-Edge Live 500 Hz Morphing ECG Architecture */}
            <div className="relative z-10 w-full border-t border-white/10 bg-gradient-to-b from-[#06070C]/60 to-[#030407]" dir="ltr">
              <div className="w-full h-[170px] sm:h-[205px] relative">
                <canvas id="tim-ecg-canvas" className="w-full h-full block"></canvas>
                <div className="pointer-events-none absolute top-3 left-5 sm:left-10 font-mono text-[10px] tracking-[0.18em] text-white/45">
                  500 HZ LIVE MORPHING V2 CHEST TRACE
                </div>
                <div id="tim-ecg-caliper" className="pointer-events-none absolute top-3 right-5 sm:right-10 font-mono text-[10.5px] text-mint font-semibold px-3 py-1 rounded-full bg-black/55 border border-white/10 backdrop-blur-md">
                  ΔST: +0.00 mV • ISOELECTRIC
                </div>
              </div>

              {/* Razor-Thin Bottom Telemetry Strip */}
              <div className="border-t border-white/10 px-5 sm:px-10 py-2.5 flex flex-wrap items-center justify-between gap-3 font-mono text-[10px] tracking-[0.16em] text-white/45 tabular-nums">
                <div className="flex items-center gap-5">
                  <span>TERRITORY: <strong id="tim-terr-val" className="text-white">LEAD I</strong></span>
                  <span>PROTOCOL: <strong id="tim-alert-val" className="text-white/70">STANDBY</strong></span>
                </div>
                <div className="hidden sm:flex items-center gap-2 text-white/40">
                  <span>SCROLL TO ADVANCE OCCLUSION CLOCK</span>
                  <span className="text-vermilion">↓</span>
                </div>
              </div>
            </div>

          </div>
        </section>
  );
}
