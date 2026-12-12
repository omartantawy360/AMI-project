export default function HeroRunway3D() {
  return (
      <section id="hero-runway" className="relative w-full h-[380vh] bg-carbon text-white">
          <div className="sticky top-0 w-full h-screen overflow-hidden">

            {/* Layer 0: True 3D Volumetric WebGL2 Arterial Horizon + Kawase HDR Bloom */}
            <canvas id="glimmer-canvas" className="absolute inset-0 w-full h-full block z-0 pointer-events-none"></canvas>

            {/* Layer 1: Subtle Architectural Watermark & Orbital Ring Behind 3D Bracelet */}
            <div id="hero-depth-stage" aria-hidden="true">
              <svg className="hero-orbital-ring" viewBox="0 0 600 600" fill="none">
                <circle cx="300" cy="300" r="286" stroke="rgba(255,255,255,0.08)" strokeWidth="1" strokeDasharray="3 9" />
                <circle cx="300" cy="300" r="218" stroke="rgba(255,59,48,0.16)" strokeWidth="1" strokeDasharray="2 14" />
                <line x1="90" y1="510" x2="510" y2="90" stroke="rgba(255,59,48,0.20)" strokeWidth="1" />
              </svg>
              <div id="hero-line-1" className="hero-watermark lowercase">ischa</div>
            </div>

            {/* Layer 2: Uncropped Studio-Lit Three.js 3D ischa Bracelet */}
            <canvas id="three-canvas" className="orbit-enabled"></canvas>

            {/* Layer 3: Beat 0 — Clean Asymmetric Awwwards Hero Composition */}
            <div className="beat-panel active flex flex-col justify-between px-5 sm:px-10 pt-24 pb-6" data-beat="0">
              {/* Main Split: Left Editorial Anchor | Right Open 3D Bracelet Showcase */}
              <div className="max-w-[1440px] w-full mx-auto my-auto grid grid-cols-1 lg:grid-cols-12 items-center gap-8">
                <div className="lg:col-span-6 space-y-5 sm:space-y-6">
                  <div className="inline-flex items-center gap-2.5 px-3.5 py-1.5 rounded-full bg-white/[0.05] border border-white/12 backdrop-blur-md font-mono text-[10.5px] tracking-[0.18em] text-white/80">
                    <span className="w-1.5 h-1.5 rounded-full bg-vermilion animate-pulse"></span>
                    <span data-i18n="b1_tag">OFFLINE EDGE-AI • ESP32-S3</span>
                  </div>

                  <h1 className="font-bold text-4xl sm:text-6xl xl:text-[4.65rem] display-track leading-[0.98] text-white">
                    <span className="block" data-i18n="hero_h1_a">Early heart attack screening.</span>
                    <span className="block text-white/55 mt-1" data-i18n="hero_h1_b">From wrist to <span className="text-vermilion">chest V2.</span></span>
                  </h1>

                  <p className="text-sm sm:text-base text-white/60 max-w-md leading-relaxed" data-i18n="hero_manifest_p">
                    Standalone 3-lead cardiac bracelet running a 589 KB INT8 model offline in 10.33 ms. Zero cloud. Zero phone required.
                  </p>

                  {/* Clean Action Row */}
                  <div className="beat-interactive flex flex-wrap items-center gap-3 pt-1">
                    <a href="#time-is-muscle" className="px-6 py-3 rounded-full bg-white text-ink hover:bg-vermilion hover:text-white font-mono text-xs font-semibold transition-all shadow-[0_12px_32px_rgba(0,0,0,0.35)]">
                      <span data-i18n="hero_cta_1">Explore Protocol ↓</span>
                    </a>
                    <a href="#ecglab" className="px-5 py-3 rounded-full bg-white/[0.06] hover:bg-white/[0.14] border border-white/15 backdrop-blur-md text-white/90 font-mono text-xs font-medium transition-all">
                      <span data-i18n="hero_cta_2">Live 3-Lead ECG Lab →</span>
                    </a>
                  </div>

                  {/* Compact Architectural Telemetry Strip */}
                  <div className="pt-4 border-t border-white/10 max-w-md grid grid-cols-3 gap-4 font-mono tabular-nums" dir="ltr">
                    <div>
                      <div className="text-lg sm:text-xl font-bold text-white leading-none">98.39%</div>
                      <div className="text-[9.5px] tracking-widest text-white/45 mt-1.5">PTB-XL AUROC</div>
                    </div>
                    <div>
                      <div className="text-lg sm:text-xl font-bold text-mint leading-none">10.33 ms</div>
                      <div className="text-[9.5px] tracking-widest text-white/45 mt-1.5">INT8 OFFLINE</div>
                    </div>
                    <div>
                      <div className="text-lg sm:text-xl font-bold text-vermilion leading-none">$45–$65</div>
                      <div className="text-[9.5px] tracking-widest text-white/45 mt-1.5">TARGET RETAIL</div>
                    </div>
                  </div>
                </div>

                {/* Right Side Spacer for Unobstructed 3D Bracelet */}
                <div className="hidden lg:block lg:col-span-6 h-[420px]"></div>
              </div>

              {/* Bottom Instant Hardware Control Dock + Scroll Cue */}
              <div className="max-w-[1440px] w-full mx-auto flex flex-col sm:flex-row items-center justify-between gap-3">
                <div className="hidden sm:flex items-center gap-2.5 font-mono text-[10px] tracking-[0.2em] text-white/45">
                  <span className="w-4 h-6 rounded-full border border-white/25 flex justify-center pt-1">
                    <span className="w-1 h-1.5 rounded-full bg-vermilion mouse-dot"></span>
                  </span>
                  <span data-i18n="scroll_txt">SCROLL TO DISSECT</span>
                </div>

                <div id="hero-dock" className="beat-interactive hero-dock rounded-full p-1.5 flex items-center gap-1" dir="ltr">
                  <button type="button" data-mode="wrist" className="hero-mode-btn is-active">01 WRIST</button>
                  <button type="button" data-mode="v2" className="hero-mode-btn">02 V2 FLIP</button>
                  <button type="button" data-mode="xray" className="hero-mode-btn">03 X-RAY</button>
                  <span className="w-px h-4 bg-white/15 mx-0.5"></span>
                  <button type="button" id="btn-hero-pulse" className="hero-mode-btn is-active-red">♥ PULSE</button>
                </div>

                <div className="hidden lg:block font-mono text-[10px] tracking-[0.18em] text-white/45" dir="ltr">
                  DRAG 360° TO INSPECT BRACELET
                </div>
              </div>
            </div>

            {/* Layer 3: Beat 1 — Macro Lead I Wrist Bezel */}
            <div className="beat-panel flex items-center px-6 sm:px-14" data-beat="1">
              <div className="max-w-[1320px] w-full mx-auto grid grid-cols-1 lg:grid-cols-12">
                <div className="lg:col-span-5 space-y-4">
                  <div className="font-mono text-[11px] uppercase tracking-[0.22em] text-mint font-semibold" data-i18n="b2_tag">STAGE 01 // 30s WRIST SCAN</div>
                  <h2 className="font-bold text-3xl sm:text-5xl display-track leading-[1.03] text-white" data-i18n="b2_title">
                    30s Wrist Scan — 80.2% resolved instantly on Lead I.
                  </h2>
                  <p className="text-sm text-white/65 leading-relaxed max-w-md" data-i18n="b2_desc">
                    Touching the brushed 316L stainless-steel bezel completes Lead I, filtered through a Zero-Phase 0.5–40 Hz Butterworth pipeline &amp; SQI Gate.
                  </p>
                  <div className="flex flex-wrap gap-2 pt-2 font-mono text-[10.5px]" dir="ltr">
                    <span className="px-3 py-1.5 rounded-full bg-white/8 border border-white/15">316L DRY BEZEL</span>
                    <span className="px-3 py-1.5 rounded-full bg-mint/15 border border-mint/35 text-mint">80.2% INSTANT CLEAR</span>
                  </div>
                </div>
              </div>
            </div>

            {/* Layer 3: Beat 2 — 180° Rear V2 Chest Electrode Flip */}
            <div className="beat-panel flex items-center px-6 sm:px-14" data-beat="2">
              <div className="max-w-[1320px] w-full mx-auto grid grid-cols-1 lg:grid-cols-12">
                <div className="lg:col-span-5 lg:col-start-8 space-y-4">
                  <div className="font-mono text-[11px] uppercase tracking-[0.22em] text-vermilion font-semibold" data-i18n="b3_tag">STAGE 02 // 15s CHEST ESCALATION</div>
                  <h2 className="font-bold text-3xl sm:text-5xl display-track leading-[1.03] text-white" data-i18n="b3_title">
                    180° Flip to Bare-Skin V2 Contact.
                  </h2>
                  <p className="text-sm text-white/65 leading-relaxed max-w-md" data-i18n="b3_desc">
                    Only ambiguous gray-zone scans (19.8%) vibrate and prompt bare chest placement, unlocking 3-Lead (I, II, V2) anterior &amp; inferior AMI coverage.
                  </p>
                  <div className="grid grid-cols-2 gap-2.5 pt-2 font-mono text-[10.5px]" dir="ltr">
                    <div className="p-3 rounded-xl bg-black/50 border border-vermilion/35 backdrop-blur-md">
                      <div className="text-vermilion font-semibold">V2 CHEST RING</div>
                      <div className="text-white/60 mt-0.5">Anterior ST-Elevation</div>
                    </div>
                    <div className="p-3 rounded-xl bg-black/50 border border-mint/35 backdrop-blur-md">
                      <div className="text-mint font-semibold">MAX30102 PPG</div>
                      <div className="text-white/60 mt-0.5">Optical Pulse Guard</div>
                    </div>
                  </div>
                </div>
              </div>
            </div>

            {/* Layer 3: Beat 3 — Centered Interactive Hardware Showcase */}
            <div className="beat-panel flex flex-col justify-end items-center text-center px-6 pb-10 sm:pb-12" data-beat="3">
              <div className="beat-interactive space-y-3">
                <div className="font-mono text-[10.5px] uppercase tracking-[0.22em] text-white/55">ISCHA CG-01 • 46MM × 22MM • 316L STAINLESS STEEL</div>
                <div className="flex flex-wrap items-center justify-center gap-2.5" dir="ltr">
                  <button id="b4-mode-v2" type="button" className="px-5 py-2.5 rounded-full bg-white/10 hover:bg-white hover:text-ink border border-white/20 backdrop-blur-md font-mono text-xs font-semibold transition-all">
                    Flip 180° Rear V2
                  </button>
                  <button id="b4-mode-xray" type="button" className="px-5 py-2.5 rounded-full bg-vermilion hover:bg-white hover:text-ink text-white font-mono text-xs font-semibold transition-all shadow-[0_10px_28px_rgba(255,59,48,0.4)]">
                    Inspect Interior (ESP32-S3)
                  </button>
                  <button id="b4-mode-reset" type="button" className="px-5 py-2.5 rounded-full bg-white/8 hover:bg-white/20 border border-white/15 backdrop-blur-md font-mono text-xs text-white/80 transition-all">
                    Reset View
                  </button>
                </div>
              </div>
            </div>

          </div>
        </section>
  );
}
