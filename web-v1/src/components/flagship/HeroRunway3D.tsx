import ArterialGlimmerVale from './ArterialGlimmerVale';

export default function HeroRunway3D() {
  return (
      <section id="hero-runway" className="relative w-full h-[380vh] bg-carbon text-white">
          <div className="sticky top-0 w-full h-screen overflow-hidden">

            {/* Layer 0: Minimal Obsidian Precision WebGL2 Horizon */}
            <ArterialGlimmerVale />

            {/* Layer 1: Monumental Typography & Orbital Ring Behind 3D Bracelet */}
            <div id="hero-depth-stage" aria-hidden="true" className="absolute inset-0 z-[4] pointer-events-none flex flex-col items-center justify-center overflow-hidden select-none transition-opacity duration-500">
              <svg className="hero-orbital-ring" viewBox="0 0 600 600" fill="none">
                <circle cx="300" cy="300" r="286" stroke="rgba(255,255,255,0.08)" strokeWidth="1" strokeDasharray="3 9" />
                <circle cx="300" cy="300" r="218" stroke="rgba(255,59,48,0.18)" strokeWidth="1" strokeDasharray="2 14" />
                <line x1="90" y1="510" x2="510" y2="90" stroke="rgba(255,59,48,0.20)" strokeWidth="1" />
              </svg>
              <div className="w-full px-4 sm:px-10 text-center flex flex-col items-center justify-center">
                <div id="hero-line-1" data-i18n="hero_depth_l1" className="hero-depth-line hero-title-solid will-change-transform">WRIST TO</div>
                <div id="hero-line-2" className="hero-depth-line will-change-transform flex items-baseline justify-center gap-[0.14em]">
                  <span data-i18n="hero_depth_l2" className="hero-title-glass">CHEST LEAD</span>
                  <span className="hero-title-v2">V2</span>
                </div>
              </div>
            </div>

            {/* Layer 2: Uncropped Studio-Lit Three.js 3D ischa Bracelet (z-10, slicing across typography) */}
            <canvas id="three-canvas" className="orbit-enabled"></canvas>

            {/* Layer 3: Beat 0 — Ultra-Clean Centered Dock Only */}
            <div className="beat-panel active flex flex-col justify-end items-center px-5 sm:px-10 pb-6" data-beat="0">
              <div id="hero-dock" className="beat-interactive hero-dock rounded-full p-1.5 flex items-center gap-1" dir="ltr">
                <button type="button" data-mode="wrist" className="hero-mode-btn is-active">01 WRIST</button>
                <button type="button" data-mode="v2" className="hero-mode-btn">02 V2 FLIP</button>
                <button type="button" data-mode="xray" className="hero-mode-btn">03 X-RAY</button>
                <span className="w-px h-4 bg-white/15 mx-0.5"></span>
                <button type="button" id="btn-hero-pulse" className="hero-mode-btn is-active-red">♥ PULSE</button>
              </div>
            </div>

            {/* Layer 3: Beat 1 — Macro Lead I Wrist Bezel */}
            <div className="beat-panel flex items-center px-6 sm:px-14" data-beat="1">
              <div className="max-w-[1320px] w-full mx-auto grid grid-cols-1 lg:grid-cols-12">
                <div className="lg:col-span-5 space-y-4">
                  <div className="font-mono text-[11px] uppercase tracking-[0.22em] text-mint font-semibold" data-i18n="b2_tag">STAGE 01 // 30s WRIST SCAN</div>
                  <h2 className="font-bold text-3xl sm:text-5xl display-track leading-[1.03] text-white" data-i18n="b2_title">
                    30s Wrist Scan — 54.8% resolved instantly on Lead I.
                  </h2>
                  <p className="text-sm text-white/65 leading-relaxed max-w-md" data-i18n="b2_desc">
                    Touching the brushed 316L stainless-steel bezel completes Lead I, filtered through a Zero-Phase 0.5–40 Hz Butterworth pipeline &amp; SQI Gate.
                  </p>
                  <div className="flex flex-wrap gap-2 pt-2 font-mono text-[10.5px]" dir="ltr">
                    <span className="px-3 py-1.5 rounded-full bg-white/8 border border-white/15">316L DRY BEZEL</span>
                    <span className="px-3 py-1.5 rounded-full bg-mint/15 border border-mint/35 text-mint">54.8% INSTANT CLEAR</span>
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
                    Only ambiguous gray-zone scans (45.2%) vibrate and prompt bare chest placement, unlocking 4-Lead (I, II, V2, V5) anterior &amp; inferior AMI coverage.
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
