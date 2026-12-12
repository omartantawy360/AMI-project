export default function LiquidXraySection() {
  return (
      <section id="liquid-xray" className="relative z-10 w-full h-[560px] sm:h-[600px] bg-carbon text-white overflow-hidden border-t border-white/10">
          <div className="absolute inset-0 flex items-center bg-[#06080E] px-6 sm:px-14" dir="ltr">
            <div className="max-w-[1280px] w-full mx-auto grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
              <div className="lg:col-span-7 space-y-4">
                <div className="inline-flex items-center gap-2 font-mono text-[11px] uppercase tracking-[0.22em] text-mint">
                  <span className="w-2 h-2 rounded-full bg-mint"></span>
                  ISCHA 3-LEAD TRUTH // LEAD I + LEAD II + CHEST V2
                </div>
                <h2 className="font-bold text-4xl sm:text-6xl display-track leading-[0.98] text-white">
                  Multi-Lead Coverage.<br />
                  <span className="text-vermilion">98.39% AUROC</span> Offline.
                </h2>
                <p className="text-sm sm:text-base text-white/70 max-w-xl leading-relaxed">
                  By escalating ambiguous wrist scans (19.8%) to a 15-second bare-chest V2 contact, ischa unlocks anterior and inferior myocardial walls — cutting smartwatch blind spots without a hospital cart or cloud subscription.
                </p>
              </div>
              <div className="lg:col-span-5 grid grid-cols-2 gap-3 font-mono tabular-nums">
                <div className="p-4 rounded-2xl bg-white/[0.04] border border-mint/30">
                  <div className="text-[10px] text-mint">EXT. SENSITIVITY</div>
                  <div className="text-2xl sm:text-3xl font-bold text-white mt-1">93.48%</div>
                </div>
                <div className="p-4 rounded-2xl bg-white/[0.04] border border-white/12">
                  <div className="text-[10px] text-white/45">EXT. SPECIFICITY</div>
                  <div className="text-2xl sm:text-3xl font-bold text-white mt-1">96.97%</div>
                </div>
                <div className="p-4 rounded-2xl bg-white/[0.04] border border-vermilion/35">
                  <div className="text-[10px] text-vermilion">INFERENCE</div>
                  <div className="text-2xl sm:text-3xl font-bold text-white mt-1">10.33 ms</div>
                </div>
                <div className="p-4 rounded-2xl bg-white/[0.04] border border-white/12">
                  <div className="text-[10px] text-white/45">CLOUD REQUIRED</div>
                  <div className="text-2xl sm:text-3xl font-bold text-mint mt-1">0%</div>
                </div>
              </div>
            </div>
          </div>

          {/* Viscous Liquid Metaball Frosted Glass Canvas */}
          <canvas id="liquid-canvas" className="absolute inset-0 w-full h-full block cursor-none"></canvas>

          {/* Bottom-Right Full Reveal Accessibility Toggle */}
          <button type="button" id="btn-xray-toggle" className="absolute bottom-5 right-5 sm:right-10 z-20 px-4 py-2 rounded-full bg-black/65 hover:bg-vermilion border border-white/15 backdrop-blur-md font-mono text-[11px] text-white/85 hover:text-white transition-all" dir="ltr">
            Toggle Full X-Ray Reveal
          </button>
        </section>
  );
}
