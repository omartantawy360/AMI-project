export default function DesignSystemAccordion() {
  return (
      <section id="design-system" className="relative z-10 w-full bg-carbon border-t border-white/10" dir="ltr" aria-label="Functional Design System">
          <div id="ds-deck" className="flex flex-col md:flex-row w-full md:h-[400px]">

            {/* 01 Arterial Vermilion (Expanded by Default) */}
            <div className="ds-swatch is-expanded bg-[#FF3B30] text-white p-7 sm:p-10 flex flex-col justify-between">
              <div className="flex items-center justify-between font-mono text-[10.5px] tracking-[0.18em] border-b border-white/30 pb-3">
                <span>01 // #FF3B30</span>
                <span className="ds-detail text-[10px] opacity-85">FUNCTIONAL DESIGN SYSTEM</span>
              </div>

              <div className="ds-collapsed-label font-mono text-xs tracking-[0.22em] font-semibold">01 · ARTERIAL VERMILION</div>

              <div className="ds-detail my-auto py-4 max-w-md space-y-3">
                <div className="font-bold text-4xl sm:text-5xl display-track leading-[0.96]">ARTERIAL<br />VERMILION</div>
                <p className="text-sm text-white/90 leading-relaxed">
                  Reserved strictly for acute ST-elevation anomalies, Stage 02 V2 chest escalation cues, and critical 2-of-3 AMI alerts.
                </p>
              </div>

              <div className="ds-detail flex items-center justify-between font-mono text-[10px] tracking-widest opacity-85">
                <span>RGB 255 · 59 · 48</span>
                <span>ALERT &amp; V2 ESCALATION</span>
              </div>
            </div>

            {/* 02 Clinical Mint */}
            <div className="ds-swatch bg-[#10B981] text-[#0B0F17] p-7 sm:p-10 flex flex-col justify-between border-t md:border-t-0 md:border-l border-ink/15">
              <div className="flex items-center justify-between font-mono text-[10.5px] tracking-[0.18em] border-b border-ink/20 pb-3">
                <span>02 // #10B981</span>
                <span className="ds-detail text-[10px] opacity-75">SAFE TELEMETRY</span>
              </div>

              <div className="ds-collapsed-label font-mono text-xs tracking-[0.22em] font-semibold">02 · CLINICAL MINT</div>

              <div className="ds-detail my-auto py-4 max-w-md space-y-3">
                <div className="font-bold text-4xl sm:text-5xl display-track leading-[0.96]">CLINICAL<br />MINT</div>
                <p className="text-sm text-ink/85 leading-relaxed">
                  Confirms 100% SQI signal pass, stable personal sinus baseline, and verified 4-lead vector lock during offline screening.
                </p>
              </div>

              <div className="ds-detail flex items-center justify-between font-mono text-[10px] tracking-widest opacity-75">
                <span>RGB 16 · 185 · 129</span>
                <span>SAFE PERSONAL BASELINE</span>
              </div>
            </div>

            {/* 03 Obsidian Carbon */}
            <div className="ds-swatch bg-[#0B0F17] text-white p-7 sm:p-10 flex flex-col justify-between border-t md:border-t-0 md:border-l border-white/10">
              <div className="flex items-center justify-between font-mono text-[10.5px] tracking-[0.18em] border-b border-white/15 pb-3">
                <span>03 // #0B0F17</span>
                <span className="ds-detail text-[10px] opacity-60">OLED SUBSTRATE</span>
              </div>

              <div className="ds-collapsed-label font-mono text-xs tracking-[0.22em] font-semibold">03 · OBSIDIAN CARBON</div>

              <div className="ds-detail my-auto py-4 max-w-md space-y-3">
                <div className="font-bold text-4xl sm:text-5xl display-track leading-[0.96]">OBSIDIAN<br />CARBON</div>
                <p className="text-sm text-white/75 leading-relaxed">
                  Zero-glare dark telemetry canvas engineered for high-contrast OLED legibility and 24/7 silent background guard states.
                </p>
              </div>

              <div className="ds-detail flex items-center justify-between font-mono text-[10px] tracking-widest opacity-60">
                <span>RGB 11 · 15 · 23</span>
                <span>24/7 SILENT GUARD</span>
              </div>
            </div>

            {/* 04 Sterile Surface */}
            <div className="ds-swatch bg-[#F4F5F7] text-[#0B0F17] p-7 sm:p-10 flex flex-col justify-between border-t md:border-t-0 md:border-l border-ink/15">
              <div className="flex items-center justify-between font-mono text-[10.5px] tracking-[0.18em] border-b border-ink/15 pb-3">
                <span>04 // #F4F5F7</span>
                <span className="ds-detail text-[10px] opacity-60">CLINICIAN EXPORT</span>
              </div>

              <div className="ds-collapsed-label font-mono text-xs tracking-[0.22em] font-semibold">04 · STERILE SURFACE</div>

              <div className="ds-detail my-auto py-4 max-w-md space-y-3">
                <div className="font-bold text-4xl sm:text-5xl display-track leading-[0.96]">STERILE<br />SURFACE</div>
                <p className="text-sm text-ink/75 leading-relaxed">
                  Hospital-grade ECG paper substrate used across the local ER Handoff QR Clinician Wi-Fi AP report and clinical evidence dossiers.
                </p>
              </div>

              <div className="ds-detail flex items-center justify-between font-mono text-[10px] tracking-widest opacity-60">
                <span>RGB 244 · 245 · 247</span>
                <span>CLINICAL ECG SUBSTRATE</span>
              </div>
            </div>

          </div>
        </section>
  );
}
