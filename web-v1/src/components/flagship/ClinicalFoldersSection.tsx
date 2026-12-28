export default function ClinicalFoldersSection() {
  return (
      <section id="clinical-case" className="light-section relative z-10 bg-alabaster text-ink py-24 sm:py-32 border-t border-ink/10">
          <div className="max-w-[1320px] mx-auto px-5 sm:px-10">
            <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6 mb-14">
              <div className="max-w-2xl">
                <div className="font-mono text-[11px] uppercase tracking-[0.22em] text-vermilion mb-2.5" data-i18n="cc_tag">02 / THE CLINICAL CASE</div>
                <h2 className="font-bold text-3xl sm:text-5xl display-track leading-[1.03] text-ink" data-i18n="cc_title">
                  Why 50% of heart attack deaths happen before the hospital.
                </h2>
              </div>
              <p className="font-mono text-xs text-ink/55 max-w-xs" data-i18n="cc_hint">
                Hover to glide the cards out smoothly, or click any folder to lock it open.
              </p>
            </div>

            {/* 4 Choreographed Spring-Physics 3D Folders */}
            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-8" dir="ltr">
              <div className="folder-wrap" data-folder="0">
                <div className="folder-stage">
                  <div className="folder-tab bg-[#D5D0C4] text-ink/75"><span>01</span><span className="text-vermilion">●</span><span>GOLDEN HOUR</span></div>
                  <div className="folder-back"></div>
                  <div className="folder-pocket-glow"></div>
                  <div className="folder-card c1"><div className="font-mono text-[10px] text-vermilion font-semibold">WHO GLOBAL</div><div className="font-bold text-sm text-ink mt-0.5">9.5M IHD Deaths / Yr</div></div>
                  <div className="folder-card c2"><div className="font-mono text-[10px] text-ink/50">MYOCARDIAL CLOCK</div><div className="font-bold text-sm text-ink mt-0.5">Necrosis at Min 20</div></div>
                  <div className="folder-card c3"><div className="font-mono text-[10px] text-ink/50">REPERFUSION</div><div className="font-bold text-sm text-ink mt-0.5">+7.5% Risk / 30m Delay</div></div>
                  <div className="folder-front bg-ink text-white border border-white/10">
                    <div className="flex items-center justify-between font-mono text-[10px] text-white/50"><span>CASE DOSSIER 01</span><span className="inline-flex items-center gap-1.5 text-vermilion"><span className="folder-lock-dot"></span>CRITICAL</span></div>
                    <div>
                      <div className="font-bold text-4xl display-track tabular-nums">~50%</div>
                      <div className="font-semibold text-base mt-1">Pre-Hospital Fatalities</div>
                      <div className="font-mono text-[10px] text-white/45 mt-2">Hover to peek · Click to lock ↑</div>
                    </div>
                  </div>
                </div>
              </div>

              <div className="folder-wrap" data-folder="1">
                <div className="folder-stage">
                  <div className="folder-tab bg-[#D5D0C4] text-ink/75"><span>02</span><span className="text-vermilion">●</span><span>BLIND SPOT</span></div>
                  <div className="folder-back"></div>
                  <div className="folder-pocket-glow"></div>
                  <div className="folder-card c1"><div className="font-mono text-[10px] text-vermilion font-semibold">SINGLE-LEAD ONLY</div><div className="font-bold text-sm text-ink mt-0.5">AFib Only on Wrist</div></div>
                  <div className="folder-card c2"><div className="font-mono text-[10px] text-ink/50">MISSED TERRITORY</div><div className="font-bold text-sm text-ink mt-0.5">Anterior &amp; Inferior Blind</div></div>
                  <div className="folder-card c3"><div className="font-mono text-[10px] text-ink/50">PRICE BARRIER</div><div className="font-bold text-sm text-ink mt-0.5">$299–$799 + Phone</div></div>
                  <div className="folder-front bg-white text-ink border border-ink/12">
                    <div className="flex items-center justify-between font-mono text-[10px] text-ink/45"><span>CASE DOSSIER 02</span><span className="inline-flex items-center gap-1.5 text-vermilion"><span className="folder-lock-dot"></span>GAP</span></div>
                    <div>
                      <div className="font-bold text-4xl display-track text-vermilion tabular-nums">29–36%</div>
                      <div className="font-semibold text-base mt-1">AMIs Missed by Watches</div>
                      <div className="font-mono text-[10px] text-ink/45 mt-2">Hover to peek · Click to lock ↑</div>
                    </div>
                  </div>
                </div>
              </div>

              <div className="folder-wrap" data-folder="2">
                <div className="folder-stage">
                  <div className="folder-tab bg-[#D5D0C4] text-ink/75"><span>03</span><span className="text-ink/50">●</span><span>ER DELAY</span></div>
                  <div className="folder-back"></div>
                  <div className="folder-pocket-glow"></div>
                  <div className="folder-card c1"><div className="font-mono text-[10px] text-ink/50">FIRST CONTACT ECG</div><div className="font-bold text-sm text-ink mt-0.5">55–75% Visual Catch</div></div>
                  <div className="folder-card c2"><div className="font-mono text-[10px] text-ink/50">LAB TURNAROUND</div><div className="font-bold text-sm text-ink mt-0.5">1–3 Hr Troponin Wait</div></div>
                  <div className="folder-card c3"><div className="font-mono text-[10px] text-ink/50">DYNAMIC ISCHEMIA</div><div className="font-bold text-sm text-ink mt-0.5">Baseline Drift Crucial</div></div>
                  <div className="folder-front bg-[#E7E3DA] text-ink border border-ink/15">
                    <div className="flex items-center justify-between font-mono text-[10px] text-ink/50"><span>CASE DOSSIER 03</span><span className="inline-flex items-center gap-1.5"><span className="folder-lock-dot"></span>TRIAGE</span></div>
                    <div>
                      <div className="font-bold text-4xl display-track tabular-nums">1–3 Hr</div>
                      <div className="font-semibold text-base mt-1">Troponin Lab Bottleneck</div>
                      <div className="font-mono text-[10px] text-ink/45 mt-2">Hover to peek · Click to lock ↑</div>
                    </div>
                  </div>
                </div>
              </div>

              <div className="folder-wrap" data-folder="3">
                <div className="folder-stage">
                  <div className="folder-tab bg-[#D5D0C4] text-ink/75"><span>04</span><span className="text-mint">●</span><span>ISCHA EDGE</span></div>
                  <div className="folder-back"></div>
                  <div className="folder-pocket-glow"></div>
                  <div className="folder-card c1"><div className="font-mono text-[10px] text-mint font-semibold">PTB-XL FOLD 10</div><div className="font-bold text-sm text-ink mt-0.5">97.86% AUROC Verified</div></div>
                  <div className="folder-card c2"><div className="font-mono text-[10px] text-ink/50">ESP32-S3 INT8</div><div className="font-bold text-sm text-ink mt-0.5">324 KB · INT8 offline</div></div>
                  <div className="folder-card c3"><div className="font-mono text-[10px] text-ink/50">LOCAL CLINICIAN AP</div><div className="font-bold text-sm text-ink mt-0.5">ER Handoff QR ECG Export</div></div>
                  <div className="folder-front bg-vermilion text-white border border-vermilion">
                    <div className="flex items-center justify-between font-mono text-[10px] text-white/75"><span>SOLUTION 04</span><span className="inline-flex items-center gap-1.5"><span className="folder-lock-dot"></span>VERIFIED</span></div>
                    <div>
                      <div className="font-bold text-4xl display-track tabular-nums">$45–$65</div>
                      <div className="font-semibold text-base mt-1">Standalone 4-Lead Band</div>
                      <div className="font-mono text-[10px] text-white/75 mt-2">Hover to peek · Click to lock ↑</div>
                    </div>
                  </div>
                </div>
              </div>
            </div>

            {/* Synchronized Clinical Brief Drawer */}
            <div id="folder-brief" className="mt-12 rounded-2xl bg-white border border-ink/12 p-5 sm:p-6 flex flex-col lg:flex-row lg:items-center justify-between gap-4 shadow-sm" dir="ltr">
              <div className="flex items-start sm:items-center gap-4">
                <div id="folder-brief-bar" className="w-1.5 h-11 rounded-full bg-vermilion shrink-0 transition-colors"></div>
                <div className="brief-fade" id="folder-brief-body">
                  <div id="folder-brief-badge" className="font-mono text-[10px] font-semibold tracking-widest text-vermilion">PTB-XL + PTBDB VERIFIED</div>
                  <p id="folder-brief-text" className="text-sm text-ink/80 mt-1 max-w-2xl">
                    Hover any folder to gently fan its evidence cards, or click to lock it open and read the full brief.
                  </p>
                </div>
              </div>
              <div id="folder-brief-chips" className="brief-fade flex flex-wrap gap-2 font-mono text-[10.5px] shrink-0">
                <span className="px-3 py-1 rounded-full bg-ink/5 text-ink/70">PTB-XL Fold 10</span>
                <span className="px-3 py-1 rounded-full bg-ink/5 text-ink/70">Zero Leakage</span>
              </div>
            </div>
          </div>
        </section>
  );
}
