export default function BenchmarksSection() {
  return (
      <section id="benchmarks" className="light-section relative z-10 bg-alabaster text-ink py-24 sm:py-32 border-t border-ink/10">
          <div className="max-w-[1320px] mx-auto px-5 sm:px-10">
            <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6 mb-12">
              <div className="max-w-2xl">
                <div className="font-mono text-[11px] uppercase tracking-[0.22em] text-vermilion mb-2.5">05 / VERIFIED CLINICAL DOSSIER</div>
                <h2 className="font-bold text-3xl sm:text-5xl display-track leading-[1.03] text-ink">
                  Multi-Cohort Proof. Zero Data Leakage.
                </h2>
              </div>

              <div className="flex flex-wrap items-center gap-2" dir="ltr">
                <button type="button" data-bench-tab="clinical" className="bench-tab px-4 py-2 rounded-full bg-ink text-white font-mono text-[11px] font-semibold transition-all">01 CLINICAL</button>
                <button type="button" data-bench-tab="edge" className="bench-tab px-4 py-2 rounded-full bg-white border border-ink/15 text-ink/70 hover:text-ink font-mono text-[11px] font-semibold transition-all">02 EDGE-AI</button>
                <button type="button" data-bench-tab="market" className="bench-tab px-4 py-2 rounded-full bg-white border border-ink/15 text-ink/70 hover:text-ink font-mono text-[11px] font-semibold transition-all">03 ACCESSIBILITY</button>
              </div>
            </div>

            <div id="bench-grid" className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-5" dir="ltr"></div>
          </div>
        </section>
  );
}
