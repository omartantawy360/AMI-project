export default function EditorialNavbar() {
  return (
    <>
      <div id="top-progress-track" aria-hidden="true">
        <div id="top-progress-bar"></div>
      </div>

      <header id="editorial-nav" className="text-white">
        <div className="max-w-[1440px] mx-auto h-full px-6 sm:px-10 grid grid-cols-[1fr_auto] lg:grid-cols-[1fr_auto_1fr] items-center gap-6">
          {/* Left: Canonical Brand Mark + Wordmark (matches BlueprintIntro.tsx) */}
          <a href="#hero-runway" className="inline-flex items-center gap-2.5 w-fit group" dir="ltr">
            <svg width="24" height="24" viewBox="0 0 100 100" fill="none" className="transition-transform duration-300 group-hover:scale-105 overflow-visible">
              <rect x="-0.6" y="40.35" width="58" height="19" rx="9.5" transform="rotate(-45 28.4 49.85)" className="ed-cap fill-white" />
              <rect x="19.4" y="60.35" width="58" height="19" rx="9.5" transform="rotate(-45 48.4 69.85)" className="ed-cap fill-white" />
              <circle cx="83.4" cy="18.35" r="11.5" fill="#FF3B30" />
            </svg>
            <span className="ed-brand font-bold text-[19px] tracking-[-0.043em] lowercase leading-none" style={{ fontFamily: "'Space Grotesk', sans-serif" }}>ischa</span>
          </a>

          {/* Center: Clean Swiss-Editorial Navigation */}
          <nav className="hidden lg:flex items-center gap-8" aria-label="Primary Navigation">
            <a href="#time-is-muscle" data-sec="time-is-muscle" className="ed-link">
              <span className="ed-link-idx">01</span>
              <span data-i18n="nav_tim">Time is Muscle</span>
            </a>
            <a href="#clinical-case" data-sec="clinical-case" className="ed-link">
              <span className="ed-link-idx">02</span>
              <span data-i18n="nav_case">Clinical Case</span>
            </a>
            <a href="#protocol" data-sec="protocol" className="ed-link">
              <span className="ed-link-idx">03</span>
              <span data-i18n="nav_protocol">Protocol</span>
            </a>
            <a href="#ecglab" data-sec="ecglab" className="ed-link">
              <span className="ed-link-idx">04</span>
              <span data-i18n="nav_ecglab">ECG Lab</span>
            </a>
            <a href="#benchmarks" data-sec="benchmarks" className="ed-link">
              <span className="ed-link-idx">05</span>
              <span data-i18n="nav_benchmarks">Benchmarks</span>
            </a>
            <a href="#judge-sandbox" data-sec="judge-sandbox" className="ed-link">
              <span className="ed-link-idx">06</span>
              <span>Sandbox</span>
            </a>
          </nav>

          {/* Right: Minimal Utility Controls + Crisp CTA */}
          <div className="flex items-center justify-end gap-3 sm:gap-4 shrink-0" dir="ltr">
            <button
              id="replay-intro"
              type="button"
              className="ed-util font-mono text-[13px] transition-colors"
              title="Replay Intro"
              aria-label="Replay Intro"
            >
              ↺
            </button>

            <button
              id="lang-toggle"
              type="button"
              className="ed-util font-mono text-[11px] tracking-[0.06em] transition-colors"
              title="Switch Language"
            >
              <span id="lang-en" className="text-vermilion font-semibold">EN</span>
              <span className="opacity-30 mx-1">/</span>
              <span id="lang-ar">ع</span>
            </button>

            <a
              href="/presentation"
              className="ed-cta hidden sm:inline-flex items-center gap-1.5 px-4 py-1.5 rounded-full text-[12px] font-medium tracking-[-0.01em] group"
            >
              <span>Keynote</span>
              <span className="font-mono text-[11px] inline-block transition-transform duration-200 group-hover:translate-x-0.5 group-hover:-translate-y-0.5">↗</span>
            </a>

            <button
              id="mobile-menu-btn"
              type="button"
              className="lg:hidden ed-util p-1.5 font-mono text-sm"
              aria-label="Toggle Menu"
            >
              ☰
            </button>
          </div>
        </div>

        {/* Mobile Dropdown Drawer */}
        <div
          id="mobile-drawer"
          className="lg:hidden absolute top-[68px] left-4 right-4 rounded-2xl bg-[#0B0F17]/95 backdrop-blur-2xl border border-white/10 p-5 shadow-2xl text-white"
        >
          <div className="flex flex-col gap-3 font-mono text-xs">
            <a href="#time-is-muscle" className="mob-link py-1.5 text-white/80 hover:text-vermilion flex justify-between">
              <span>01 / Time is Muscle</span><span>→</span>
            </a>
            <a href="#clinical-case" className="mob-link py-1.5 text-white/80 hover:text-vermilion flex justify-between">
              <span>02 / Clinical Case</span><span>→</span>
            </a>
            <a href="#protocol" className="mob-link py-1.5 text-white/80 hover:text-vermilion flex justify-between">
              <span>03 / Protocol</span><span>→</span>
            </a>
            <a href="#ecglab" className="mob-link py-1.5 text-white/80 hover:text-vermilion flex justify-between">
              <span>04 / ECG Lab</span><span>→</span>
            </a>
            <a href="#benchmarks" className="mob-link py-1.5 text-white/80 hover:text-vermilion flex justify-between">
              <span>05 / Benchmarks</span><span>→</span>
            </a>
            <a href="#judge-sandbox" className="mob-link py-1.5 text-white/80 hover:text-vermilion flex justify-between">
              <span>06 / Judge Sandbox</span><span>→</span>
            </a>
            <a href="/presentation" className="mob-link pt-2 mt-1 border-t border-white/10 text-vermilion font-semibold flex justify-between">
              <span>Keynote Presentation (14 Beats)</span><span>↗</span>
            </a>
          </div>
        </div>
      </header>

      {/* Right-Edge Chapter Rail */}
      <aside id="chapter-rail" aria-label="Chapter Progress">
        <a href="#hero-runway" data-sec="hero-runway" className="rail-dot active" title="Hero 3D"></a>
        <a href="#time-is-muscle" data-sec="time-is-muscle" className="rail-dot" title="Time is Muscle"></a>
        <a href="#clinical-case" data-sec="clinical-case" className="rail-dot" title="Clinical Case"></a>
        <a href="#protocol" data-sec="protocol" className="rail-dot" title="Protocol"></a>
        <a href="#ecglab" data-sec="ecglab" className="rail-dot" title="ECG Lab"></a>
        <a href="#benchmarks" data-sec="benchmarks" className="rail-dot" title="Benchmarks"></a>
      </aside>
    </>
  );
}
