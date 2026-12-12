export default function EditorialNavbar() {
  return (
    <>
      <header id="editorial-nav" className="text-white">
          <div className="max-w-[1440px] mx-auto h-full px-5 sm:px-10 flex items-center justify-between gap-4">
            {/* Left: Brand + Status */}
            <a href="#hero-runway" className="flex items-center gap-3 shrink-0 group" dir="ltr">
              <svg width="24" height="24" viewBox="0 0 100 100" fill="none" className="transition-transform duration-300 group-hover:scale-105">
                <rect x="20" y="45" width="38" height="13" rx="6.5" transform="rotate(-45 39 51.5)" className="ed-cap fill-white" />
                <rect x="34" y="59" width="38" height="13" rx="6.5" transform="rotate(-45 53 65.5)" className="ed-cap fill-white" />
                <circle cx="73" cy="27" r="7.5" fill="#FF3B30" />
              </svg>
              <span className="ed-brand font-bold text-lg display-track lowercase leading-none">ischa</span>
              <span className="ed-divider hidden sm:block w-px h-3.5 bg-white/15"></span>
              <span className="ed-sub hidden md:inline-flex items-center gap-1.5 font-mono text-[10px] tracking-[0.14em] text-white/45">
                <span className="w-1.5 h-1.5 rounded-full bg-mint animate-pulse"></span>
                CG-01 OFFLINE
              </span>
            </a>

            {/* Center: Indexed Architectural Nav Links */}
            <nav className="hidden lg:flex items-center gap-7" aria-label="Primary Navigation">
              <a href="#time-is-muscle" data-sec="time-is-muscle" className="ed-link"><span className="ed-link-idx">01</span><span data-i18n="nav_tim">Time is Muscle</span></a>
              <a href="#clinical-case" data-sec="clinical-case" className="ed-link"><span className="ed-link-idx">02</span><span data-i18n="nav_case">Clinical Case</span></a>
              <a href="#protocol" data-sec="protocol" className="ed-link"><span className="ed-link-idx">03</span><span data-i18n="nav_protocol">Protocol</span></a>
              <a href="#ecglab" data-sec="ecglab" className="ed-link"><span className="ed-link-idx">04</span><span data-i18n="nav_ecglab">ECG Lab</span></a>
              <a href="#benchmarks" data-sec="benchmarks" className="ed-link"><span className="ed-link-idx">05</span><span data-i18n="nav_benchmarks">Benchmarks</span></a>
            </nav>

            {/* Right: Controls + CTA */}
            <div className="flex items-center gap-3 sm:gap-4 shrink-0" dir="ltr">
              <button id="replay-intro" type="button" className="ed-util inline-flex items-center gap-1 font-mono text-[10.5px] text-white/65 hover:text-white transition-colors px-2 py-1 rounded-full border border-white/10 hover:border-vermilion/60" title="Replay Logo Intro">
                <span>↺</span><span>INTRO</span>
              </button>
              <button id="lang-toggle" type="button" className="ed-util font-mono text-[11px] text-white/60 hover:text-white transition-colors px-1.5 py-1">
                <span id="lang-en" className="text-vermilion font-semibold">EN</span><span className="opacity-40 mx-1">/</span><span id="lang-ar">ع</span>
              </button>
              <a href="#benchmarks" className="ed-cta hidden sm:inline-flex items-center gap-1.5 px-4 py-1.5 rounded-full font-mono text-[11px] font-semibold">
                <span data-i18n="nav_dossier">Dossier</span><span>↗</span>
              </a>
              <button id="mobile-menu-btn" type="button" className="lg:hidden ed-util p-2 rounded-lg font-mono text-xs text-white/80 hover:text-white" aria-label="Toggle Menu">
                ☰
              </button>
            </div>
          </div>

          {/* Mobile Dropdown Drawer */}
          <div id="mobile-drawer" className="lg:hidden absolute top-16 left-4 right-4 rounded-2xl bg-[#0B0F17]/95 backdrop-blur-xl border border-white/12 p-5 shadow-2xl text-white">
            <div className="flex flex-col gap-3 font-mono text-xs">
              <a href="#time-is-muscle" className="mob-link py-1.5 text-white/80 hover:text-vermilion flex justify-between"><span>01 / Time is Muscle</span><span>→</span></a>
              <a href="#clinical-case" className="mob-link py-1.5 text-white/80 hover:text-vermilion flex justify-between"><span>02 / Clinical Case</span><span>→</span></a>
              <a href="#protocol" className="mob-link py-1.5 text-white/80 hover:text-vermilion flex justify-between"><span>03 / Protocol</span><span>→</span></a>
              <a href="#ecglab" className="mob-link py-1.5 text-white/80 hover:text-vermilion flex justify-between"><span>04 / ECG Lab</span><span>→</span></a>
              <a href="#benchmarks" className="mob-link py-1.5 text-white/80 hover:text-vermilion flex justify-between"><span>05 / Benchmarks</span><span>→</span></a>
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
