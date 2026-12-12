export default function MonumentalFooter() {
  return (
      <footer id="footer" className="light-section relative z-10 bg-stonewarm text-ink pt-16 pb-8 border-t border-ink/12 overflow-hidden">
          <div className="max-w-[1280px] mx-auto px-6 sm:px-10">
            <div className="grid grid-cols-1 md:grid-cols-12 gap-8 pb-12 border-b border-ink/12">
              <div className="md:col-span-5 space-y-4">
                <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-white border border-ink/10 font-mono text-[11px]">
                  <span className="w-2 h-2 rounded-full bg-mint animate-pulse"></span>
                  <span>56/56 Pytest Passing • ESP32-S3 Offline</span>
                </div>
                <p className="text-xs text-ink/60 max-w-sm leading-relaxed" data-i18n="f_disc">
                  Clinical Disclaimer: ischa is an educational research prototype and early screening decision-support tool. It is not a cleared medical device and does not replace hospital 12-lead ECG diagnosis, troponin testing, or emergency medical care.
                </p>
              </div>

              <div className="md:col-span-4 flex flex-wrap gap-x-6 gap-y-2 items-start text-sm font-medium text-ink/75">
                <a href="#hero-runway" className="hover:text-vermilion transition-colors">Overview</a>
                <a href="#time-is-muscle" className="hover:text-vermilion transition-colors">Time is Muscle</a>
                <a href="#clinical-case" className="hover:text-vermilion transition-colors">Clinical Case</a>
                <a href="#protocol" className="hover:text-vermilion transition-colors">Protocol</a>
                <a href="#ecglab" className="hover:text-vermilion transition-colors">ECG Lab</a>
              </div>

              <div className="md:col-span-3 md:text-right space-y-1.5 font-mono text-xs">
                <a href="https://ischa.vercel.app" target="_blank" rel="noopener" className="block text-ink/80 hover:text-vermilion transition-colors">ischa.vercel.app ↗</a>
                <a href="https://github.com/omartantawy360/AMI-project" target="_blank" rel="noopener" className="block text-ink/80 hover:text-vermilion transition-colors">github.com/omartantawy360/AMI-project ↗</a>
              </div>
            </div>
          </div>

          <div id="footer-stage" className="relative w-full py-10 sm:py-14 overflow-hidden select-none" dir="ltr">
            <svg id="footer-svg" viewBox="0 0 1200 280" className="w-full h-auto block px-2 sm:px-6" aria-label="ischa">
              <clipPath id="ft-clip"><rect x="0" y="0" width="1200" height="280" /></clipPath>
              <g clipPath="url(#ft-clip)">
                <g className="footer-letter" style={{ transitionDelay: '0ms' }}>
                  <g transform="translate(30, 56) scale(1.75)">
                    <rect x="20" y="45" width="38" height="13" rx="6.5" transform="rotate(-45 39 51.5)" fill="#0B0F17" />
                    <rect x="34" y="59" width="38" height="13" rx="6.5" transform="rotate(-45 53 65.5)" fill="#0B0F17" />
                    <circle cx="73" cy="27" r="7.5" fill="#FF3B30" />
                  </g>
                </g>
                <g fontFamily="Space Grotesk, sans-serif" fontWeight="700" fontSize="272" fill="#0B0F17" letterSpacing="-12">
                  <text x="235" y="246" className="footer-letter" style={{ transitionDelay: '60ms' }}>i</text>
                  <text x="320" y="246" className="footer-letter" style={{ transitionDelay: '115ms' }}>s</text>
                  <text x="485" y="246" className="footer-letter" style={{ transitionDelay: '170ms' }}>c</text>
                  <text x="665" y="246" className="footer-letter" style={{ transitionDelay: '225ms' }}>h</text>
                  <text x="865" y="246" className="footer-letter" style={{ transitionDelay: '280ms' }}>a</text>
                </g>
              </g>
            </svg>

            <div className="spring-pill px-4 py-2 rounded-full bg-ink text-white font-mono text-xs sm:text-sm font-semibold shadow-xl" data-bx="16" data-by="24" data-rot="-5">98.39% AUROC</div>
            <div className="spring-pill px-4 py-2 rounded-full bg-vermilion text-white font-mono text-xs sm:text-sm font-semibold shadow-xl" data-bx="38" data-by="72" data-rot="4">10.33 ms INT8</div>
            <div className="spring-pill px-4 py-2 rounded-full bg-white text-ink border border-ink/20 font-mono text-xs sm:text-sm font-semibold shadow-lg" data-bx="56" data-by="22" data-rot="-3">Wrist → Chest V2</div>
            <div className="spring-pill px-4 py-2 rounded-full bg-ink text-white font-mono text-xs sm:text-sm font-semibold shadow-xl flex items-center gap-2" data-bx="75" data-by="68" data-rot="5"><span className="w-2 h-2 rounded-full bg-mint animate-pulse"></span>589 KB Offline</div>
            <div className="spring-pill px-4 py-2 rounded-full bg-[#DDD9CE] text-ink border border-ink/15 font-mono text-xs sm:text-sm font-semibold shadow-md" data-bx="87" data-by="28" data-rot="-4">$45–$65 Target</div>
            <div className="spring-pill px-4 py-2 rounded-full bg-white text-ink font-mono text-xs sm:text-sm font-semibold shadow-lg" data-bx="23" data-by="76" data-rot="3">Zero Cloud</div>
          </div>

          <div className="max-w-[1280px] mx-auto px-6 sm:px-10 pt-5 border-t border-ink/12 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2 font-mono text-[11px] text-ink/55">
            <div>© 2026 ischa (CardioGuard Band) • Edge-AI AMI Screening Prototype</div>
            <div>Drag or flick any capsule above ↑</div>
          </div>
        </footer>
  );
}
