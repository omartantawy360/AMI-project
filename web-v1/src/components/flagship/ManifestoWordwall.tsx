import { useEffect, useRef } from 'react';

const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));

export default function ManifestoWordwall() {
  const secRef = useRef<HTMLElement>(null);
  const lineRefs = useRef<(HTMLDivElement | null)[]>([]);

  useEffect(() => {
    const sec = secRef.current;
    if (!sec) return;

    let smoothP = 0.5;
    let inited = false;
    let raf = 0;

    const dirs = [-1, 1, -1, 1];

    const tick = () => {
      raf = requestAnimationFrame(tick);

      const r = sec.getBoundingClientRect();
      const vh = window.innerHeight || 800;
      if (r.bottom < -240 || r.top > vh + 240) return;

      const raw = clamp((vh - r.top) / (vh + r.height), 0, 1);
      if (!inited) {
        smoothP = raw;
        inited = true;
      } else {
        smoothP += (raw - smoothP) * 0.12;
      }

      const centered = (smoothP - 0.5) * 2;
      const shiftMax = window.innerWidth < 640 ? 84 : 196;

      for (let i = 0; i < 4; i++) {
        const el = lineRefs.current[i];
        if (el) {
          const x = dirs[i] * centered * shiftMax;
          el.style.transform = `translate3d(${x.toFixed(2)}px, 0, 0)`;
        }
      }
    };

    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);

  return (
    <section
      id="manifesto-wordwall"
      ref={secRef}
      aria-label="Clinical Manifesto Wordwall"
      className="light-section relative z-20 bg-alabaster text-ink py-20 sm:py-28 lg:py-32 overflow-x-clip border-y border-ink/12"
    >
      {/* Hairline Swiss Coordinate Row */}
      <div className="max-w-[1240px] mx-auto px-6 sm:px-10 mb-10 sm:mb-14">
        <div
          className="flex items-center justify-between border-y border-ink/12 py-2.5 font-mono text-[10.5px] uppercase tracking-[0.2em] text-ink/45"
          dir="ltr"
        >
          <span>01 // CLINICAL MANIFESTO</span>
          <span>500 HZ · LASER-CUT TELEMETRY</span>
        </div>
      </div>

      {/* 4 Stacked Alternating Scroll-Scrubbed Lines with 0deg Laser-Cut Recessed Obsidian Windows */}
      <div className="flex flex-col items-center gap-3.5 sm:gap-5 select-none" dir="ltr">
        {/* Line 1 */}
        <div
          ref={(el) => {
            lineRefs.current[0] = el;
          }}
          className="wordwall-display flex items-center gap-3 sm:gap-5 text-ink"
        >
          <span>EVERY</span>
          <span className="wordwall-outline">MINUTE</span>
          <span className="laser-aperture aperture-grid-bg px-3.5 sm:px-5 h-[0.66em] font-mono text-[10px] sm:text-xs font-semibold tracking-[0.14em] text-[#FF3B30]">
            <span className="w-1.5 h-1.5 rounded-full bg-[#FF3B30] mr-2 shrink-0"></span>
            20 MIN NECROSIS
          </span>
          <span>COUNTS</span>
        </div>

        {/* Line 2 */}
        <div
          ref={(el) => {
            lineRefs.current[1] = el;
          }}
          className="wordwall-display flex items-center gap-3 sm:gap-5 text-ink"
        >
          <span className="wordwall-outline">FROM</span>
          <span>WRIST</span>
          <span className="laser-aperture aperture-grid-bg px-3.5 sm:px-5 h-[0.66em] font-mono text-[10px] sm:text-xs font-semibold tracking-[0.14em] text-white">
            <span className="w-2.5 h-2.5 rounded-full bg-[#FF3B30] mr-2 shadow-[0_0_10px_rgba(255,59,48,0.8)]"></span>
            LEAD I → V2
          </span>
          <span>TO CHEST</span>
          <span className="text-vermilion">V2</span>
        </div>

        {/* Line 3 */}
        <div
          ref={(el) => {
            lineRefs.current[2] = el;
          }}
          className="wordwall-display flex items-center gap-3 sm:gap-5 text-ink"
        >
          <span>ZERO</span>
          <span className="wordwall-outline">CLOUD</span>
          <span className="laser-aperture aperture-grid-bg w-[92px] sm:w-[144px] h-[0.66em] px-2">
            <svg viewBox="0 0 120 32" className="w-full h-full" fill="none" aria-hidden="true">
              <path
                d="M0 19 L20 19 L26 15 L31 19 L40 19 L43 23 L48 5 L53 25 L59 12 C67 10 76 11 84 16 L92 19 L120 19"
                stroke="#FF3B30"
                strokeWidth="2.1"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </span>
          <span className="text-vermilion">10.33 MS</span>
          <span className="wordwall-outline">EDGE</span>
        </div>

        {/* Line 4 */}
        <div
          ref={(el) => {
            lineRefs.current[3] = el;
          }}
          className="wordwall-display flex items-center gap-3 sm:gap-5 text-ink"
        >
          <span className="wordwall-outline">BUILT TO</span>
          <span>CATCH</span>
          <span className="laser-aperture aperture-grid-bg px-3.5 sm:px-5 h-[0.66em] font-mono text-[10px] sm:text-xs font-semibold tracking-[0.12em] text-white">
            <span className="w-1.5 h-1.5 rounded-full bg-[#10B981] mr-2 shrink-0"></span>
            98.39% AUROC
          </span>
          <span>THE SILENT</span>
          <span className="text-vermilion">AMI</span>
        </div>
      </div>

      {/* Bottom Hairline Rule */}
      <div className="max-w-[1240px] mx-auto px-6 sm:px-10 mt-10 sm:mt-14">
        <div
          className="flex items-center justify-between border-t border-ink/12 pt-3 font-mono text-[10px] uppercase tracking-[0.18em] text-ink/45"
          dir="ltr"
        >
          <span>PTB-XL 10-FOLD VALIDATED</span>
          <span>LEAD I + LEAD II + CHEST V2</span>
        </div>
      </div>
    </section>
  );
}
