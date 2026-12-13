import { useEffect, useRef } from 'react';

const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));

interface WordToken {
  text: string;
  accent?: boolean;
}

const RAW_SEGMENTS: { text: string; accent?: boolean }[] = [
  { text: 'Smartwatches watch the wrist — and stay' },
  { text: 'blind to the chest.', accent: true },
  { text: 'ischa', accent: true },
  { text: 'brings 3-lead clinical screening to every wrist,' },
  { text: 'completely offline,', accent: true },
  { text: 'for' },
  { text: '$45–$65.', accent: true },
];

const WORDS: WordToken[] = RAW_SEGMENTS.flatMap((seg) =>
  seg.text
    .trim()
    .split(/\s+/)
    .filter(Boolean)
    .map((word) => ({ text: word, accent: seg.accent }))
);

export default function TruthWordwall() {
  const secRef = useRef<HTMLElement>(null);
  const wordRefs = useRef<(HTMLSpanElement | null)[]>([]);
  const barFillRef = useRef<HTMLDivElement>(null);
  const countRef = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    const sec = secRef.current;
    if (!sec) return;

    const n = WORDS.length;
    // Per-word lightweight rAF spring solver (stiffness: 320, damping: 16)
    const springs = Array.from({ length: n }, () => ({
      y: 10,
      vy: 0,
      s: 0.95,
      vs: 0,
      fill: 0,
      active: false,
    }));

    const STIFF = 320;
    const DAMP = 16;

    let prev = performance.now();
    let raf = 0;

    const tick = (now: number) => {
      raf = requestAnimationFrame(tick);
      const dt = Math.min(0.032, Math.max(0.004, (now - prev) / 1000));
      prev = now;

      const r = sec.getBoundingClientRect();
      const vh = window.innerHeight || 800;
      if (r.bottom < -260 || r.top > vh + 260) return;

      const maxS = Math.max(1, sec.offsetHeight - vh);
      const rawP = clamp(-r.top / maxS, 0, 1);

      // Fill completes at 88% of runway so the final 12% holds cleanly for readability
      const fillStage = clamp(rawP / 0.88, 0, 1);
      let completedCount = 0;

      for (let i = 0; i < n; i++) {
        const sp = springs[i];
        const wordStart = (i / n) * 0.92;
        const wordSpan = 0.08 + 0.92 / n;
        const targetFill = clamp((fillStage - wordStart) / wordSpan, 0, 1);

        const isActive = targetFill > 0.06;
        if (targetFill > 0.72) completedCount++;

        // Fire bouncy elastic impulse the exact moment scroll crosses this word's threshold
        if (isActive && !sp.active) {
          sp.vy -= 135; // pops upward toward ~-4px
          sp.vs += 1.45; // pops scale toward ~1.045
        } else if (!isActive && sp.active) {
          sp.vy += 45;
        }
        sp.active = isActive;

        const targetY = isActive ? 0 : 10;
        const targetS = isActive ? 1.0 : 0.95;

        const ay = (targetY - sp.y) * STIFF - sp.vy * DAMP;
        const as = (targetS - sp.s) * STIFF - sp.vs * DAMP;
        sp.vy += ay * dt;
        sp.y += sp.vy * dt;
        sp.vs += as * dt;
        sp.s += sp.vs * dt;

        // Smooth left-to-right ink sweep
        sp.fill += (targetFill - sp.fill) * (1 - Math.exp(-16 * dt));

        const el = wordRefs.current[i];
        if (el) {
          el.style.setProperty('--fill', `${(sp.fill * 100).toFixed(1)}%`);
          el.style.transform = `translate3d(0, ${sp.y.toFixed(2)}px, 0) scale(${sp.s.toFixed(4)})`;
        }
      }

      if (barFillRef.current) {
        barFillRef.current.style.transform = `scaleX(${fillStage.toFixed(4)})`;
      }
      if (countRef.current) {
        countRef.current.textContent = `${String(completedCount).padStart(2, '0')} / ${String(n).padStart(2, '0')} WORDS`;
      }
    };

    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);

  return (
    <section
      id="truth-wordwall"
      ref={secRef}
      aria-label="Clinical Manifesto"
      className="light-section relative z-10 h-[240vh] bg-alabaster text-ink border-t border-ink/10"
    >
      {/* Sticky Full-Viewport Reading Stage */}
      <div className="sticky top-0 h-screen w-full flex flex-col justify-center overflow-hidden">
        <div className="max-w-[1100px] w-full mx-auto px-6 sm:px-12 flex flex-col justify-between h-full py-20 sm:py-24">
          {/* Top Hairline Eyebrow */}
          <div
            className="flex items-center justify-between border-b border-ink/12 pb-3.5 font-mono text-[10.5px] uppercase tracking-[0.2em] text-ink/45"
            dir="ltr"
          >
            <span>06 // CLINICAL MANIFESTO</span>
            <span>PINNED READING STAGE</span>
          </div>

          {/* Centered Bouncy-Spring Word-by-Word Manifesto */}
          <div className="my-auto py-8">
            <p className="mw-statement">
              {WORDS.map((tok, i) => (
                <span
                  key={i}
                  ref={(el) => {
                    wordRefs.current[i] = el;
                  }}
                  className={`mw-word${tok.accent ? ' is-accent' : ''}`}
                  style={{ transform: 'translate3d(0, 10px, 0) scale(0.95)' }}
                >
                  <span className="mw-word-ghost">{tok.text}</span>
                  <span className="mw-word-ink" aria-hidden="true">
                    {tok.text}
                  </span>
                </span>
              ))}
            </p>
          </div>

          {/* Minimal Bottom Scroll-Progress Hairline + Word Counter */}
          <div
            className="flex items-center justify-between gap-4 border-t border-ink/12 pt-4 font-mono text-[10px] uppercase tracking-[0.18em] text-ink/45"
            dir="ltr"
          >
            <div className="flex items-center gap-3.5">
              <div className="w-[120px] h-[2px] bg-ink/12 overflow-hidden">
                <div
                  ref={barFillRef}
                  className="h-full w-full bg-[#FF3B30] origin-left"
                  style={{ transform: 'scaleX(0)' }}
                />
              </div>
              <span className="tabular-nums">
                SCROLL TO FILL //{' '}
                <span ref={countRef} className="text-ink/75 font-semibold">
                  00 / {String(WORDS.length).padStart(2, '0')} WORDS
                </span>
              </span>
            </div>
            <span className="hidden sm:inline">ISCHA ARCHIVAL EDITION</span>
          </div>
        </div>
      </div>
    </section>
  );
}
