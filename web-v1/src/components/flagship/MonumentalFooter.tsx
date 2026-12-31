import { useEffect, useRef, useState } from 'react';

const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));

const NAV_LINKS = [
  { href: '#hero-runway', label: 'Overview' },
  { href: '#time-is-muscle', label: 'Time is Muscle' },
  { href: '#clinical-case', label: 'Clinical Case' },
  { href: '#protocol', label: 'Protocol' },
  { href: '#ecglab', label: 'ECG Lab' },
  { href: '#benchmarks', label: 'Benchmarks' },
];

const WORDMARK_LETTERS = ['i', 's', 'c', 'h', 'a'];

export default function MonumentalFooter() {
  const footerRef = useRef<HTMLElement>(null);
  const specRefs = useRef<(HTMLDivElement | null)[]>([]);
  const ecgCanvasRef = useRef<HTMLCanvasElement>(null);

  // Interactive Magnetic Wordmark Refs
  const stageRef = useRef<HTMLDivElement>(null);
  const glyphRefs = useRef<(HTMLSpanElement | null)[]>([]);
  const gridLayerRef = useRef<HTMLDivElement>(null);
  const coordRef = useRef<HTMLDivElement>(null);
  const [pulseCount, setPulseCount] = useState(0);

  // Shared refs between magnetic wordmark and live ECG strip
  const alertHoverRef = useRef(false);
  const spikeBoostRef = useRef(0);
  const dominoImpulsesRef = useRef<number[]>([0, 0, 0, 0, 0, 0]);

  // 1. Scroll-driven micro-parallax for the 3 Paper-Cutout Clinical Specimens (unchanged layout!)
  useEffect(() => {
    const footer = footerRef.current;
    if (!footer) return;

    let smoothP = 0.5;
    let inited = false;
    let raf = 0;

    const baseRots = [-1.4, 0.6, 1.2];
    const yDepths = [-14, 10, -16];

    const tick = () => {
      raf = requestAnimationFrame(tick);

      const r = footer.getBoundingClientRect();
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
      const isDesktop = window.innerWidth >= 768;

      for (let i = 0; i < 3; i++) {
        const el = specRefs.current[i];
        if (!el) continue;
        const hovered = el.dataset.hover === '1';
        if (!isDesktop) {
          el.style.transform = hovered ? 'translate3d(0, -4px, 0) rotate(0deg)' : 'translate3d(0, 0, 0) rotate(0deg)';
          continue;
        }
        const ty = centered * yDepths[i] + (hovered ? -6 : 0);
        const rot = hovered ? 0 : baseRots[i] + centered * (i === 1 ? -0.9 : 0.9);
        el.style.transform = `translate3d(0, ${ty.toFixed(1)}px, 0) rotate(${rot.toFixed(2)}deg)`;
      }
    };

    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);

  // 2. Dedicated 48px Live Animated #FF3B30 ECG Heartbeat Strip (surges with R-Peak spike on wordmark click!)
  useEffect(() => {
    const canvas = ecgCanvasRef.current;
    const footer = footerRef.current;
    if (!canvas || !footer) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let visible = false;
    const io = new IntersectionObserver(
      (entries) => {
        visible = entries[0].isIntersecting;
      },
      { rootMargin: '120px 0px' }
    );
    io.observe(footer);

    let phase = 0;
    let alertMix = 0;
    let prev = performance.now();
    let raf = 0;

    const sampleEcg = (p: number, alert: number, spike: number) => {
      let y = 0;
      const rAmp = 0.92 + spike * 0.52;
      if (p > 0.14 && p < 0.23) {
        y = -0.14 * Math.sin(((p - 0.14) / 0.09) * Math.PI);
      } else if (p >= 0.30 && p < 0.33) {
        y = 0.18 + spike * 0.12;
      } else if (p >= 0.33 && p < 0.37) {
        y = -rAmp * Math.sin(((p - 0.33) / 0.04) * Math.PI);
      } else if (p >= 0.37 && p < 0.41) {
        y = 0.24 * (1 - alert * 0.55);
      } else if (p >= 0.41 && p < 0.53) {
        y = -(alert * 0.38 + spike * 0.28) * Math.sin(((p - 0.41) / 0.12) * Math.PI);
      } else if (p >= 0.53 && p < 0.70) {
        y = -(0.22 + alert * 0.18 + spike * 0.14) * Math.sin(((p - 0.53) / 0.17) * Math.PI);
      }
      return y;
    };

    const draw = (now: number) => {
      raf = requestAnimationFrame(draw);
      const dt = Math.min(0.05, Math.max(0, (now - prev) / 1000));
      prev = now;
      if (!visible) return;

      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const cssW = canvas.clientWidth || 1000;
      const cssH = canvas.clientHeight || 48;
      const cw = Math.round(cssW * dpr);
      const ch = Math.round(cssH * dpr);
      if (canvas.width !== cw || canvas.height !== ch) {
        canvas.width = cw;
        canvas.height = ch;
      }

      const targetAlert = alertHoverRef.current ? 1 : 0;
      alertMix += (targetAlert - alertMix) * (1 - Math.exp(-5 * dt));
      spikeBoostRef.current = Math.max(0, spikeBoostRef.current - dt * 1.35);
      const spike = spikeBoostRef.current;

      phase += dt * (0.42 + alertMix * 0.28 + spike * 0.65);

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cssW, cssH);

      const midY = cssH * 0.60;
      ctx.strokeStyle = 'rgba(11, 15, 23, 0.10)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, midY);
      ctx.lineTo(cssW, midY);
      ctx.stroke();

      const headX = ((phase * 0.42) % 1) * cssW;
      const cycles = Math.max(3, cssW / 240);
      const amp = cssH * 0.37;

      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.lineWidth = 1.75 + spike * 0.7;

      const step = 3;
      let headY = midY;
      ctx.beginPath();
      for (let x = 0; x <= cssW; x += step) {
        const p = (((x / cssW) * cycles - phase * 0.18) % 1 + 1) % 1;
        const y = midY + sampleEcg(p, alertMix, spike) * amp;
        if (Math.abs(x - headX) <= step) headY = y;
        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      const grad = ctx.createLinearGradient(0, 0, cssW, 0);
      grad.addColorStop(0, 'rgba(255, 59, 48, 0.18)');
      grad.addColorStop(clamp(headX / cssW, 0.02, 0.98), 'rgba(255, 59, 48, 0.98)');
      grad.addColorStop(clamp(headX / cssW + 0.03, 0.03, 1), 'rgba(255, 59, 48, 0.14)');
      ctx.strokeStyle = grad;
      ctx.stroke();

      ctx.fillStyle = `rgba(255, 59, 48, ${(0.24 + spike * 0.25).toFixed(2)})`;
      ctx.beginPath();
      ctx.arc(headX, headY, 6.5 + spike * 3.5, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#FF3B30';
      ctx.beginPath();
      ctx.arc(headX, headY, 2.6 + spike * 0.9, 0, Math.PI * 2);
      ctx.fill();
    };

    raf = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(raf);
      io.disconnect();
    };
  }, []);

  // 3. Interactive Magnetic Spring Physics (stiffness: 220, damping: 14) + Cursor 45° Blueprint Grid
  useEffect(() => {
    const stage = stageRef.current;
    if (!stage) return;

    const STIFF = 220;
    const DAMP = 14;
    const COUNT = 6; // [brandMark, i, s, c, h, a]

    const springs = Array.from({ length: COUNT }, () => ({
      y: 0,
      vy: 0,
      s: 1,
      vs: 0,
      r: 0,
      vr: 0,
    }));

    const ptr = {
      active: false,
      x: 0,
      y: 0,
      sx: 0,
      sy: 0,
      op: 0,
    };

    const onMove = (e: PointerEvent) => {
      const rect = stage.getBoundingClientRect();
      ptr.x = e.clientX - rect.left;
      ptr.y = e.clientY - rect.top;
      ptr.active = true;
      alertHoverRef.current = true;
    };

    const onLeave = () => {
      ptr.active = false;
      alertHoverRef.current = false;
    };

    stage.addEventListener('pointermove', onMove, { passive: true });
    stage.addEventListener('pointerenter', onMove, { passive: true });
    stage.addEventListener('pointerleave', onLeave, { passive: true });

    let prev = performance.now();
    let raf = 0;

    const tick = (now: number) => {
      raf = requestAnimationFrame(tick);
      const dt = Math.min(0.032, Math.max(0.004, (now - prev) / 1000));
      prev = now;

      const stageRect = stage.getBoundingClientRect();
      const vh = window.innerHeight || 800;
      if (stageRect.bottom < -220 || stageRect.top > vh + 220) return;

      // Smooth cursor blueprint mask & coordinate readout
      ptr.sx += (ptr.x - ptr.sx) * 0.16;
      ptr.sy += (ptr.y - ptr.sy) * 0.16;
      ptr.op += ((ptr.active ? 1 : 0) - ptr.op) * 0.12;

      if (gridLayerRef.current) {
        gridLayerRef.current.style.opacity = ptr.op.toFixed(3);
        gridLayerRef.current.style.maskImage = `radial-gradient(circle 220px at ${ptr.sx.toFixed(1)}px ${ptr.sy.toFixed(1)}px, rgba(0,0,0,1) 0%, rgba(0,0,0,0) 100%)`;
        gridLayerRef.current.style.webkitMaskImage = gridLayerRef.current.style.maskImage;
      }
      if (coordRef.current) {
        coordRef.current.style.opacity = ptr.op.toFixed(3);
        const cx = clamp(ptr.sx, 90, Math.max(90, stageRect.width - 90));
        const cy = clamp(ptr.sy - 26, 12, Math.max(12, stageRect.height - 24));
        coordRef.current.style.transform = `translate3d(${cx.toFixed(1)}px, ${cy.toFixed(1)}px, 0) translateX(-50%)`;
      }

      // Find closest glyph for direct vermilion + wireframe highlight
      let hotIdx = -1;
      let minDist = Infinity;

      for (let i = 0; i < COUNT; i++) {
        const el = glyphRefs.current[i];
        if (!el) continue;
        const gr = el.getBoundingClientRect();
        const centerX = gr.left - stageRect.left + gr.width * 0.5;
        const dist = Math.abs(ptr.sx - centerX);
        if (ptr.active && dist < minDist && dist < gr.width * 0.65) {
          minDist = dist;
          hotIdx = i;
        }
      }

      for (let i = 0; i < COUNT; i++) {
        const el = glyphRefs.current[i];
        if (!el) continue;
        const sp = springs[i];

        // Consume any queued domino click impulse
        if (dominoImpulsesRef.current[i] !== 0) {
          sp.vy += dominoImpulsesRef.current[i];
          sp.vs += 1.6;
          sp.vr += (i % 2 === 0 ? -1 : 1) * 34;
          dominoImpulsesRef.current[i] = 0;
        }

        let targetY = 0;
        let targetS = 1;
        let targetR = 0;

        if (ptr.active) {
          const gr = el.getBoundingClientRect();
          const centerX = gr.left - stageRect.left + gr.width * 0.5;
          const dx = ptr.sx - centerX;
          const radius = Math.max(180, stageRect.width * 0.24);
          const falloff = Math.exp(-Math.pow(dx / radius, 2) * 2.4);

          targetY = -16 * falloff;
          targetS = 1 + 0.07 * falloff;
          targetR = clamp((dx / radius) * 4.5, -4.5, 4.5) * falloff;
        }

        const ay = (targetY - sp.y) * STIFF - sp.vy * DAMP;
        const as = (targetS - sp.s) * STIFF - sp.vs * DAMP;
        const ar = (targetR - sp.r) * STIFF - sp.vr * DAMP;

        sp.vy += ay * dt;
        sp.y += sp.vy * dt;
        sp.vs += as * dt;
        sp.s += sp.vs * dt;
        sp.vr += ar * dt;
        sp.r += sp.vr * dt;

        el.classList.toggle('is-hot', i === hotIdx && i > 0);
        el.style.transform = `translate3d(0, ${sp.y.toFixed(2)}px, 0) scale(${sp.s.toFixed(4)}) rotate(${sp.r.toFixed(2)}deg)`;
      }
    };

    raf = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(raf);
      stage.removeEventListener('pointermove', onMove);
      stage.removeEventListener('pointerenter', onMove);
      stage.removeEventListener('pointerleave', onLeave);
    };
  }, []);

  // Domino Cardiac Pulse on Click / Tap (65ms left-to-right stagger + V2 ring + ECG R-Peak surge)
  const triggerDominoPulse = () => {
    spikeBoostRef.current = 1.0;
    setPulseCount((c) => c + 1);
    for (let i = 0; i < 6; i++) {
      setTimeout(() => {
        dominoImpulsesRef.current[i] = -230;
      }, i * 65);
    }
  };

  return (
    <footer
      id="footer"
      ref={footerRef}
      className="light-section relative z-20 bg-stonewarm text-ink pt-20 pb-10 -mt-7"
    >
      {/* Full-Width Multi-Layer Hand-Torn / Deckle Archival Paper-Cutout Seam */}
      <div className="deckle-seam-wrap" aria-hidden="true">
        {/* Back 2-ply torn paper fiber sliver (#F9F8F4, offset by 4px) */}
        <svg
          viewBox="0 0 1440 40"
          preserveAspectRatio="none"
          className="absolute inset-0 w-full h-full"
          style={{ transform: 'translateY(-4px)' }}
        >
          <path
            d="M0,40 L0,18 C36,11 64,22 104,15 C148,7 192,21 242,14 C290,8 336,23 386,15 C436,7 484,20 534,13 C582,6 632,22 686,14 C736,7 788,21 838,14 C890,6 942,20 996,13 C1048,6 1098,22 1152,15 C1202,8 1254,21 1304,14 C1352,8 1396,19 1440,13 L1440,40 Z"
            fill="#F9F8F4"
          />
        </svg>
        {/* Front warm stone deckle edge (#ECEAE4) with realistic upward paper shadow */}
        <svg
          viewBox="0 0 1440 40"
          preserveAspectRatio="none"
          className="deckle-seam-front absolute inset-0 w-full h-full"
        >
          <path
            d="M0,40 L0,21 C42,14 78,24 122,17 C168,10 212,23 262,16 C312,9 358,24 410,17 C458,11 506,23 558,15 C608,8 656,23 708,16 C758,9 808,22 862,15 C914,8 966,22 1018,15 C1068,9 1118,23 1172,16 C1222,10 1274,23 1326,16 C1370,11 1406,21 1440,16 L1440,40 Z"
            fill="#ECEAE4"
          />
        </svg>
      </div>

      <div className="max-w-[1240px] mx-auto px-6 sm:px-10">
        {/* Row A — Clean Clinical Archive Header */}
        <div className="grid grid-cols-1 md:grid-cols-12 gap-10 pb-12 border-b border-ink/12">
          <div className="md:col-span-5 space-y-4">
            <div
              className="inline-flex items-center gap-2 font-mono text-[10.5px] uppercase tracking-[0.16em] text-ink/75"
              dir="ltr"
            >
              <span className="w-1.5 h-1.5 rounded-full bg-[#10B981] shrink-0"></span>
              <span>ARCHIVE SPECIMEN // ESP32-S3 OFFLINE</span>
            </div>
            <p className="text-[12.5px] text-ink/60 max-w-md leading-relaxed" data-i18n="f_disc">
              Clinical Disclaimer: ischa is an educational research prototype and early screening decision-support tool. It is not a cleared medical device and does not replace hospital 12-lead ECG diagnosis, troponin testing, or emergency medical care.
            </p>
          </div>

          <div className="md:col-span-3">
            <div className="font-mono text-[10px] uppercase tracking-[0.18em] text-ink/40 mb-3" dir="ltr">
              NAVIGATION
            </div>
            <nav className="grid grid-cols-2 gap-x-6 gap-y-2.5 text-[13.5px] font-medium text-ink/75" aria-label="Footer Navigation">
              {NAV_LINKS.map((item) => (
                <a
                  key={item.href}
                  href={item.href}
                  className="hover:text-[#FF3B30] transition-colors"
                >
                  {item.label}
                </a>
              ))}
            </nav>
          </div>

          <div className="md:col-span-4 md:text-right">
            <div className="font-mono text-[10px] uppercase tracking-[0.18em] text-ink/40 mb-3" dir="ltr">
              RESOURCES
            </div>
            <div className="space-y-2 font-mono text-[12px]" dir="ltr">
              <a
                href="https://ischa.vercel.app"
                target="_blank"
                rel="noopener"
                className="block text-ink/80 hover:text-[#FF3B30] transition-colors"
              >
                ischa.vercel.app ↗
              </a>
              <a
                href="https://github.com/omartantawy360/AMI-project"
                target="_blank"
                rel="noopener"
                className="block text-ink/80 hover:text-[#FF3B30] transition-colors"
              >
                github.com/omartantawy360/AMI-project ↗
              </a>
            </div>
          </div>
        </div>

        {/* Row B — 3 Clean Paper-Cutout Clinical Specimens (Intact) */}
        <div
          className="grid grid-cols-1 md:grid-cols-3 gap-8 lg:gap-10 py-14 items-stretch"
          dir="ltr"
        >
          {/* Specimen 01 — Thermal ECG Paper Strip */}
          <div
            ref={(el) => {
              specRefs.current[0] = el;
            }}
            onPointerEnter={(e) => {
              e.currentTarget.dataset.hover = '1';
            }}
            onPointerLeave={(e) => {
              e.currentTarget.dataset.hover = '0';
            }}
            className="specimen-wrap"
          >
            <div className="specimen-micro-serrated specimen-ecg-grid h-full p-6 border-x border-vermilion/15 flex flex-col justify-between">
              <div className="flex items-center justify-between font-mono text-[10px] uppercase tracking-[0.14em] text-ink/55">
                <span>SPECIMEN 01</span>
                <span className="text-[#FF3B30] font-semibold">500 HZ // V2 LOCKED</span>
              </div>

              <div className="h-20 my-4 flex items-center overflow-hidden">
                <svg viewBox="0 0 260 54" className="w-full h-16" fill="none" aria-hidden="true">
                  <g className="live-ecg-scroll">
                    <path
                      d="M0 34 L34 34 L42 28 L49 34 L60 34 L64 40 L71 8 L77 42 L84 18 C96 15 108 16 119 25 L128 34 L174 34 L182 28 L189 34 L200 34 L204 40 L211 8 L217 42 L224 18 C236 15 248 16 259 25 L268 34 L314 34 L322 28 L329 34 L340 34 L344 40 L351 8 L357 42 L364 18 C376 15 388 16 399 25 L408 34 L454 34 L462 28 L469 34 L480 34 L484 40 L491 8 L497 42 L504 18 C516 15 520 16 520 20"
                      stroke="#FF3B30"
                      strokeWidth="2.1"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </g>
                </svg>
              </div>

              <div className="flex items-center justify-between font-mono text-[9.5px] uppercase tracking-[0.12em] text-ink/50 border-t border-vermilion/15 pt-3">
                <span>THERMAL ROLL 25 MM/S</span>
                <span>ANTERIOR ST-ELEV</span>
              </div>
            </div>
          </div>

          {/* Specimen 02 — Die-Cut Hardware Spec Tag */}
          <div
            ref={(el) => {
              specRefs.current[1] = el;
            }}
            onPointerEnter={(e) => {
              e.currentTarget.dataset.hover = '1';
            }}
            onPointerLeave={(e) => {
              e.currentTarget.dataset.hover = '0';
            }}
            className="specimen-wrap"
          >
            <div className="specimen-notched h-full bg-[#F7F5EF] border border-ink/14 p-6 flex flex-col justify-between">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2.5">
                  <span
                    className="w-3 h-3 rounded-full bg-[#ECEAE4] border border-ink/20 shadow-inner inline-block shrink-0"
                    aria-hidden="true"
                  />
                  <span className="font-mono text-[10px] uppercase tracking-[0.14em] text-ink/55">
                    SPECIMEN 02 // EDGE TAG
                  </span>
                </div>
                <span className="font-mono text-[10px] text-[#FF3B30] font-semibold">CG-01</span>
              </div>

              <div className="my-6">
                <div className="font-['Space_Grotesk',sans-serif] text-[16px] font-semibold tracking-[-0.01em] text-[#0B0F17]">
                  ESP32-S3 INT8 · 324 KB
                </div>
                <div className="font-mono text-[12.5px] font-semibold tracking-[0.04em] text-ink/70 mt-1.5">
                  ZERO CLOUD
                </div>
              </div>

              <div className="flex items-center justify-between font-mono text-[9.5px] uppercase tracking-[0.12em] text-ink/50 border-t border-ink/12 pt-3">
                <span>ON-DEVICE TFLITE</span>
                <span className="text-ink/75 font-semibold">$45–$65 BOM</span>
              </div>
            </div>
          </div>

          {/* Specimen 03 — Perforated Clinical Verification Stamp */}
          <div
            ref={(el) => {
              specRefs.current[2] = el;
            }}
            onPointerEnter={(e) => {
              e.currentTarget.dataset.hover = '1';
            }}
            onPointerLeave={(e) => {
              e.currentTarget.dataset.hover = '0';
            }}
            className="specimen-wrap"
          >
            <div className="h-full bg-[#FAF9F5] border border-ink/12 p-6 flex flex-col justify-between">
              <div className="flex items-center justify-between font-mono text-[10px] uppercase tracking-[0.14em] text-ink/55">
                <span>SPECIMEN 03 // STAMP</span>
                <span className="text-[#10B981] font-semibold">VERIFIED</span>
              </div>

              <div className="my-4 border border-dashed border-ink/15 px-4 py-4 text-center flex flex-col items-center justify-center gap-1">
                <div className="font-mono text-[10px] uppercase tracking-[0.18em] text-ink/55">
                  PTB-XL FOLD 10
                </div>
                <div className="font-['Space_Grotesk',sans-serif] text-[26px] font-bold tracking-[-0.03em] text-[#FF3B30] leading-tight">
                  97.86% AUROC
                </div>
                <div className="font-mono text-[11px] uppercase tracking-[0.16em] text-[#10B981] font-semibold">
                  56/56 PASS
                </div>
              </div>

              <div className="flex items-center justify-between font-mono text-[9.5px] uppercase tracking-[0.12em] text-ink/50 border-t border-ink/12 pt-3">
                <span>ZERO-LEAKAGE SPLIT</span>
                <span>21,799 RECORDS</span>
              </div>
            </div>
          </div>
        </div>

        {/* Row C — Live ECG Trace Lane + Sculpted Interactive Magnetic Spring ischa Wordmark */}
        <div className="pt-2 pb-8 sm:pb-12">
          {/* Dedicated 48px Live Animated #FF3B30 ECG Trace Lane */}
          <div className="w-full h-12 mt-2 mb-4" aria-hidden="true">
            <canvas ref={ecgCanvasRef} className="w-full h-full block" />
          </div>

          {/* Interactive Magnetic Wordmark Stage with Cursor-Tracking 45° Architectural Blueprint Grid */}
          <div
            ref={stageRef}
            onClick={triggerDominoPulse}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                triggerDominoPulse();
              }
            }}
            role="button"
            tabIndex={0}
            aria-label="ischa interactive wordmark — hover for magnetic wave or click to trigger cardiac pulse"
            className="relative w-full py-6 sm:py-8 flex items-center justify-center overflow-hidden cursor-pointer select-none"
            dir="ltr"
          >
            {/* Cursor-Masked 45° Architectural Blueprint Drafting Grid (Full-Circle Intro Callback) */}
            <div
              ref={gridLayerRef}
              aria-hidden="true"
              className="absolute inset-0 pointer-events-none"
              style={{
                opacity: 0,
                backgroundImage:
                  'linear-gradient(rgba(11,15,23,0.08) 1px, transparent 1px), linear-gradient(90deg, rgba(11,15,23,0.08) 1px, transparent 1px), repeating-linear-gradient(-45deg, rgba(11,15,23,0.08) 0px, rgba(11,15,23,0.08) 1px, transparent 1px, transparent 42px)',
                backgroundSize: '28px 28px, 28px 28px, 100% 100%',
              }}
            />

            {/* Floating Cursor Coordinate Readout */}
            <div
              ref={coordRef}
              aria-hidden="true"
              className="hidden sm:block absolute top-0 left-0 z-10 pointer-events-none font-mono text-[9.5px] uppercase tracking-[0.16em] text-ink/55 whitespace-nowrap"
              style={{ opacity: 0 }}
            >
              AXIS 45.0° // CLICK TO PULSE
            </div>

            {/* Sculpted Magnetic Lockup (~86% container width, tight -0.055em tracking) */}
            <div className="relative z-[2] w-full max-w-[92%] sm:max-w-[86%] mx-auto flex items-center justify-center gap-3 sm:gap-7">
              {/* Solid -45° Brand Mark (Independent Spring Element 0) */}
              <span
                ref={(el) => {
                  glyphRefs.current[0] = el;
                }}
                className="mag-glyph-wrap shrink-0"
              >
                <svg
                  viewBox="0 0 100 100"
                  className="w-[clamp(3.6rem,12.5vw,11.2rem)] h-[clamp(3.6rem,12.5vw,11.2rem)] overflow-visible"
                  fill="none"
                  aria-hidden="true"
                >
                  <rect x="-0.6" y="40.35" width="58" height="19" rx="9.5" transform="rotate(-45 28.4 49.85)" fill="#0B0F17" />
                  <rect x="19.4" y="60.35" width="58" height="19" rx="9.5" transform="rotate(-45 48.4 69.85)" fill="#0B0F17" />
                  {pulseCount > 0 && (
                    <circle
                      key={pulseCount}
                      cx="83.4"
                      cy="18.35"
                      r="11.5"
                      fill="none"
                      stroke="#FF3B30"
                      strokeWidth="2.5"
                      className="v2-domino-pulse"
                    />
                  )}
                  <circle cx="83.4" cy="18.35" r="11.5" fill="#FF3B30" />
                </svg>
              </span>

              {/* 5 Independent Magnetic Spring Letters (i · s · c · h · a) */}
              <div className="inline-flex items-baseline">
                {WORDMARK_LETTERS.map((ch, idx) => (
                  <span
                    key={ch}
                    ref={(el) => {
                      glyphRefs.current[idx + 1] = el;
                    }}
                    className="mag-glyph-wrap"
                  >
                    <span className="mag-glyph-wire" aria-hidden="true">
                      {ch}
                    </span>
                    <span className="mag-glyph-solid">{ch}</span>
                  </span>
                ))}
              </div>
            </div>
          </div>
        </div>

        {/* Bottom Colophon */}
        <div className="pt-5 border-t border-ink/12 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2 font-mono text-[10.5px] text-ink/50">
          <div>© 2026 ischa (CardioGuard Band) • Edge-AI AMI Screening Prototype</div>
          <div dir="ltr">IS025M ARCHIVAL MONOGRAPH // 500 HZ</div>
        </div>
      </div>
    </footer>
  );
}
