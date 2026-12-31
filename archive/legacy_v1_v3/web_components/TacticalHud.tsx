import React, { useEffect, useState } from 'react';

const SECTIONS = [
  { id: 'hero', label: '00 // OVERVIEW' },
  { id: 'problem', label: '01 // TIME IS MUSCLE' },
  { id: 'how-it-works', label: '02 // ADAPTIVE PROTOCOL' },
  { id: 'technology', label: '03 // 500HZ SIGNAL LAB' },
  { id: 'proof', label: '04 // CLINICAL BENCHMARK' },
  { id: 'economics', label: '05 // ACCESS & ECONOMICS' },
  { id: 'hardware', label: '06 // HARDWARE CAD' },
];

export default function TacticalHud() {
  const [scrollPct, setScrollPct] = useState(0);
  const [velocityPx, setVelocityPx] = useState(0);
  const [activeId, setActiveId] = useState('hero');
  const [isLightZone, setIsLightZone] = useState(false);

  useEffect(() => {
    let lastY = window.scrollY;
    let lastT = performance.now();
    let decayTimer: number | undefined;

    const onScroll = () => {
      const now = performance.now();
      const y = window.scrollY;
      const dt = Math.max(16, now - lastT);
      const vel = Math.min(999, Math.abs(((y - lastY) / dt) * 1000 * 0.25));
      lastY = y;
      lastT = now;

      const doc = document.documentElement;
      const max = doc.scrollHeight - window.innerHeight;
      setScrollPct(max > 0 ? Math.min(100, Math.max(0, (y / max) * 100)) : 0);
      setVelocityPx(Math.round(vel));

      if (decayTimer) window.clearTimeout(decayTimer);
      decayTimer = window.setTimeout(() => setVelocityPx(0), 140);

      // Detect if light monograph zone covers viewport bottom/corners
      const lightEl = document.getElementById('light-monograph-zone');
      if (lightEl) {
        const rect = lightEl.getBoundingClientRect();
        setIsLightZone(rect.top < window.innerHeight * 0.65 && rect.bottom > window.innerHeight * 0.2);
      }

      // Detect active section
      for (let i = SECTIONS.length - 1; i >= 0; i--) {
        const el = document.getElementById(SECTIONS[i].id);
        if (el && el.getBoundingClientRect().top <= window.innerHeight * 0.45) {
          setActiveId(SECTIONS[i].id);
          break;
        }
      }
    };

    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => {
      window.removeEventListener('scroll', onScroll);
      if (decayTimer) window.clearTimeout(decayTimer);
    };
  }, []);

  const isCrisis = activeId === 'problem';
  const current = SECTIONS.find((s) => s.id === activeId) ?? SECTIONS[0];
  const bracketColor = isCrisis
    ? 'border-[#FF3B30]'
    : isLightZone
      ? 'border-[#0B0F17]/25'
      : 'border-white/20';

  return (
    <>
      {/* Subtle 4-Column Engineering Axis Guide Lines */}
      <div
        aria-hidden="true"
        className="pointer-events-none fixed inset-0 z-0 max-w-[1440px] mx-auto px-6 sm:px-10"
      >
        <div className="grid grid-cols-4 h-full">
          {['01', '02', '03', '04'].map((ax) => (
            <div
              key={ax}
              className={`border-l h-full relative ${
                isLightZone ? 'border-[#0B0F17]/[0.04]' : 'border-white/[0.035]'
              }`}
            >
              <span
                className={`hidden md:block absolute top-20 left-2 tabular-clinical text-[9px] tracking-widest ${
                  isLightZone ? 'text-[#0B0F17]/[0.14]' : 'text-white/[0.12]'
                }`}
              >
                AXIS // {ax}
              </span>
            </div>
          ))}
        </div>
      </div>

      {/* 4 Tactical Corner Brackets + Bottom Live Scroll Physics HUD */}
      <div className="pointer-events-none fixed inset-0 z-40">
        <div className={`fixed top-18 left-3 w-3 h-3 border-t border-l transition-colors duration-300 ${bracketColor}`} />
        <div className={`fixed top-18 right-3 w-3 h-3 border-t border-r transition-colors duration-300 ${bracketColor}`} />
        <div className={`fixed bottom-3 left-3 w-3 h-3 border-b border-l transition-colors duration-300 ${bracketColor}`} />
        <div className={`fixed bottom-3 right-3 w-3 h-3 border-b border-r transition-colors duration-300 ${bracketColor}`} />

        {/* Bottom-Left Scroll Physics Readout */}
        <div
          className={`fixed bottom-4 left-6 hidden sm:flex items-center gap-3 px-2.5 py-1 rounded border backdrop-blur-sm tabular-clinical text-[10px] transition-colors duration-300 ${
            isLightZone
              ? 'bg-[#F4F5F7]/85 border-[#0B0F17]/15 text-[#0B0F17]'
              : 'bg-[#0B0F17]/85 border-white/12 text-[#F4F5F7]/75'
          }`}
        >
          <span className={isCrisis ? 'text-[#FF3B30] font-semibold' : 'text-[#10B981] font-semibold'}>
            SCR: {Math.round(scrollPct).toString().padStart(3, '0')}%
          </span>
          <span className="opacity-35">|</span>
          <span>VEL: {velocityPx.toString().padStart(3, '0')} PX/S</span>
        </div>

        {/* Bottom-Right Active Chapter Indicator */}
        <div
          className={`fixed bottom-4 right-6 hidden sm:flex items-center gap-2 px-2.5 py-1 rounded border backdrop-blur-sm tabular-clinical text-[10px] transition-colors duration-300 ${
            isLightZone
              ? 'bg-[#F4F5F7]/85 border-[#0B0F17]/15 text-[#0B0F17]'
              : 'bg-[#0B0F17]/85 border-white/12 text-[#F4F5F7]/75'
          }`}
        >
          <span className={`w-1.5 h-1.5 rounded-full ${isCrisis ? 'bg-[#FF3B30]' : 'bg-[#10B981]'}`} />
          <span>{current.label}</span>
        </div>
      </div>
    </>
  );
}
