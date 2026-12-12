export default function BlueprintIntro() {
  return (
      <div id="intro-overlay" dir="ltr" aria-label="ischa Brand Architecture Intro">
          {/* 6 Vertical Venetian Curtain Columns with Blueprint Grid */}
          <div className="absolute inset-0 grid grid-cols-6 pointer-events-none">
            <div className="curtain-col" style={{ transitionDelay: '0ms' }}></div>
            <div className="curtain-col" style={{ transitionDelay: '55ms' }}></div>
            <div className="curtain-col" style={{ transitionDelay: '110ms' }}></div>
            <div className="curtain-col" style={{ transitionDelay: '165ms' }}></div>
            <div className="curtain-col" style={{ transitionDelay: '220ms' }}></div>
            <div className="curtain-col" style={{ transitionDelay: '275ms' }}></div>
          </div>

          <div id="intro-content" className="relative z-10 w-full h-full flex flex-col items-center justify-between px-6 py-7 sm:px-10 sm:py-9">
            {/* Corner L-Brackets */}
            <span className="pointer-events-none absolute top-4 left-4 w-3.5 h-3.5 border-t border-l border-white/20"></span>
            <span className="pointer-events-none absolute top-4 right-4 w-3.5 h-3.5 border-t border-r border-white/20"></span>
            <span className="pointer-events-none absolute bottom-4 left-4 w-3.5 h-3.5 border-b border-l border-white/20"></span>
            <span className="pointer-events-none absolute bottom-4 right-4 w-3.5 h-3.5 border-b border-r border-white/20"></span>

            {/* Top Video-Exact HUD */}
            <div className="w-full max-w-[1440px] flex items-center justify-between gap-4 font-mono text-[10px] sm:text-[11px] tracking-[0.18em] text-white/45">
              <span>ISCHA // EDGE-AI AMI SCREENING</span>
              <div className="flex items-center gap-4">
                <span className="hidden sm:inline tabular-nums">01 // BRAND ARCHITECTURE &nbsp; <strong id="intro-timecode" className="text-white/75 font-medium">00:00:00</strong></span>
                <button id="skip-intro" type="button" className="px-3.5 py-1.5 rounded-full border border-white/15 text-white/75 hover:text-white hover:border-vermilion transition-colors">
                  SKIP / تخطي →
                </button>
              </div>
            </div>

            {/* Center Video-Exact Blueprint Construction & Lockup Rig */}
            <div className="relative w-full max-w-[760px] flex items-center justify-center">
              <svg viewBox="0 0 720 340" fill="none" className="w-full h-auto overflow-visible">
                {/* Construction Guides (Draw in Phase 1, Fade out Phase 4) */}
                <g stroke="rgba(255,255,255,0.22)" strokeWidth="1">
                  {/* Horizontal & Vertical Axis */}
                  <line x1="90" y1="170" x2="630" y2="170" className="wf-line" />
                  <line x1="360" y1="22" x2="360" y2="318" className="wf-line" style={{ transitionDelay: '60ms' }} />
                  {/* Primary 45° Diagonal Tracks (Upper-Right to Lower-Left) */}
                  <line x1="215" y1="315" x2="505" y2="25" stroke="rgba(255,255,255,0.42)" className="wf-line" style={{ transitionDelay: '90ms' }} />
                  <line x1="196" y1="296" x2="486" y2="6" stroke="rgba(255,255,255,0.20)" className="wf-line" style={{ transitionDelay: '120ms' }} />
                  <line x1="234" y1="334" x2="524" y2="44" stroke="rgba(255,255,255,0.20)" className="wf-line" style={{ transitionDelay: '150ms' }} />
                  <line x1="270" y1="292" x2="465" y2="97" stroke="rgba(255,255,255,0.28)" className="wf-line" style={{ transitionDelay: '180ms' }} />
                  {/* Counter -45° Cross-Calibration Lines */}
                  <line x1="225" y1="35" x2="495" y2="305" stroke="rgba(255,255,255,0.16)" className="wf-line" style={{ transitionDelay: '140ms' }} />
                  <line x1="265" y1="110" x2="455" y2="300" stroke="rgba(255,255,255,0.12)" className="wf-line" style={{ transitionDelay: '200ms' }} />
                </g>

                {/* Target Wireframe Circle for V2 Escalation Node */}
                <circle cx="406" cy="134" r="12.5" stroke="rgba(255,255,255,0.42)" strokeWidth="1" className="wf-ring-guide" />

                {/* Technical Blueprint Callouts (Matches 00:00 – 00:02 of Video) */}
                <g fontFamily="JetBrains Mono, monospace" fontSize="10.5" letterSpacing="1.4">
                  <text x="424" y="102" fill="rgba(255,255,255,0.68)" className="wf-callout-1">AXIS 45.0° // LEAD I + LEAD II</text>
                  <text x="424" y="118" fill="#FF3B30" className="wf-callout-2">V2 ESCALATION NODE</text>
                </g>

                {/* Solid Logo Mark Group (Centered during P1–P3, Slides Left at P4) */}
                <g className="wf-mark-group">
                  <g className="wf-cap">
                    <rect x="322" y="156" width="58" height="19" rx="9.5" transform="rotate(-45 351 165.5)" fill="#F4F5F7" />
                  </g>
                  <g className="wf-cap wf-cap-2">
                    <rect x="342" y="176" width="58" height="19" rx="9.5" transform="rotate(-45 371 185.5)" fill="#F4F5F7" />
                  </g>
                  <circle cx="406" cy="134" r="11.5" fill="none" stroke="#FF3B30" strokeWidth="2" className="wf-pulse-ring" />
                  <circle cx="406" cy="134" r="11.5" fill="#FF3B30" className="wf-dot" />
                </g>

                {/* Wordmark Lockup (Appears at P4 beside shifted mark) */}
                <text x="314" y="198" fill="#FFFFFF" fontFamily="Space Grotesk, sans-serif" fontWeight="700" fontSize="92" letterSpacing="-4" className="wf-wordmark">ischa</text>
              </svg>
            </div>

            {/* Bottom Status Line */}
            <div className="w-full max-w-[1440px] flex items-center justify-between font-mono text-[10px] tracking-[0.18em] text-white/40 tabular-nums">
              <span>ESP32-S3 INT8 • 589 KB • 500 HZ ZERO-PHASE</span>
              <span id="intro-pct" className="text-vermilion font-semibold">00%</span>
            </div>
          </div>
        </div>
  );
}
