import { useCallback, useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { useLanguage } from '../../i18n/LanguageContext';
import {
  BRAND,
  MARK,
  MARK_DOT,
  MARK_PILL_1,
  MARK_PILL_2,
} from './IschaLogo';
import { INTRO_FLAG } from './IntroContext';

const EASE_SNAP = [0.85, 0, 0.15, 1] as const;

/** Timeline (seconds): 0-1.2 wireframe, 1.2-2.0 lock-in, 2.0-2.75 wordmark, 2.75-3.25 curtain. */
const T_WORDMARK = 2.0;
const T_LEAVE = 2.75;

interface IntroSplashProps {
  /** 'playing' keeps the splash lockup mounted; 'handoff' lets the navbar take over via layoutId. */
  phase: 'playing' | 'handoff';
  onHandoff: () => void;
  onDone: () => void;
}

/** 1px construction guides, drawn inside the 45deg rotated mark frame (units = mark units). */
function Wireframe() {
  const top2 = MARK_PILL_2.y;
  const bot1 = MARK_PILL_1.y + MARK.h;
  const half = MARK.gap / 2;
  const outer = half + MARK.w / 2;
  const L = 150;
  const lines: { d: string; delay: number }[] = [
    // pill axes
    { d: `M ${-half} ${-L} L ${-half} ${L}`, delay: 0 },
    { d: `M ${half} ${-L} L ${half} ${L}`, delay: 0.05 },
    // outer tangents
    { d: `M ${-outer} ${-L * 0.6} L ${-outer} ${L * 0.6}`, delay: 0.1 },
    { d: `M ${outer} ${-L * 0.6} L ${outer} ${L * 0.6}`, delay: 0.15 },
    // cross guides: capsule ends + V2 dot
    { d: `M ${-L * 0.6} ${top2} L ${L * 0.6} ${top2}`, delay: 0.2 },
    { d: `M ${-L * 0.6} ${bot1} L ${L * 0.6} ${bot1}`, delay: 0.25 },
    { d: `M ${-L * 0.5} ${MARK_DOT.cy} L ${L * 0.5} ${MARK_DOT.cy}`, delay: 0.3 },
  ];
  return (
    <motion.svg
      aria-hidden="true"
      viewBox="-160 -160 320 320"
      fill="none"
      className="absolute pointer-events-none"
      style={{
        width: 'calc(var(--u) * 5)',
        height: 'calc(var(--u) * 5)',
        left: 'calc(var(--u) / 2)',
        top: '50%',
        translate: '-50% -50%',
      }}
      initial={{ opacity: 1 }}
      animate={{ opacity: 0 }}
      transition={{ delay: T_WORDMARK, duration: 0.4, ease: 'easeOut' }}
    >
      {/* global 45deg datum (\) and crosshair */}
      <motion.path
        d="M -150 -150 L 150 150"
        stroke={BRAND.stainless}
        strokeWidth={1}
        vectorEffect="non-scaling-stroke"
        initial={{ pathLength: 0 }}
        animate={{ pathLength: 1 }}
        transition={{ duration: 0.9, delay: 0.1, ease: EASE_SNAP }}
      />
      <motion.path
        d="M -150 0 L 150 0"
        stroke={BRAND.stainless}
        strokeOpacity={0.6}
        strokeWidth={1}
        vectorEffect="non-scaling-stroke"
        initial={{ pathLength: 0 }}
        animate={{ pathLength: 1 }}
        transition={{ duration: 0.8, delay: 0.2, ease: EASE_SNAP }}
      />
      <g transform="rotate(45)">
        <g transform={`translate(0 ${MARK.shiftY})`}>
          {lines.map((l, i) => (
            <motion.path
              key={i}
              d={l.d}
              stroke={BRAND.sterile}
              strokeOpacity={i < 2 ? 0.85 : 0.45}
              strokeWidth={1}
              vectorEffect="non-scaling-stroke"
              initial={{ pathLength: 0 }}
              animate={{ pathLength: 1 }}
              transition={{ duration: 0.85, delay: 0.08 + l.delay, ease: EASE_SNAP }}
            />
          ))}
          <motion.circle
            cx={MARK_DOT.cx}
            cy={MARK_DOT.cy}
            r={MARK.dotR + 2.5}
            stroke={BRAND.vermilion}
            strokeWidth={1}
            vectorEffect="non-scaling-stroke"
            initial={{ pathLength: 0 }}
            animate={{ pathLength: 1 }}
            transition={{ duration: 0.8, delay: 0.4, ease: EASE_SNAP }}
          />
        </g>
      </g>
    </motion.svg>
  );
}

function SplashLockup() {
  return (
    <motion.div
      layoutId="ischa-brand-mark"
      dir="ltr"
      className="flex items-center"
      style={{ gap: 'calc(var(--u) * 0.1)' }}
      exit={{ opacity: 0, transition: { duration: 0.35 } }}
    >
      <svg
        viewBox="-32 -32 64 64"
        fill="none"
        aria-label="ischa brand mark"
        role="img"
        style={{ width: 'var(--u)', height: 'var(--u)' }}
      >
        <g transform="rotate(45)">
          <g transform={`translate(0 ${MARK.shiftY})`}>
            <motion.g
              initial={{ y: 46, opacity: 0 }}
              animate={{ y: 0, opacity: 1 }}
              transition={{ delay: 1.2, duration: 0.6, ease: EASE_SNAP }}
            >
              <rect x={MARK_PILL_1.x} y={MARK_PILL_1.y} width={MARK.w} height={MARK.h} rx={MARK.w / 2} fill={BRAND.sterile} />
            </motion.g>
            <motion.g
              initial={{ y: 46, opacity: 0 }}
              animate={{ y: 0, opacity: 1 }}
              transition={{ delay: 1.35, duration: 0.6, ease: EASE_SNAP }}
            >
              <rect x={MARK_PILL_2.x} y={MARK_PILL_2.y} width={MARK.w} height={MARK.h} rx={MARK.w / 2} fill={BRAND.sterile} />
            </motion.g>
            <motion.g
              initial={{ y: -34, opacity: 0 }}
              animate={{ y: 0, opacity: 1 }}
              transition={{
                y: { type: 'spring', stiffness: 420, damping: 28, delay: 1.65 },
                opacity: { duration: 0.12, delay: 1.65 },
              }}
            >
              <circle cx={MARK_DOT.cx} cy={MARK_DOT.cy} r={MARK.dotR} fill={BRAND.vermilion} />
            </motion.g>
          </g>
        </g>
      </svg>
      {/* wordmark slides out from behind a clip-path mask */}
      <motion.span
        className="font-display font-bold lowercase leading-none"
        style={{ fontSize: 'calc(var(--u) * 0.82)', letterSpacing: '-0.045em', color: BRAND.sterile }}
        initial={{ clipPath: 'inset(0 100% 0 0)', x: -28 }}
        animate={{ clipPath: 'inset(0 0% 0 0)', x: 0 }}
        transition={{ delay: T_WORDMARK, duration: 0.65, ease: [0.16, 1, 0.3, 1] }}
      >
        ischa
      </motion.span>
    </motion.div>
  );
}

export default function IntroSplash({ phase, onHandoff, onDone }: IntroSplashProps) {
  const { t } = useLanguage();
  const [leaving, setLeaving] = useState(false);
  const [recentred, setRecentred] = useState(false);
  const skipped = useRef(false);
  const timers = useRef<number[]>([]);

  const leftRef = useRef(false);
  const startLeave = useCallback(() => {
    if (leftRef.current) return;
    leftRef.current = true;
    setLeaving(true);
    onHandoff();
  }, [onHandoff]);

  useEffect(() => {
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    timers.current.push(window.setTimeout(() => setRecentred(true), T_WORDMARK * 1000));
    timers.current.push(window.setTimeout(startLeave, T_LEAVE * 1000));
    return () => {
      document.body.style.overflow = prevOverflow;
      timers.current.forEach((id) => window.clearTimeout(id));
      timers.current = [];
    };
  }, [startLeave]);

  const finish = () => {
    try {
      window.sessionStorage.setItem(INTRO_FLAG, '1');
    } catch {
      /* private mode: ignore */
    }
    document.body.style.overflow = '';
    onDone();
  };

  const skip = () => {
    skipped.current = true;
    timers.current.forEach((id) => window.clearTimeout(id));
    startLeave();
  };

  return (
    <>
      {/* Obsidian curtain: fast vertical shutter wipe upward */}
      <motion.div
        aria-hidden="true"
        className="fixed inset-0 z-[40] bg-[#0B0F17] ischa-grid"
        initial={{ clipPath: 'inset(0% 0% 0% 0%)' }}
        animate={{ clipPath: leaving ? 'inset(0% 0% 100% 0%)' : 'inset(0% 0% 0% 0%)' }}
        transition={{ duration: skipped.current ? 0.25 : 0.5, ease: EASE_SNAP }}
        onAnimationComplete={() => {
          if (leaving) finish();
        }}
      />

      {/* Construction + lockup layer (sits above curtain, below navbar) */}
      <div
        className="fixed inset-0 z-[45] flex items-center justify-center pointer-events-none"
        style={{ ['--u' as string]: 'clamp(72px, 14vw, 128px)' }}
        role="status"
        aria-label="ischa"
      >
        <div
          className="relative"
          style={{
            transform: recentred ? 'translateX(0)' : 'translateX(calc(var(--u) * 1.05))',
            transition: 'transform 0.7s cubic-bezier(0.16, 1, 0.3, 1)',
          }}
        >
          <Wireframe />
          <AnimatePresence>{phase === 'playing' && <SplashLockup />}</AnimatePresence>
        </div>
      </div>

      {/* Skip */}
      {!leaving && (
        <button
          type="button"
          onClick={skip}
          className="fixed top-5 end-5 sm:top-6 sm:end-8 z-[60] tabular-clinical text-[11px] uppercase tracking-[0.14em] text-[#8E939D] hover:text-white border border-white/15 hover:border-white/40 px-3 py-1.5 transition-colors cursor-pointer"
        >
          {t('Skip', 'تخطي')}
        </button>
      )}
    </>
  );
}
