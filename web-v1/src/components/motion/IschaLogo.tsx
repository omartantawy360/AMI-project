import { motion } from 'framer-motion';

/**
 * Canonical ischa brand mark geometry (source of truth: BlueprintIntro.tsx).
 * Normalized to a centered 100x100 viewBox:
 *   Capsule 1: 58x19 rx=9.5 rotated -45deg about (28.4, 49.85)
 *   Capsule 2: 58x19 rx=9.5 rotated -45deg about (48.4, 69.85)
 *   V2 Dot:    r=11.5 at (83.4, 18.35), fill #FF3B30
 */
export const MARK = {
  w: 58,
  h: 19,
  rx: 9.5,
  dotR: 11.5,
} as const;

export const MARK_PILL_1 = { x: -0.6, y: 40.35, cx: 28.4, cy: 49.85 };
export const MARK_PILL_2 = { x: 19.4, y: 60.35, cx: 48.4, cy: 69.85 };
export const MARK_DOT = { cx: 83.4, cy: 18.35 };

export const BRAND = {
  obsidian: '#0B0F17',
  sterile: '#F4F5F7',
  vermilion: '#FF3B30',
  mint: '#10B981',
  stainless: '#8E939D',
} as const;

interface MarkProps {
  color?: string;
  dotColor?: string;
  size?: number;
  className?: string;
}

/** Static inline-SVG mark matching BlueprintIntro.tsx exactly. */
export function IschaMark({
  color = BRAND.sterile,
  dotColor = BRAND.vermilion,
  size = 34,
  className = '',
}: MarkProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 100 100"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-label="ischa brand mark"
      role="img"
      className={`shrink-0 ${className}`}
    >
      <rect
        x={MARK_PILL_1.x}
        y={MARK_PILL_1.y}
        width={MARK.w}
        height={MARK.h}
        rx={MARK.rx}
        transform={`rotate(-45 ${MARK_PILL_1.cx} ${MARK_PILL_1.cy})`}
        fill={color}
      />
      <rect
        x={MARK_PILL_2.x}
        y={MARK_PILL_2.y}
        width={MARK.w}
        height={MARK.h}
        rx={MARK.rx}
        transform={`rotate(-45 ${MARK_PILL_2.cx} ${MARK_PILL_2.cy})`}
        fill={color}
      />
      <circle cx={MARK_DOT.cx} cy={MARK_DOT.cy} r={MARK.dotR} fill={dotColor} />
    </svg>
  );
}

const SIZES = {
  sm: { icon: 28, text: 'text-[18px]' },
  md: { icon: 36, text: 'text-[22px]' },
  lg: { icon: 48, text: 'text-[30px]' },
  xl: { icon: 72, text: 'text-[52px]' },
} as const;

interface IschaLogoProps {
  variant?: 'light' | 'dark';
  showWordmark?: boolean;
  size?: keyof typeof SIZES;
  className?: string;
  /** Pass `ischa-brand-mark` to take part in the splash to navbar shared-layout handoff. */
  layoutId?: string;
}

/** Mark + lowercase wordmark lockup. Brand lockups always read LTR, even inside RTL pages. */
export default function IschaLogo({
  variant = 'light',
  showWordmark = true,
  size = 'md',
  className = '',
  layoutId,
}: IschaLogoProps) {
  const s = SIZES[size];
  const fg = variant === 'light' ? BRAND.sterile : BRAND.obsidian;
  return (
    <motion.span
      layoutId={layoutId}
      dir="ltr"
      className={`inline-flex items-center gap-2 select-none ${className}`}
    >
      <IschaMark color={fg} size={s.icon} />
      {showWordmark && (
        <span
          className={`font-bold tracking-[-0.043em] leading-none lowercase ${s.text}`}
          style={{ color: fg, fontFamily: "'Space Grotesk', sans-serif" }}
        >
          ischa
        </span>
      )}
    </motion.span>
  );
}
