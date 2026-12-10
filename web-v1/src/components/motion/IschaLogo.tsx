import { motion } from 'framer-motion';

/**
 * ischa brand mark geometry (units in a 64x64 viewBox centered on 0,0).
 * Two parallel rounded capsules (Lead I / Lead II) tilted at exactly 45deg,
 * plus a vermilion V2 dot sitting on the same axis above the upper-right capsule:
 * an abstract geometric "i".
 */
export const MARK = {
  w: 8,
  h: 28,
  gap: 11.2,
  stagger: 4.6,
  dotR: 4.6,
  dotGap: 7,
  /** vertical re-centering inside the rotated frame */
  shiftY: 8.1,
} as const;

export const MARK_PILL_1 = {
  x: -MARK.gap / 2 - MARK.w / 2,
  y: MARK.stagger / 2 - MARK.h / 2,
};
export const MARK_PILL_2 = {
  x: MARK.gap / 2 - MARK.w / 2,
  y: -MARK.stagger / 2 - MARK.h / 2,
};
export const MARK_DOT = {
  cx: MARK.gap / 2,
  cy: MARK_PILL_2.y - MARK.dotGap - MARK.dotR,
};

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

/** Static inline-SVG mark. */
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
      viewBox="-32 -32 64 64"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-label="ischa brand mark"
      role="img"
      className={`shrink-0 ${className}`}
    >
      <g transform="rotate(45)">
        <g transform={`translate(0 ${MARK.shiftY})`}>
          <rect x={MARK_PILL_1.x} y={MARK_PILL_1.y} width={MARK.w} height={MARK.h} rx={MARK.w / 2} fill={color} />
          <rect x={MARK_PILL_2.x} y={MARK_PILL_2.y} width={MARK.w} height={MARK.h} rx={MARK.w / 2} fill={color} />
          <circle cx={MARK_DOT.cx} cy={MARK_DOT.cy} r={MARK.dotR} fill={dotColor} />
        </g>
      </g>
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
          className={`font-display font-bold tracking-[-0.045em] leading-none lowercase ${s.text}`}
          style={{ color: fg }}
        >
          ischa
        </span>
      )}
    </motion.span>
  );
}
