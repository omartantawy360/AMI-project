import { motion } from 'framer-motion';
import { BRAND } from './IschaLogo';

type Lead = 'I' | 'II' | 'V2';

/** Synthetic clinical-looking ECG path (gaussian P-QRS-T sum), reused by the toggle + simulator. */
function ecgY(phase: number, lead: Lead): number {
  const g = (mu: number, sig: number, amp: number) => amp * Math.exp(-0.5 * ((phase - mu) / sig) ** 2);
  if (lead === 'I') {
    return g(0.18, 0.024, 0.14) + g(0.285, 0.008, -0.11) + g(0.31, 0.011, 1) + g(0.338, 0.01, -0.22) + g(0.54, 0.045, 0.26);
  }
  if (lead === 'II') {
    return g(0.18, 0.025, 0.18) + g(0.285, 0.008, -0.09) + g(0.31, 0.012, 1.15) + g(0.34, 0.01, -0.18) + g(0.43, 0.055, 0.18) + g(0.55, 0.048, 0.34);
  }
  // V2 with hyperacute anterior ST elevation
  return g(0.18, 0.022, 0.1) + g(0.29, 0.009, -0.16) + g(0.312, 0.012, 0.88) + g(0.342, 0.013, -0.35) + g(0.43, 0.065, 0.42) + g(0.54, 0.05, 0.56);
}

export function ecgPath(lead: Lead, width = 320, beats = 3, amp = 34): string {
  const pts: string[] = [];
  const n = 240;
  for (let i = 0; i <= n; i++) {
    const x = (i / n) * width;
    const phase = ((i / n) * beats) % 1;
    const y = -ecgY(phase, lead) * amp;
    pts.push(`${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`);
  }
  return pts.join(' ');
}

interface LeadMorphProps {
  leads: 1 | 3;
  dark?: boolean;
  className?: string;
  /** shake Lead I (the ambiguous-zone vibration) */
  shake?: boolean;
}

/**
 * One wrist lead morphing into the 4-lead (I, II, V2, V5) chest configuration.
 * Lead I translates up (transform), II and V2 draw in with pathLength.
 */
export default function LeadMorph({ leads, dark = true, className = '', shake = false }: LeadMorphProps) {
  const ink = dark ? BRAND.sterile : BRAND.obsidian;
  const muted = BRAND.stainless;
  const three = leads === 3;
  const rows = [
    { lead: 'I' as Lead, y: three ? 54 : 110, color: ink, label: 'LEAD I' },
    { lead: 'II' as Lead, y: 110, color: ink, label: 'LEAD II' },
    { lead: 'V2' as Lead, y: 166, color: BRAND.vermilion, label: 'LEAD V2' },
  ];
  return (
    <svg viewBox="0 0 400 220" fill="none" style={{ direction: 'ltr' }} className={className} role="img" aria-label="ECG leads">
      {/* 45 degree hairline guides */}
      {[-120, 40, 200].map((o) => (
        <path key={o} d={`M ${o} 220 L ${o + 220} 0`} stroke={muted} strokeOpacity={0.18} strokeWidth={1} vectorEffect="non-scaling-stroke" />
      ))}
      {rows.map((r, i) => {
        const visible = i === 0 || three;
        return (
          <motion.g
            key={r.lead}
            initial={false}
            animate={{ y: r.y, opacity: visible ? 1 : 0 }}
            transition={{ duration: 0.7, ease: [0.85, 0, 0.15, 1], delay: three && i > 0 ? 0.15 * i : 0 }}
          >
            <motion.g
              animate={shake && i === 0 ? { x: [0, -5, 5, -4, 4, -2, 0] } : { x: 0 }}
              transition={shake && i === 0 ? { duration: 0.5, repeat: Infinity, repeatDelay: 0.4 } : { duration: 0.2 }}
            >
              <text x={40} y={-22} fontSize={12} fill={r.color === BRAND.vermilion ? r.color : muted} fontFamily="'JetBrains Mono', monospace" letterSpacing="1">
                {r.label}
              </text>
              <motion.path
                d={ecgPath(r.lead, 320, 3, 30)}
                transform="translate(40 0)"
                stroke={r.color}
                strokeWidth={2}
                strokeLinejoin="round"
                strokeLinecap="round"
                vectorEffect="non-scaling-stroke"
                initial={false}
                animate={{ pathLength: visible ? 1 : 0 }}
                transition={{ duration: 0.9, ease: [0.16, 1, 0.3, 1], delay: three && i > 0 ? 0.25 + 0.15 * i : 0 }}
              />
            </motion.g>
          </motion.g>
        );
      })}
    </svg>
  );
}
