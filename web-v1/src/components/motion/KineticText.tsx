import { ReactNode, useRef } from 'react';
import { motion, useInView } from 'framer-motion';
import { useIntro } from './IntroContext';

interface KineticTextProps {
  /** One entry per visual line; each line is masked and rises from y:100% to 0%. */
  lines: ReactNode[];
  className?: string;
  lineClassName?: string;
  as?: 'h1' | 'h2' | 'h3' | 'p' | 'div';
  delay?: number;
  stagger?: number;
}

/** Staggered masked line-by-line reveal (transform only, so it stays on the GPU). */
export default function KineticText({
  lines,
  className = '',
  lineClassName = '',
  as = 'div',
  delay = 0,
  stagger = 0.12,
}: KineticTextProps) {
  const ref = useRef<HTMLElement | null>(null);
  const inView = useInView(ref as React.RefObject<Element>, { once: true, margin: '-10% 0px' });
  const { ready } = useIntro();
  const show = inView && ready;
  const Tag = motion[as] as typeof motion.div;

  return (
    <Tag ref={ref as React.RefObject<HTMLDivElement>} className={className}>
      {lines.map((line, i) => (
        <span key={i} className="block overflow-hidden pb-[0.08em] -mb-[0.08em]">
          <motion.span
            className={`block will-change-transform ${lineClassName}`}
            initial={{ y: '100%' }}
            animate={{ y: show ? '0%' : '100%' }}
            transition={{ duration: 0.8, delay: delay + i * stagger, ease: [0.16, 1, 0.3, 1] }}
          >
            {line}
          </motion.span>
        </span>
      ))}
    </Tag>
  );
}
