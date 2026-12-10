import { useEffect, useRef } from 'react';
import { animate, motion, useInView, useMotionValue, useTransform } from 'framer-motion';
import { useIntro } from './IntroContext';

interface MetricTickerProps {
  to: number;
  from?: number;
  decimals?: number;
  prefix?: string;
  suffix?: string;
  duration?: number;
  className?: string;
  /** Double-heartbeat (lub-dub) scale pulse once the count lands. */
  heartbeat?: boolean;
  /** Extra delay (s) before counting starts. */
  delay?: number;
}

/** Rapid number ticker with an optional lub-dub pulse: scale [1, 1.08, 1, 1.05, 1]. */
export default function MetricTicker({
  to,
  from = 0,
  decimals = 0,
  prefix = '',
  suffix = '',
  duration = 1.4,
  className = '',
  heartbeat = false,
  delay = 0,
}: MetricTickerProps) {
  const ref = useRef<HTMLSpanElement | null>(null);
  const inView = useInView(ref, { once: true, margin: '-10% 0px' });
  const { ready } = useIntro();
  const mv = useMotionValue(from);
  const text = useTransform(mv, (v) => `${prefix}${v.toFixed(decimals)}${suffix}`);
  const landed = useMotionValue(0);

  useEffect(() => {
    if (!(inView && ready)) return;
    const controls = animate(mv, to, {
      duration,
      delay,
      ease: [0.16, 1, 0.3, 1],
      onComplete: () => landed.set(1),
    });
    return () => controls.stop();
  }, [inView, ready, to, duration, delay, mv, landed]);

  return (
    <motion.span
      ref={ref}
      className={`inline-block tabular-clinical will-change-transform ${className}`}
      animate={heartbeat && inView && ready ? { scale: [1, 1.08, 1, 1.05, 1] } : { scale: 1 }}
      transition={
        heartbeat
          ? {
              duration: 0.9,
              times: [0, 0.18, 0.36, 0.54, 1],
              ease: 'easeOut',
              repeat: Infinity,
              repeatDelay: 1.1,
              delay: delay + duration,
            }
          : undefined
      }
    >
      <motion.span>{text}</motion.span>
    </motion.span>
  );
}
