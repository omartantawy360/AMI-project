import React, { useRef } from 'react';
import { motion, useScroll, useSpring, useTransform } from 'framer-motion';
import { ArrowDownRight } from 'lucide-react';
import LiveEcgCanvas from './LiveEcgCanvas';
import KineticText from './motion/KineticText';
import MetricTicker from './motion/MetricTicker';
import LeadToggle from './motion/LeadToggle';
import { useLanguage } from '../i18n/LanguageContext';

interface HeroCinemaProps {
  onOpenDossier: () => void;
}

export default function HeroCinema({ onOpenDossier }: HeroCinemaProps) {
  const { t } = useLanguage();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const { scrollYProgress } = useScroll({
    target: containerRef,
    offset: ['start start', 'end end'],
  });
  const smooth = useSpring(scrollYProgress, { stiffness: 120, damping: 24, restDelta: 0.001 });

  // Hardware camera choreography on scroll
  const bandScale = useTransform(smooth, [0, 0.55, 1], [0.96, 1.14, 1.24]);
  const bandRotate = useTransform(smooth, [0, 1], [2, -8]);
  const bandX = useTransform(smooth, [0, 0.55, 1], ['0%', '6%', '12%']);
  const bandY = useTransform(smooth, [0, 1], ['0%', '-4%', '-10%']);
  const bandOpacity = useTransform(smooth, [0, 0.78, 1], [1, 0.92, 0.35]);

  // Frame 1 (Monumental Opening Statement) fades out cleanly mid-scrub
  const frame1Opacity = useTransform(smooth, [0, 0.36, 0.5], [1, 1, 0]);
  const frame1Y = useTransform(smooth, [0, 0.5], [0, -56]);
  const frame1Pointer = useTransform(smooth, (v) => (v > 0.48 ? 'none' : 'auto'));

  // Frame 2 (Subheadline + 4 Verified Clinical Metrics) glides up into full prominence
  const frame2Opacity = useTransform(smooth, [0.42, 0.62, 1], [0, 1, 1]);
  const frame2Y = useTransform(smooth, [0.42, 0.65], [52, 0]);
  const frame2Pointer = useTransform(smooth, (v) => (v < 0.45 ? 'none' : 'auto'));

  // Scroll cue fades early
  const scrollCueOpacity = useTransform(smooth, [0, 0.14], [1, 0]);

  return (
    <section id="top" ref={containerRef} className="relative h-[230vh] bg-[#0B0F17] text-[#F4F5F7]">
      {/* Pinned Full-Viewport Cinema Stage */}
      <div className="sticky top-0 h-screen w-full overflow-hidden flex flex-col justify-between">
        {/* Ambient Live 60fps 500 Hz ECG Baseline Horizon */}
        <div className="absolute inset-x-0 bottom-[14%] h-44 opacity-[0.22] pointer-events-none">
          <LiveEcgCanvas stElevation={0.62} speed={0.18} strokeColor="#F4F5F7" />
        </div>

        {/* Sculptural Floating Wristband — Seamless Studio Void Integration */}
        <motion.div
          style={{
            scale: bandScale,
            rotate: bandRotate,
            x: bandX,
            y: bandY,
            opacity: bandOpacity,
          }}
          className="absolute inset-0 flex items-center justify-center lg:justify-end lg:pr-[4vw] pointer-events-none select-none will-change-transform"
        >
          <div className="relative w-[88vw] max-w-[780px] aspect-[4/3]">
            <img
              src="/images/ischa-hero-obsidian.png"
              alt="ischa biomedical Edge-AI wearable wristband floating in studio light"
              className="w-full h-full object-contain hardware-mask mix-blend-lighten"
            />
            {/* Subtle crimson micro-glow halo behind bezel */}
            <div
              className="absolute top-[36%] left-[52%] w-32 h-32 -translate-x-1/2 -translate-y-1/2 rounded-full pointer-events-none"
              style={{
                background: 'radial-gradient(circle, rgba(255, 59, 48,0.18) 0%, transparent 70%)',
              }}
            />
          </div>
        </motion.div>

        {/* Top Validation Telemetry Line */}
        <div className="relative z-10 max-w-[1440px] w-full mx-auto px-6 sm:px-10 pt-24 sm:pt-28">
          <div className="flex flex-wrap items-center justify-between gap-4 pb-5 border-b border-white/[0.09]">
            <div className="inline-flex items-center gap-3">
              <span className="relative flex h-2 w-2">
                <span className="animate-pulse-dot absolute inline-flex h-full w-full rounded-full bg-[#FF3B30]" />
                <span className="relative inline-flex rounded-full h-2 w-2 bg-[#FF3B30]" />
              </span>
              <span className="tabular-clinical text-[11px] sm:text-[12px] tracking-[0.08em] uppercase text-[#F4F5F7]/85">
                {t(
                  'Edge-AI Cardiac Screening • Validated on PTB-XL & External ptbdb',
                  'فحص القلب بالذكاء الاصطناعي المدمج • مُختبر على PTB-XL (1,369 فحصاً مستقلاً)'
                )}
              </span>
            </div>
            <span className="hidden md:inline tabular-clinical text-[11px] tracking-[0.1em] uppercase text-[#F4F5F7]/45">
              ESP32-S3 · 589 KB INT8 · 500 Hz
            </span>
          </div>
        </div>

        {/* Middle Stage: Scroll-Crossfaded Editorial Layers */}
        <div className="relative z-10 max-w-[1440px] w-full mx-auto px-6 sm:px-10 flex-1 flex items-center">
          {/* FRAME 1: Monumental Opening Title */}
          <motion.div
            style={{ opacity: frame1Opacity, y: frame1Y, pointerEvents: frame1Pointer }}
            className="w-full max-w-[780px]"
          >
            <KineticText
              as="h1"
              className="font-display font-medium text-[clamp(2.4rem,5.4vw,4.9rem)] leading-[1.0] tracking-[-0.045em] text-[#F4F5F7] mb-5"
              lines={[
                t('Smartwatches miss', 'الساعات الذكية تفوّت'),
                <span key="n">
                  <MetricTicker to={35} suffix="%" heartbeat className="text-[#FF3B30] font-semibold" />{' '}
                  {t('of heart attacks.', 'من الجلطات القلبية.')}
                </span>,
              ]}
            />
            <p className="font-display text-[clamp(1.05rem,1.7vw,1.5rem)] leading-[1.25] tracking-[-0.02em] text-[#F4F5F7]/60 mb-6">
              {t('Detect heart attacks in seconds, right from your wrist.', 'اكتشف الجلطة القلبية في ثوانٍ، مباشرة من معصمك.')}
            </p>

            <LeadToggle className="mb-7" />

            <div className="flex flex-wrap items-center gap-6">
              <a
                href="#protocol"
                className="inline-flex items-center gap-2.5 bg-[#FF3B30] hover:bg-white hover:text-[#0B0F17] text-white text-[13px] uppercase tracking-[0.08em] tabular-clinical font-medium px-6 py-3.5 transition-colors"
              >
                {t('Explore 4-Step Protocol', 'استكشف البروتوكول الرباعي')}
                <ArrowDownRight className="w-4 h-4" />
              </a>
              <button
                type="button"
                onClick={onOpenDossier}
                className="text-[13px] uppercase tracking-[0.08em] tabular-clinical text-[#F4F5F7]/70 hover:text-white border-b border-white/25 pb-1 transition-colors cursor-pointer"
              >
                {t('View Clinical Dossier', 'عرض الملف السريري')}
              </button>
            </div>
          </motion.div>

          {/* FRAME 2: Subheadline + Monumental Clinical Metrics Reveal */}
          <motion.div
            style={{ opacity: frame2Opacity, y: frame2Y, pointerEvents: frame2Pointer }}
            className="absolute inset-x-6 sm:inset-x-10 flex flex-col justify-center"
          >
            <p className="font-display text-[clamp(1.45rem,2.9vw,2.55rem)] leading-[1.25] tracking-[-0.03em] text-[#F4F5F7]/92 max-w-[820px] mb-12 lg:mb-16">
              {t(
                'ischa combines medical-grade ECG sensing, Zero-Phase signal processing, and a 589 KB Edge-AI model to screen for Acute Myocardial Infarction (AMI) offline in 10.3 ms — at 7x lower cost than commercial smartwatches.',
                'يجمع نظام ischa بين استشعار تخطيط القلب الطبي، ومعالجة الإشارات الخالية من تشويه الطور، ونموذج ذكاء اصطناعي مدمج بحجم 589 KB لفحص الجلطة القلبية الحادة بدون إنترنت خلال 10.3 مللي ثانية — بتكلفة أقل بـ 7 مرات من الساعات التجارية.'
              )}
            </p>

            {/* 4 Verified Headline Metrics — Unboxed Hairline Architectural Strip */}
            <div className="grid grid-cols-2 lg:grid-cols-4 border-t border-white/[0.14]">
              {[
                {
                  value: '93.5%',
                  label: t('Sensitivity', 'نسبة الاكتشاف (الحساسية)'),
                  sub: t('3-Lead Hybrid Fusion', 'دمج 3 قنوات هجين'),
                  accent: true,
                },
                {
                  value: '96.0%',
                  label: t('Specificity', 'استبعاد السليم (النوعية)'),
                  sub: t('Only 4% False Alarms', 'إنذارات كاذبة 4% فقط'),
                  accent: false,
                },
                {
                  value: '10.3 ms',
                  label: t('Latency', 'زمن التحليل'),
                  sub: t('Offline On-Device ESP32-S3', 'محلياً على شريحة ESP32-S3'),
                  accent: false,
                },
                {
                  value: '$45–$55',
                  label: t('Target Price', 'السعر المستهدف'),
                  sub: t('~$22 Mass BOM', 'تكلفة إنتاج ~$22'),
                  accent: false,
                },
              ].map((m, idx) => (
                <div
                  key={m.label}
                  className={`pt-6 pb-4 pr-6 ${
                    idx > 0 ? 'lg:pl-8 lg:border-l lg:border-white/[0.12]' : ''
                  } ${idx === 1 || idx === 3 ? 'pl-6 border-l border-white/[0.12] lg:border-l' : ''}`}
                >
                  <div
                    className={`tabular-clinical text-[clamp(2rem,3.6vw,3.4rem)] font-semibold tracking-[-0.04em] leading-none mb-2.5 ${
                      m.accent ? 'text-[#FF3B30]' : 'text-[#F4F5F7]'
                    }`}
                  >
                    {m.value}
                  </div>
                  <div className="text-[13px] font-medium text-[#F4F5F7]/90 tracking-[-0.01em]">
                    {m.label}
                  </div>
                  <div className="tabular-clinical text-[11px] text-[#F4F5F7]/50 mt-0.5">
                    {m.sub}
                  </div>
                </div>
              ))}
            </div>
          </motion.div>
        </div>

        {/* Bottom Whisper Scroll Indicator */}
        <motion.div
          style={{ opacity: scrollCueOpacity }}
          className="relative z-10 max-w-[1440px] w-full mx-auto px-6 sm:px-10 pb-8 flex items-center justify-between text-[#F4F5F7]/45"
        >
          <span className="tabular-clinical text-[11px] uppercase tracking-[0.14em]">
            {t('Scroll to scrub telemetry', 'مرر للأسفل لاستعراض التليمتري')}
          </span>
          <div className="flex items-center gap-3">
            <span className="tabular-clinical text-[11px] tracking-[0.1em]">00 / 06</span>
            <div className="w-12 h-px bg-white/25 relative overflow-hidden">
              <div className="absolute inset-y-0 left-0 w-1/2 bg-[#FF3B30]" />
            </div>
          </div>
        </motion.div>
      </div>
    </section>
  );
}
