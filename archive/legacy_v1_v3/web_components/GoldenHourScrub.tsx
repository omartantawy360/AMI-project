import React, { useRef, useState } from 'react';
import { motion, useMotionValueEvent, useScroll, useSpring, useTransform } from 'framer-motion';
import LiveEcgCanvas from './LiveEcgCanvas';
import { useLanguage } from '../i18n/LanguageContext';

/**
 * Scroll-Scrubbed "Time is Muscle" Physiological Experience (340vh pinned stage).
 * Scrubbing vertically advances coronary occlusion from 00:00 -> 60:00 minutes,
 * morphing the live 60fps ECG waveform into acute ST-segment elevation while
 * choreographing WHO/AHA facts and the Smartwatch Blind Spot gap.
 */
export default function GoldenHourScrub() {
  const { t } = useLanguage();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const { scrollYProgress } = useScroll({
    target: containerRef,
    offset: ['start start', 'end end'],
  });
  const smooth = useSpring(scrollYProgress, { stiffness: 110, damping: 24, restDelta: 0.001 });

  const [minutes, setMinutes] = useState(0);
  const [seconds, setSeconds] = useState(0);
  const [stElev, setStElev] = useState(0.08);
  const [activeBeat, setActiveBeat] = useState(0);
  const [showThreeLead, setShowThreeLead] = useState(false);

  useMotionValueEvent(smooth, 'change', (latest) => {
    const totalSecs = Math.round(latest * 3600);
    setMinutes(Math.min(60, Math.floor(totalSecs / 60)));
    setSeconds(totalSecs >= 3600 ? 0 : totalSecs % 60);

    // ECG ST-segment elevation ramps steeply once crossing the 20-minute necrosis threshold
    const elev = Math.min(1, Math.max(0.05, Math.pow(latest, 0.85) * 1.05));
    setStElev(elev);

    if (latest < 0.26) setActiveBeat(0);
    else if (latest < 0.52) setActiveBeat(1);
    else if (latest < 0.76) setActiveBeat(2);
    else setActiveBeat(3);
  });

  const progressWidth = useTransform(smooth, [0, 1], ['0%', '100%']);

  const mvReading = (stElev * 0.36).toFixed(2);
  const viablePct = Math.round(100 - (minutes / 60) * 62); // 100% -> 38% viable myocardium

  return (
    <section
      id="problem"
      ref={containerRef}
      className="relative h-[340vh] bg-[#0B0F17] text-[#F4F5F7] border-t border-white/[0.08]"
    >
      <div className="sticky top-0 h-screen w-full overflow-hidden flex flex-col justify-between">
        {/* Top Section Identity + Live Occlusion Progress Track */}
        <div className="max-w-[1440px] w-full mx-auto px-6 sm:px-10 pt-24">
          <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
            <span className="tabular-clinical text-[11px] uppercase tracking-[0.14em] text-[#FF3B30]">
              {t('Time is Muscle — Why Every Minute Outside the Hospital Costs Lives', 'الوقت هو عضلة القلب — لماذا تكلف كل دقيقة خارج المستشفى أرواحاً')}
            </span>
            <span className="tabular-clinical text-[11px] uppercase tracking-[0.1em] text-[#F4F5F7]/50">
              {t('WHO / AHA CLINICAL REALITY · SCROLL TO ADVANCE OCCLUSION', 'إحصائيات منظمة الصحة العالمية · مرر لمتابعة تطور الجلطة')}
            </span>
          </div>
          <div className="relative h-[2px] w-full bg-white/[0.1]">
            <motion.div className="h-full bg-[#FF3B30]" style={{ width: progressWidth }} />
            {/* 20-min & 30-min fiducial ticks */}
            <div className="absolute top-[-3px] left-[33.3%] w-px h-2 bg-white/50" />
            <div className="absolute top-[-3px] left-[50%] w-px h-2 bg-white/50" />
          </div>
        </div>

        {/* Center Choreographed Split */}
        <div className="max-w-[1440px] w-full mx-auto px-6 sm:px-10 grid grid-cols-1 lg:grid-cols-12 gap-8 lg:gap-12 items-center my-auto">
          {/* Left: Monumental Scrubbed Coronary Occlusion Clock */}
          <div className="lg:col-span-5">
            <div className="tabular-clinical text-[11px] uppercase tracking-[0.14em] text-[#F4F5F7]/45 mb-2">
              Elapsed Coronary Occlusion
            </div>
            <div
              className={`tabular-clinical text-[clamp(4rem,10vw,8.25rem)] font-medium tracking-[-0.06em] leading-[0.9] transition-colors duration-300 ${
                minutes >= 20 ? 'text-[#FF3B30]' : 'text-[#F4F5F7]'
              }`}
            >
              {String(minutes).padStart(2, '0')}
              <span className="opacity-35">:</span>
              {String(seconds).padStart(2, '0')}
            </div>
            <div className="mt-4 flex items-center gap-6 tabular-clinical text-[12px] text-[#F4F5F7]/55">
              <span>
                ST-ELEVATION:{' '}
                <strong className={minutes >= 20 ? 'text-[#FF3B30]' : 'text-[#F4F5F7]'}>
                  +{mvReading} mV
                </strong>
              </span>
              <span>
                VIABLE MYOCARDIUM:{' '}
                <strong className={viablePct < 65 ? 'text-[#FF3B30]' : 'text-[#22C55E]'}>
                  {viablePct}%
                </strong>
              </span>
              <span>
                VIABLE MYOCARDIUM:{' '}
                <strong className={minutes >= 20 ? 'text-[#FF3B30]' : 'text-[#10B981]'}>
                  {Math.max(38, Math.round(100 - (minutes / 60) * 62))}%
                </strong>
              </span>
              <span>
                STAGE:{' '}
                <strong className="text-[#F4F5F7]">
                  {minutes < 20
                    ? 'REVERSIBLE ISCHEMIA'
                    : minutes < 30
                      ? 'CELL NECROSIS ONSET'
                      : 'GOLDEN HOUR CRITICAL'}
                </strong>
              </span>
            </div>
          </div>

          {/* Right: 4 Crossfading Narrative Chapters */}
          <div className="lg:col-span-7 relative min-h-[260px] flex items-center">
            {activeBeat === 0 && (
              <motion.div
                key="beat-0"
                initial={{ opacity: 0, y: 24 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
                className="w-full"
              >
                <div className="tabular-clinical text-[clamp(3rem,6vw,5.25rem)] font-semibold tracking-[-0.04em] leading-none text-white mb-4">
                  {t('9.5 Million', '9.5 مليون')}
                </div>
                <h3 className="font-display text-[26px] sm:text-[34px] font-medium tracking-[-0.03em] leading-[1.15] text-[#F4F5F7] mb-4">
                  {t('Deaths every year globally from Ischemic Heart Disease — the #1 killer on Earth.', 'وفاة سنوياً حول العالم بسبب أمراض نقص تروية القلب — القاتل رقم 1 عالمياً.')}
                </h3>
                <p className="text-[16px] leading-relaxed text-[#F4F5F7]/60 max-w-[580px]">
                  {t('Acute Myocardial Infarction strikes silently at home, on the road, or miles from a 12-lead ECG cart. Every minute before diagnosis erodes surviving myocardium.', 'تضرب الجلطة القلبية الحادة بصمت في المنزل أو الطريق بعيداً عن أجهزة المستشفى. كل دقيقة تأخير قبل التشخيص تلتهم جزءاً من عضلة القلب الحية.')}
                </p>
              </motion.div>
            )}

            {activeBeat === 1 && (
              <motion.div
                key="beat-1"
                initial={{ opacity: 0, y: 24 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
                className="w-full"
              >
                <div className="tabular-clinical text-[clamp(3rem,6vw,5.25rem)] font-semibold tracking-[-0.04em] leading-none text-[#FF3B30] mb-4">
                  {t('20 Minutes', '20 دقيقة')}
                </div>
                <h3 className="font-display text-[26px] sm:text-[34px] font-medium tracking-[-0.03em] leading-[1.15] text-[#F4F5F7] mb-4">
                  {t('Irreversible heart muscle cell death begins just 20 minutes after occlusion.', 'يبدأ الموت الدائم لخلايا عضلة القلب بعد 20 دقيقة فقط من انسداد الشريان.')}
                </h3>
                <p className="text-[16px] leading-relaxed text-[#F4F5F7]/60 max-w-[580px]">
                  {t('Watch the live ECG trace below: as coronary flow stalls, the J-point lifts above the isoelectric line — an unmistakable electrical signature that conventional wearables fail to read.', 'شاهد رسم القلب الحي بالأسفل: مع توقف التدفق التاجي ترتفع نقطة J-point — وهي بصمة كهربائية واضحة تفشل الساعات التقليدية في قراءتها.')}
                </p>
              </motion.div>
            )}

            {activeBeat === 2 && (
              <motion.div
                key="beat-2"
                initial={{ opacity: 0, y: 24 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
                className="w-full"
              >
                <div className="flex flex-wrap items-baseline gap-x-10 gap-y-2 mb-4">
                  <div>
                    <div className="tabular-clinical text-[clamp(2.8rem,5.5vw,4.75rem)] font-semibold tracking-[-0.04em] leading-none text-white">
                      ~50%
                    </div>
                    <div className="tabular-clinical text-[11px] uppercase tracking-[0.1em] text-[#F4F5F7]/50 mt-1">
                      {t('Pre-Hospital Golden Hour Deaths', 'الوفيات قبل الوصول للمستشفى (الساعة الأولى)')}
                    </div>
                  </div>
                  <div className="h-14 w-px bg-white/15 hidden sm:block" />
                  <div>
                    <div className="tabular-clinical text-[clamp(2.8rem,5.5vw,4.75rem)] font-semibold tracking-[-0.04em] leading-none text-[#FF3B30]">
                      +7.5%
                    </div>
                    <div className="tabular-clinical text-[11px] uppercase tracking-[0.1em] text-[#F4F5F7]/50 mt-1">
                      {t('1-Year Mortality / 30-Min Delay', 'زيادة الوفاة خلال عام لكل 30 دقيقة تأخير')}
                    </div>
                  </div>
                </div>
                <p className="text-[16px] leading-relaxed text-[#F4F5F7]/65 max-w-[600px]">
                  {t('Roughly half of all AMI fatalities occur before the patient ever reaches a hospital. Every 30-minute delay in reperfusion adds ~7.5% to 1-year mortality.', 'نحو نصف وفيات الجلطة القلبية تحدث قبل وصول المريض إلى المستشفى. وكل 30 دقيقة تأخير ترفع معدل الوفاة خلال عام بنسبة 7.5%.')}
                </p>
              </motion.div>
            )}

            {activeBeat === 3 && (
              <motion.div
                key="beat-3"
                initial={{ opacity: 0, y: 24 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
                className="w-full grid grid-cols-1 md:grid-cols-12 gap-6 items-center"
              >
                <div className="md:col-span-7">
                  <div className="tabular-clinical text-[11px] uppercase tracking-[0.14em] text-[#FF3B30] mb-2">
                    {t('The Smartwatch Gap', 'ثغرة الساعات الذكية')}
                  </div>
                  <h3 className="font-display text-[26px] sm:text-[32px] font-medium tracking-[-0.03em] leading-[1.15] text-white mb-3">
                    {t('Single-Lead Watches Miss ', 'ساعات القناة الواحدة تفوّت ')}
                    <span className="tabular-clinical text-[#FF3B30]">~29–36%</span>{' '}
                    {t('of Heart Attacks.', 'من الجلطات القلبية.')}
                  </h3>
                  <p className="text-[14px] sm:text-[15px] leading-relaxed text-[#F4F5F7]/65 mb-5">
                    {t('Commercial smartwatches ($400+) only screen for AFib using single-lead wrist ECG (Lead I), leaving inferior and anterior myocardial territories completely blind.', 'الساعات التجارية ($400+) تفحص الرجفان الأذيني فقط بقناة المعصم الواحدة (Lead I)، مما يترك الجدار السفلي والأمامي للقلب غير مرئيين.')}
                  </p>
                  <button
                    type="button"
                    onClick={() => setShowThreeLead((v) => !v)}
                    className="tabular-clinical text-[11px] uppercase tracking-[0.1em] px-4 py-2 border border-white/25 hover:border-[#FF3B30] text-white transition-colors cursor-pointer"
                  >
                    {showThreeLead
                      ? 'Showing ischa 4-Lead (I, II, V2, V5) · Click for Watch'
                      : 'Showing Smartwatch (Lead I Only) · Unlock ischa V2'}
                  </button>
                </div>

                {/* Minimalist Architectural Vector Axis Diagram */}
                <div className="md:col-span-5">
                  <svg
                    viewBox="0 0 260 190"
                    fill="none"
                    className="w-full max-w-[260px] mx-auto"
                    aria-label="Comparison of Lead I single axis versus ischa 4-lead I, II, V2 coverage"
                  >
                    <circle
                      cx="130"
                      cy="96"
                      r="58"
                      stroke="rgba(255,255,255,0.12)"
                      strokeDasharray="3 4"
                    />
                    {/* Lead I horizontal */}
                    <line x1="28" y1="68" x2="232" y2="68" stroke="#F4F5F7" strokeWidth="1.5" />
                    <text
                      x="130"
                      y="54"
                      textAnchor="middle"
                      fill="#F4F5F7"
                      fontSize="9.5"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      LEAD I (LATERAL)
                    </text>
                    {/* Anterior V2 */}
                    <circle
                      cx="144"
                      cy="98"
                      r="16"
                      fill={showThreeLead ? 'rgba(243,242,237,0.16)' : 'rgba(255, 59, 48,0.22)'}
                      stroke={showThreeLead ? '#F4F5F7' : '#FF3B30'}
                      strokeWidth="1.5"
                      strokeDasharray={showThreeLead ? 'none' : '3 3'}
                    />
                    <text
                      x="212"
                      y="101"
                      textAnchor="middle"
                      fill={showThreeLead ? '#F4F5F7' : '#FF3B30'}
                      fontSize="9"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {showThreeLead ? 'V2 COVERED' : 'V2 BLIND'}
                    </text>
                    {/* Inferior Lead II */}
                    <line
                      x1="64"
                      y1="70"
                      x2="130"
                      y2="162"
                      stroke={showThreeLead ? '#F4F5F7' : '#FF3B30'}
                      strokeWidth="1.6"
                      strokeDasharray={showThreeLead ? 'none' : '3 3'}
                    />
                    <circle cx="130" cy="162" r="4" fill={showThreeLead ? '#F4F5F7' : '#FF3B30'} />
                    <text
                      x="130"
                      y="180"
                      textAnchor="middle"
                      fill={showThreeLead ? '#F4F5F7' : '#FF3B30'}
                      fontSize="9.5"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {showThreeLead ? 'LEAD II INFERIOR COVERED' : 'INFERIOR MISSED (~29–36%)'}
                    </text>
                  </svg>
                </div>
              </motion.div>
            )}
          </div>
        </div>

        {/* Bottom Full-Bleed Live Morphing 60fps Physiological ECG Trace */}
        <div className="w-full border-t border-white/[0.08] bg-[#08090B]">
          <div className="max-w-[1440px] mx-auto px-6 sm:px-10 pt-3 flex items-center justify-between tabular-clinical text-[10px] uppercase tracking-[0.12em] text-[#F4F5F7]/45">
            <span>LIVE MORPHING ECG RESPONSE · 500 Hz SYNTHESIS</span>
            <span className={minutes >= 20 ? 'text-[#FF3B30]' : 'text-[#F4F5F7]/60'}>
              {minutes >= 20 ? 'ACUTE ST-SEGMENT ELEVATION DETECTED' : 'BASELINE SINUS MORPHOLOGY'}
            </span>
          </div>
          <div className="h-28 sm:h-36 w-full">
            <LiveEcgCanvas stElevation={stElev} speed={0.22} showGrid strokeColor="#F4F5F7" />
          </div>
        </div>
      </div>
    </section>
  );
}
