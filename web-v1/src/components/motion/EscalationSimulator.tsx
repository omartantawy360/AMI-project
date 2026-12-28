import { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion, useInView } from 'framer-motion';
import { useLanguage } from '../../i18n/LanguageContext';
import LeadMorph from './LeadMorph';
import { BRAND, IschaMark } from './IschaLogo';

type Step = 1 | 2 | 3;
const EASE = [0.85, 0, 0.15, 1] as const;

export default function EscalationSimulator() {
  const { t } = useLanguage();
  const [step, setStep] = useState<Step>(1);
  const [ambiguous, setAmbiguous] = useState(false);
  const [flipped, setFlipped] = useState(false);
  const [auto, setAuto] = useState(true);
  const ref = useRef<HTMLDivElement | null>(null);
  const inView = useInView(ref, { margin: '-20% 0px' });

  // Per-step micro timelines
  useEffect(() => {
    setAmbiguous(false);
    setFlipped(false);
    if (step === 1) {
      const id = window.setTimeout(() => setAmbiguous(true), 1700);
      return () => window.clearTimeout(id);
    }
    if (step === 3) {
      const id = window.setTimeout(() => setFlipped(true), 1700);
      return () => window.clearTimeout(id);
    }
  }, [step]);

  // Auto-advance until the user takes over
  useEffect(() => {
    if (!auto || !inView) return;
    const id = window.setTimeout(() => setStep((s) => ((s % 3) + 1) as Step), step === 3 ? 6500 : 5200);
    return () => window.clearTimeout(id);
  }, [step, auto, inView]);

  const go = (s: Step) => {
    setAuto(false);
    setStep(s);
  };

  const steps: { n: Step; label: string }[] = [
    { n: 1, label: t('30 s Wrist Scan · Lead I', 'فحص المعصم 30 ث · القناة I') },
    { n: 2, label: t('15 s Chest Touch · V2 / V5', 'لمسة الصدر 15 ث · V2 / V5') },
    { n: 3, label: t('Offline Edge-AI Verdict', 'الحكم بالذكاء الاصطناعي محلياً') },
  ];

  return (
    <section id="simulator" className="ischa-grid bg-[#0B0F17] text-[#F4F5F7] border-t border-white/[0.08] py-20 lg:py-28">
      <div ref={ref} className="max-w-[1440px] mx-auto px-6 sm:px-10">
        <div className="flex flex-col lg:flex-row lg:items-end lg:justify-between gap-6 mb-10">
          <div>
            <div className="tabular-clinical text-[11px] uppercase tracking-[0.18em] text-[#FF3B30] mb-4">
              {t('Escalation Simulator', 'محاكي التصعيد')}
            </div>
            <h2 className="font-display font-medium text-[clamp(2rem,4.4vw,3.8rem)] leading-[1.02] tracking-[-0.04em] max-w-[16ch]">
              {t('Wrist first. Chest only when it matters.', 'المعصم أولاً. والصدر عند الحاجة فقط.')}
            </h2>
          </div>
          <div className="flex gap-2 flex-wrap" role="tablist" aria-label={t('Escalation steps', 'خطوات التصعيد')}>
            {steps.map((s) => {
              const on = step === s.n;
              return (
                <button
                  key={s.n}
                  type="button"
                  role="tab"
                  aria-selected={on}
                  onClick={() => go(s.n)}
                  className={`relative overflow-hidden text-start tabular-clinical text-[11.5px] tracking-[0.04em] px-4 py-3 border transition-colors cursor-pointer ${
                    on ? 'border-[#FF3B30] text-white' : 'border-white/15 text-[#8E939D] hover:text-white hover:border-white/40'
                  }`}
                >
                  <span className="block text-[#FF3B30] mb-0.5">{`STEP 0${s.n}`}</span>
                  {s.label}
                  {on && auto && inView && (
                    <motion.span
                      key={`rail-${step}`}
                      className="absolute bottom-0 inset-x-0 h-[2px] bg-[#FF3B30] origin-left rtl:origin-right"
                      initial={{ scaleX: 0 }}
                      animate={{ scaleX: 1 }}
                      transition={{ duration: step === 3 ? 6.5 : 5.2, ease: 'linear' }}
                    />
                  )}
                </button>
              );
            })}
          </div>
        </div>

        {/* Stage */}
        <div className="relative overflow-hidden border border-[#8E939D]/30 min-h-[520px] md:min-h-[480px]">
          {/* Light ECG-paper layer (steps 1 and 2) */}
          <div className="absolute inset-0 bg-[#F4F5F7] text-[#0B0F17] ischa-grid ischa-grid-light">
            <AnimatePresence mode="wait">
              {step === 1 && (
                <motion.div
                  key="s1"
                  initial={{ opacity: 0, y: 24 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -24 }}
                  transition={{ duration: 0.45, ease: EASE }}
                  className="absolute inset-0 p-6 sm:p-10 grid md:grid-cols-[1.4fr_1fr] gap-8 items-center"
                >
                  <div>
                    <div className="tabular-clinical text-[11px] uppercase tracking-[0.16em] text-[#8E939D] mb-3">
                      {t('Stage 1 · Wrist dry electrode', 'المرحلة 1 · قطب جاف على المعصم')}
                    </div>
                    <h3 className="font-display font-semibold text-[clamp(1.6rem,3vw,2.6rem)] tracking-[-0.03em] leading-[1.05] mb-6">
                      {t('30s Wrist Scan (Lead I)', 'فحص المعصم 30 ثانية (القناة I)')}
                    </h3>
                    <LeadMorph leads={1} dark={false} shake={ambiguous} className="w-full max-w-[520px] h-auto mb-4" />

                    {/* scan progress with zones */}
                    <div className="max-w-[520px]">
                      <div className="relative h-3 bg-[#0B0F17]/10 overflow-hidden flex" aria-hidden="true">
                        <div className="basis-[50%]" />
                        <div className="basis-[30%] bg-amber-400/25" />
                        <motion.div
                          key={`fill-${step}`}
                          className={`absolute inset-0 origin-left rtl:origin-right ${ambiguous ? 'bg-amber-500' : 'bg-[#0B0F17]'}`}
                          initial={{ scaleX: 0 }}
                          animate={{ scaleX: 0.64 }}
                          transition={{ duration: 1.6, ease: [0.16, 1, 0.3, 1] }}
                        />
                      </div>
                      <div className="flex tabular-clinical text-[10.5px] text-[#8E939D] mt-2">
                        <span className="basis-[50%]">{t('SAFE', 'آمن')}</span>
                        <span className={`basis-[30%] ${ambiguous ? 'text-amber-700 font-semibold' : ''}`}>
                          {t('AMBIGUOUS 45.2%', 'غامض 45.2%')}
                        </span>
                        <span className="basis-[20%]">{t('CRITICAL', 'حرج')}</span>
                      </div>
                    </div>
                  </div>

                  <div className="flex md:justify-center">
                    <motion.div
                      animate={ambiguous ? { x: [0, -7, 7, -6, 6, -3, 0] } : { x: 0 }}
                      transition={ambiguous ? { duration: 0.5, repeat: Infinity, repeatDelay: 0.35 } : { duration: 0.2 }}
                      className="w-full max-w-[300px] aspect-square bg-[#0B0F17] flex flex-col items-center justify-center gap-5 text-center p-6"
                    >
                      <IschaMark size={92} color={BRAND.sterile} dotColor={ambiguous ? '#F59E0B' : BRAND.vermilion} />
                      <AnimatePresence mode="wait">
                        <motion.div
                          key={ambiguous ? 'amb' : 'scan'}
                          initial={{ opacity: 0, y: 8 }}
                          animate={{ opacity: 1, y: 0 }}
                          exit={{ opacity: 0 }}
                          transition={{ duration: 0.25 }}
                          className={`tabular-clinical text-[11px] uppercase tracking-[0.12em] ${ambiguous ? 'text-amber-400' : 'text-[#8E939D]'}`}
                        >
                          {ambiguous
                            ? t('Ambiguous zone · haptic buzz → touch chest', 'منطقة غامضة · اهتزاز ← المس الصدر')
                            : t('Scanning Lead I…', 'جارٍ فحص القناة I…')}
                        </motion.div>
                      </AnimatePresence>
                    </motion.div>
                  </div>
                </motion.div>
              )}

              {step === 2 && (
                <motion.div
                  key="s2"
                  initial={{ opacity: 0, y: 24 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -24 }}
                  transition={{ duration: 0.45, ease: EASE }}
                  className="absolute inset-0 p-6 sm:p-10 grid md:grid-cols-[1.4fr_1fr] gap-8 items-center"
                >
                  <div>
                    <div className="tabular-clinical text-[11px] uppercase tracking-[0.16em] text-[#FF3B30] mb-3">
                      {t('Stage 2 · Parasternal chest contact', 'المرحلة 2 · ملامسة الصدر')}
                    </div>
                    <h3 className="font-display font-semibold text-[clamp(1.6rem,3vw,2.6rem)] tracking-[-0.03em] leading-[1.05] mb-6">
                      {t('15s Chest Touch (V2 / V5)', 'لمسة الصدر 15 ثانية (V2 / V5)')}
                    </h3>
                    <LeadMorph leads={3} dark={false} className="w-full max-w-[560px] h-auto" />
                  </div>
                  <ul className="space-y-3 tabular-clinical text-[12px]">
                    {[
                      ['I', t('Lateral cardiac axis', 'المحور القلبي الجانبي'), '#10B981'],
                      ['II', t('Inferior wall vector', 'متجه الجدار السفلي'), '#10B981'],
                      ['V2', t('Anterior ST elevation', 'ارتفاع ST الأمامي'), '#FF3B30'],
                    ].map(([l, d, c], i) => (
                      <motion.li
                        key={l}
                        initial={{ opacity: 0, x: 20 }}
                        animate={{ opacity: 1, x: 0 }}
                        transition={{ delay: 0.5 + i * 0.17, duration: 0.4, ease: EASE }}
                        className="flex items-center justify-between gap-4 border border-[#0B0F17]/15 bg-white px-4 py-3"
                        style={{ borderInlineStartColor: c, borderInlineStartWidth: 3 }}
                      >
                        <span>
                          <b className="font-display text-[18px] tracking-[-0.02em] me-3">{`LEAD ${l}`}</b>
                          <span className="text-[#8E939D]">{d}</span>
                        </span>
                        <span style={{ color: c }}>{t('LOCKED', 'مقفل')}</span>
                      </motion.li>
                    ))}
                  </ul>
                </motion.div>
              )}
            </AnimatePresence>
          </div>

          {/* Obsidian impact layer (step 3): high-contrast flip via clip-path */}
          <motion.div
            className="absolute inset-0 bg-[#0B0F17] text-[#F4F5F7] ischa-grid flex items-center justify-center text-center"
            initial={false}
            animate={{ clipPath: step === 3 ? 'inset(0% 0% 0% 0%)' : 'inset(100% 0% 0% 0%)' }}
            transition={{ duration: 0.55, ease: EASE }}
            aria-hidden={step !== 3}
          >
            <div className="[perspective:900px] w-full px-4">
              <AnimatePresence mode="wait">
                {!flipped ? (
                  <motion.div
                    key="lat"
                    initial={{ rotateX: -90, opacity: 0 }}
                    animate={{ rotateX: 0, opacity: step === 3 ? 1 : 0 }}
                    exit={{ rotateX: 90, opacity: 0 }}
                    transition={{ duration: 0.4, ease: EASE }}
                  >
                    <div className="tabular-clinical text-[11px] uppercase tracking-[0.18em] text-[#10B981] mb-4">
                      {t('On-device inference latency', 'زمن الاستدلال على الجهاز')}
                    </div>
                    <div className="font-display font-bold tracking-[-0.05em] leading-none text-[clamp(3.4rem,13vw,10rem)]">INT8 offline</div>
                    <div className="inline-block mt-6 border border-white/25 px-4 py-2 tabular-clinical text-[12px] tracking-[0.08em]">
                      ESP32-S3 · Offline INT8
                    </div>
                  </motion.div>
                ) : (
                  <motion.div
                    key="auroc"
                    initial={{ rotateX: -90, opacity: 0 }}
                    animate={{ rotateX: 0, opacity: 1 }}
                    exit={{ rotateX: 90, opacity: 0 }}
                    transition={{ duration: 0.4, ease: EASE }}
                  >
                    <div className="tabular-clinical text-[11px] uppercase tracking-[0.18em] text-[#FF3B30] mb-4">
                      {t('Clinical validation', 'التحقق السريري')}
                    </div>
                    <div className="font-display font-bold tracking-[-0.05em] leading-none text-[clamp(2.6rem,10vw,8rem)]">
                      97.86% <span className="text-[#8E939D]">AUROC</span>
                    </div>
                    <div className="inline-block mt-6 border border-[#10B981] text-[#10B981] px-4 py-2 tabular-clinical text-[12px] tracking-[0.08em]">
                      {t('Zero Cloud / Zero Phone Required', 'بدون سحابة / بدون هاتف')}
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          </motion.div>
        </div>
      </div>
    </section>
  );
}
