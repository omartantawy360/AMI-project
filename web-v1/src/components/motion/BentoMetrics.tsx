import { motion } from 'framer-motion';
import { useLanguage } from '../../i18n/LanguageContext';
import MetricTicker from './MetricTicker';

const EASE = [0.85, 0, 0.15, 1] as const;

/** 1px technical border that draws itself (SVG pathLength) when the card scrolls into view. */
function DrawBorder({ delay = 0, color = '#8E939D' }: { delay?: number; color?: string }) {
  return (
    <svg className="absolute inset-0 w-full h-full pointer-events-none" aria-hidden="true">
      <motion.rect
        x="0.5"
        y="0.5"
        width="99.6%"
        height="99.2%"
        fill="none"
        stroke={color}
        strokeOpacity={0.55}
        strokeWidth={1}
        vectorEffect="non-scaling-stroke"
        initial={{ pathLength: 0 }}
        whileInView={{ pathLength: 1 }}
        viewport={{ once: true, margin: '-8% 0px' }}
        transition={{ duration: 1.1, delay: delay + 0.1, ease: EASE }}
      />
    </svg>
  );
}

function Card({
  i,
  className = '',
  accent,
  children,
}: {
  i: number;
  className?: string;
  accent?: string;
  children: React.ReactNode;
}) {
  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.94 }}
      whileInView={{ opacity: 1, scale: 1 }}
      viewport={{ once: true, margin: '-8% 0px' }}
      transition={{ duration: 0.6, delay: i * 0.09, ease: [0.16, 1, 0.3, 1] }}
      className={`relative p-6 sm:p-8 bg-[#0B0F17]/60 will-change-transform ${className}`}
    >
      <DrawBorder delay={i * 0.09} color={accent} />
      {children}
    </motion.div>
  );
}

function Bar({ value, color, delay = 0 }: { value: number; color: string; delay?: number }) {
  return (
    <div className="h-[6px] bg-white/10 overflow-hidden">
      <motion.div
        className="h-full origin-left rtl:origin-right will-change-transform"
        style={{ backgroundColor: color }}
        initial={{ scaleX: 0 }}
        whileInView={{ scaleX: value / 100 }}
        viewport={{ once: true, margin: '-8% 0px' }}
        transition={{ duration: 1.1, delay, ease: [0.16, 1, 0.3, 1] }}
      />
    </div>
  );
}

export default function BentoMetrics() {
  const { t } = useLanguage();

  const rows = [
    { name: t('1D-CNN baseline', 'نموذج 1D-CNN الأساسي'), sens: 87.2, spec: 96.8, hero: false },
    { name: t('Wrist-only (Lead I)', 'المعصم فقط (القناة I)'), sens: 83.4, spec: 96.0, hero: false },
    { name: t('ischa 2-step hybrid', 'ischa الهجين على خطوتين'), sens: 95.2, spec: 96.0, hero: true },
  ];

  return (
    <section id="metrics" className="ischa-grid bg-[#0B0F17] text-[#F4F5F7] border-t border-white/[0.08] py-20 lg:py-28">
      <div className="max-w-[1440px] mx-auto px-6 sm:px-10">
        <div className="tabular-clinical text-[11px] uppercase tracking-[0.18em] text-[#10B981] mb-4">
          {t('Verified metrics', 'المقاييس المؤكدة')}
        </div>
        <h2 className="font-display font-medium text-[clamp(2rem,4.4vw,3.8rem)] leading-[1.02] tracking-[-0.04em] max-w-[18ch] mb-12">
          {t('Hardware you can verify. Numbers you can reproduce.', 'هاردوير يمكن التحقق منه. وأرقام يمكن إعادة إنتاجها.')}
        </h2>

        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <Card i={0} accent="#FF3B30">
            <div className="tabular-clinical text-[10.5px] uppercase tracking-[0.14em] text-[#8E939D] mb-8">AUROC</div>
            <div className="font-display font-semibold tracking-[-0.045em] leading-none text-[clamp(1.9rem,4vw,3.6rem)]">
              <MetricTicker to={97.86} decimals={2} suffix="%" />
            </div>
            <div className="text-[13px] text-[#F4F5F7]/70 mt-3">{t('Multi-cohort validated', 'تحقق متعدد المجموعات')}</div>
          </Card>

          <Card i={1}>
            <div className="tabular-clinical text-[10.5px] uppercase tracking-[0.14em] text-[#8E939D] mb-8">{t('AMI/N FPR', 'خطأ الأصحاء')}</div>
            <div className="font-display font-semibold tracking-[-0.045em] leading-none text-[clamp(1.9rem,4vw,3.6rem)]">
              <MetricTicker to={0.32} decimals={2} suffix="%" />
            </div>
            <div className="text-[13px] text-[#F4F5F7]/70 mt-3">Conformal α=0.02 · {t('Offline', 'بدون إنترنت')}</div>
          </Card>

          <Card i={2}>
            <div className="tabular-clinical text-[10.5px] uppercase tracking-[0.14em] text-[#8E939D] mb-8">{t('Model size', 'حجم النموذج')}</div>
            <div className="font-display font-semibold tracking-[-0.045em] leading-none text-[clamp(1.9rem,4vw,3.6rem)]">
              <MetricTicker to={324} suffix=" KB" />
            </div>
            <div className="text-[13px] text-[#F4F5F7]/70 mt-3">INT8 · {t('Edge-AI', 'ذكاء اصطناعي محلي')}</div>
          </Card>

          <Card i={3} accent="#10B981">
            <div className="tabular-clinical text-[10.5px] uppercase tracking-[0.14em] text-[#8E939D] mb-8">{t('Target retail', 'السعر المستهدف')}</div>
            <div className="font-display font-semibold tracking-[-0.045em] leading-none text-[clamp(1.9rem,4vw,3.6rem)] text-[#10B981]" dir="ltr">
              $45–$65
            </div>
            <div className="text-[13px] text-[#F4F5F7]/70 mt-3">{t('7x below commercial smartwatches', 'أقل 7 مرات من الساعات التجارية')}</div>
          </Card>

          {/* Sensitivity / specificity comparison */}
          <Card i={4} className="col-span-2 lg:col-span-4">
            <div className="flex items-baseline justify-between gap-4 mb-8">
              <div className="tabular-clinical text-[10.5px] uppercase tracking-[0.14em] text-[#8E939D]">
                {t('Sensitivity / Specificity', 'الحساسية / النوعية')}
              </div>
              <div className="flex gap-5 tabular-clinical text-[10.5px] text-[#8E939D]">
                <span className="inline-flex items-center gap-1.5"><i className="w-2 h-2 bg-[#FF3B30]" />{t('Sensitivity', 'الحساسية')}</span>
                <span className="inline-flex items-center gap-1.5"><i className="w-2 h-2 bg-[#10B981]" />{t('Specificity', 'النوعية')}</span>
              </div>
            </div>
            <div className="space-y-6">
              {rows.map((r, idx) => (
                <div key={r.name} className="grid md:grid-cols-[220px_1fr] gap-3 md:gap-8 items-center">
                  <div className={`text-[14px] ${r.hero ? 'text-white font-semibold' : 'text-[#F4F5F7]/65'}`}>{r.name}</div>
                  <div className="space-y-2.5">
                    {[
                      { v: r.sens, c: '#FF3B30' },
                      { v: r.spec, c: '#10B981' },
                    ].map((b, k) => (
                      <div key={k} className="grid grid-cols-[1fr_56px] items-center gap-3" dir="ltr">
                        <Bar value={b.v} color={b.c} delay={0.2 + idx * 0.15 + k * 0.08} />
                        <span className="tabular-clinical text-[12px] text-end" style={{ color: r.hero ? b.c : '#8E939D' }}>
                          {b.v.toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </Card>
        </div>
      </div>
    </section>
  );
}
