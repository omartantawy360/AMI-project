import React, { useRef, useState } from 'react';
import { AnimatePresence, motion, MotionValue, useMotionValueEvent, useScroll, useSpring, useTransform } from 'framer-motion';
import { useLanguage } from '../i18n/LanguageContext';

interface HardwareLayer {
  id: string;
  layer: string;
  layerAr: string;
  part: string;
  partAr: string;
  role: string;
  roleAr: string;
  specs: string[];
  bomMass: string;
  bomProto: string;
}

const HARDWARE_LAYERS: HardwareLayer[] = [
  {
    id: 'bezel',
    layer: 'LAYER 01 · BIOPOTENTIAL INTERFACE',
    layerAr: 'الطبقة 01 · الأقطاب الطبية',
    part: '316L Medical Stainless-Steel Bezel',
    partAr: 'إطار وأقطاب ستانلس ستيل طبي 316L',
    role: 'Dry backplate wrist contact (LA) + outer conductive ring (RA) + chest V2 contact surface.',
    roleAr: 'قطب معصم خلفي (LA) + إطار خارجي (RA) + سطح تلامس مع الصدر (V2) بدون أي جل.',
    specs: ['No wet gel required', '316L surgical steel', 'Lead I + V2 touch'],
    bomMass: '$1.50',
    bomProto: '$4.00',
  },
  {
    id: 'mcu',
    layer: 'LAYER 02 · EDGE-AI COMPUTE CORE',
    layerAr: 'الطبقة 02 · معالج الذكاء الاصطناعي',
    part: 'ESP32-S3 Dual-Core MCU',
    partAr: 'معالج ESP32-S3 ثنائي النواة',
    role: 'Executes Zero-Phase DSP and quantized 324 KB INT8 1D-CNN suite locally in 10.33 ms offline.',
    roleAr: 'ينفذ فلترة Zero-Phase وتشغيل حزمة 324 KB INT8 محلياً في 10.33 مللي ثانية بدون إنترنت.',
    specs: ['Vector DSP', '8MB PSRAM + BLE 5.0', '324 KB INT8'],
    bomMass: '$3.50',
    bomProto: '$6.00',
  },
  {
    id: 'afe',
    layer: 'LAYER 03 · CLINICAL ANALOG FRONT-END',
    layerAr: 'الطبقة 03 · شريحة استشعار القلب',
    part: 'MAX30001 / ADS1292R (24-Bit AFE)',
    partAr: 'شريحة MAX30001 / ADS1292R الطبية',
    role: 'Ultra-low-power 24-bit ECG analog front-end capturing 500 Hz ST-segment fidelity.',
    roleAr: 'واجهة تناظرية فائقة التوفير بدقة 24-bit لالتقاط قطعة ST بتردد 500 Hz.',
    specs: ['18–24 bit ADC', '500 Hz sampling', 'High CMRR SPI'],
    bomMass: '$9.50–$10.50',
    bomProto: '$18.00–$25.00',
  },
  {
    id: 'sensors',
    layer: 'LAYER 04 · 24/7 BACKGROUND GUARD',
    layerAr: 'الطبقة 04 · الحراسة الخلفية والحركة',
    part: 'MAX30102 PPG + 6-Axis IMU',
    partAr: 'مستشعر نبض MAX30102 + حساس حركة IMU',
    role: 'Continuous optical pulse & motion gating to block captures during movement.',
    roleAr: 'مراقبة مستمرة للنبض ومنع القياس أثناء الحركة لتجنب الإنذارات الكاذبة.',
    specs: ['Resting guard', 'Motion rejection', 'Triggers ECG scan'],
    bomMass: '$3.00',
    bomProto: '$5.50',
  },
  {
    id: 'power',
    layer: 'LAYER 05 · ISOLATION & POWER',
    layerAr: 'الطبقة 05 · العزل الكهربائي والبطارية',
    part: 'Isolated 3.7V LiPo Cell & 4L PCB',
    partAr: 'بطارية 3.7V معزولة وبوردة 4 طبقات',
    role: 'Battery-only isolation aligned with IEC 60601-1 safety principles (zero AC mains).',
    roleAr: 'عزل كامل عن التيار الكهربائي وفق معايير IEC 60601-1 واختبار HIL DAC.',
    specs: ['Zero AC mains', 'HIL DAC verified', 'Total Mass BOM ~$22'],
    bomMass: '$4.50',
    bomProto: '$11.00',
  },
];

function CadLayerButton({
  layer,
  idx,
  smoothProgress,
  isSel,
  onSelect,
  t,
}: {
  layer: HardwareLayer;
  idx: number;
  smoothProgress: MotionValue<number>;
  isSel: boolean;
  onSelect: () => void;
  t: (en: string, ar: string) => string;
}) {
  // GPU-driven Y separation without React re-renders on every scroll tick
  const maxOffset = (idx - 2) * 18;
  const y = useTransform(smoothProgress, [0.05, 0.82], [0, maxOffset]);

  return (
    <motion.button
      type="button"
      onClick={onSelect}
      style={{ y }}
      whileHover={{ x: 4 }}
      transition={{ duration: 0.2 }}
      className={`relative w-full text-start px-4 py-3 border transition-colors flex items-center justify-between gap-4 cursor-pointer will-change-transform ${
        isSel
          ? 'bg-[#0B0F17] border-transparent text-white'
          : 'bg-[#0B0F17]/60 border-white/[0.08] text-white/70 hover:border-white/25'
      }`}
    >
      {isSel && (
        <motion.span
          layoutId="hw-active-layer"
          className="absolute inset-0 border border-[#FF3B30] pointer-events-none"
          transition={{ type: 'spring', stiffness: 360, damping: 30 }}
        />
      )}
      <div className="relative z-10">
        <div className="tabular-clinical text-[10px] text-[#FF3B30]">{t(layer.layer, layer.layerAr)}</div>
        <div className="font-display font-medium text-sm text-white mt-0.5">{t(layer.part, layer.partAr)}</div>
      </div>
      <div className="relative z-10 tabular-clinical text-xs text-end shrink-0">
        <div className="text-white font-semibold">{layer.bomMass}</div>
        <div className="text-[10px] text-white/45">1k+ BOM</div>
      </div>
    </motion.button>
  );
}

export default function HardwareBlueprint() {
  const { t } = useLanguage();
  const trackRef = useRef<HTMLDivElement | null>(null);
  const { scrollYProgress } = useScroll({
    target: trackRef,
    offset: ['start start', 'end end'],
  });
  const smoothProgress = useSpring(scrollYProgress, { stiffness: 140, damping: 24, restDelta: 0.001 });
  const explodeTransform = useTransform(smoothProgress, [0.05, 0.82], [0, 100]);

  const [spreadPct, setSpreadPct] = useState(0);
  const [selectedId, setSelectedId] = useState('afe');

  useMotionValueEvent(explodeTransform, 'change', (v) => {
    const rounded = Math.max(0, Math.min(100, Math.round(v)));
    setSpreadPct((prev) => (prev === rounded ? prev : rounded));
  });

  const active = HARDWARE_LAYERS.find((l) => l.id === selectedId) ?? HARDWARE_LAYERS[2];

  return (
    <section id="hardware" className="ischa-grid bg-[#0B0F17] text-[#F4F5F7] border-t border-white/[0.08]">
      <div className="max-w-[1440px] mx-auto px-6 sm:px-10">
        <div ref={trackRef} className="lg:h-[230vh] relative py-20 lg:py-0">
          <div className="lg:sticky lg:top-0 lg:h-screen flex flex-col justify-center space-y-8">
            <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
              <div className="max-w-2xl">
                <span className="tabular-clinical text-[11px] uppercase tracking-[0.14em] text-[#FF3B30] block mb-3">
                  {t('Exploded Hardware Architecture · 230vh Scroll CAD', 'الهندسة التفكيكية للهاردوير · تفكيك مع التمرير')}
                </span>
                <h2 className="font-display font-medium text-[clamp(2rem,4vw,3.4rem)] leading-[1.05] tracking-[-0.04em]">
                  {t('Inside the $22 Mass-Production Band', 'مكونات السوار بتكلفة تصنيع $22')}
                </h2>
              </div>
              <div className="tabular-clinical text-[11px] px-3.5 py-2 border border-white/15 bg-[#0D0F12]">
                {t('CAD SEPARATION:', 'نسبة التفكيك:')} <strong className="text-[#10B981]">{spreadPct}%</strong>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
              {/* Scroll-Exploded 5-Layer CAD Stack */}
              <div className="lg:col-span-6 bg-[#0D0F12] border border-white/[0.08] p-6 space-y-2">
                <div className="tabular-clinical text-[10px] uppercase tracking-wider text-white/45 mb-3">
                  {t('SCROLL TO SEPARATE · CLICK LAYER TO INSPECT BOM', 'مرر للفصل · اضغط على أي طبقة لفحص التكلفة')}
                </div>
                <div className="py-10 space-y-1.5">
                  {HARDWARE_LAYERS.map((layer, idx) => (
                    <CadLayerButton
                      key={layer.id}
                      layer={layer}
                      idx={idx}
                      smoothProgress={smoothProgress}
                      isSel={layer.id === selectedId}
                      onSelect={() => setSelectedId(layer.id)}
                      t={t}
                    />
                  ))}
                </div>
                <div className="pt-4 mt-2 border-t border-white/10 flex items-center justify-between tabular-clinical text-xs">
                  <span className="text-white/55">{t('TOTAL ESTIMATED BOM:', 'إجمالي التكلفة التقديرية:')}</span>
                  <span className="text-[#10B981] font-semibold text-sm">~$22.00 Mass / ~$45–$52 Proto</span>
                </div>
              </div>

              {/* Active Layer Details */}
              <div className="lg:col-span-6 space-y-5">
                <AnimatePresence mode="wait">
                  <motion.div
                    key={active.id}
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -10 }}
                    transition={{ duration: 0.25, ease: [0.16, 1, 0.3, 1] }}
                    className="bg-[#0D0F12] border border-white/[0.08] p-6 space-y-5"
                  >
                    <div>
                      <span className="tabular-clinical text-[11px] text-[#FF3B30] uppercase tracking-wider">
                        {t(active.layer, active.layerAr)}
                      </span>
                      <h3 className="font-display text-2xl font-medium text-white mt-1">{t(active.part, active.partAr)}</h3>
                      <p className="text-sm text-white/65 leading-relaxed mt-2">{t(active.role, active.roleAr)}</p>
                    </div>

                    <div className="flex flex-wrap gap-2">
                      {active.specs.map((sp) => (
                        <span
                          key={sp}
                          className="px-3 py-1 bg-[#0B0F17] border border-white/10 tabular-clinical text-xs text-white/85"
                        >
                          {sp}
                        </span>
                      ))}
                    </div>

                    <div className="grid grid-cols-2 gap-4 pt-4 border-t border-white/10 tabular-clinical">
                      <div>
                        <div className="text-[10px] text-white/45">MASS PRODUCTION (1k+ UNITS)</div>
                        <div className="text-xl font-semibold text-[#10B981] mt-0.5">{active.bomMass}</div>
                      </div>
                      <div>
                        <div className="text-[10px] text-white/45">PROTOTYPE UNIT</div>
                        <div className="text-xl font-semibold text-white mt-0.5">{active.bomProto}</div>
                      </div>
                    </div>
                  </motion.div>
                </AnimatePresence>

                <div className="bg-[#0D0F12] border border-white/[0.08] p-5 tabular-clinical text-[11px] space-y-1.5">
                  <div className="text-white/45 uppercase text-[10px]">HARDWARE SIGNAL &amp; EDGE-AI PATH</div>
                  <div className="text-white/85 leading-relaxed">
                    Dry 316L Bezel &rarr; <span className="text-[#10B981]">MAX30001 / ADS1292R (24-bit, 500 Hz)</span>{' '}
                    &rarr; SPI &rarr; <span className="text-[#FF3B30]">ESP32-S3 (589 KB INT8 in 10.33 ms)</span> &rarr;{' '}
                    BLE 5.0 SOS
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
