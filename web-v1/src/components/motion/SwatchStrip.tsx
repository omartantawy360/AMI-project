import { useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { useLanguage } from '../../i18n/LanguageContext';

const SWATCHES = [
  {
    hex: '#FF3B30',
    bg: '#FF3B30',
    fg: '#FFFFFF',
    name: { en: 'Arterial Vermilion', ar: 'أحمر شرياني' },
    role: { en: 'Early AMI Alert (V2 Escalation)', ar: 'إنذار مبكر بالجلطة (التصعيد إلى V2)' },
    body: {
      en: 'The critical state. The wristband buzzes and asks for a 15-second chest touch on V2/V5 when the wrist scan lands in the ambiguous zone or an ST pattern is flagged.',
      ar: 'الحالة الحرجة. يهتز السوار ويطلب لمسة صدر لمدة 15 ثانية على V2/V5 عندما يقع فحص المعصم في المنطقة الغامضة أو يُرصد نمط ST مريب.',
    },
  },
  {
    hex: '#10B981',
    bg: '#10B981',
    fg: '#0B0F17',
    name: { en: 'Clinical Mint', ar: 'أخضر سريري' },
    role: { en: 'Safe Personal Baseline', ar: 'خط الأساس الشخصي الآمن' },
    body: {
      en: 'Verified-safe state. Your own Delta-ECG baseline is learned on the wrist, so normal variation never raises a false alarm.',
      ar: 'حالة آمنة مؤكدة. يتعلم السوار خط الأساس الخاص بك (Delta-ECG) على المعصم، فلا تُسبب الاختلافات الطبيعية إنذاراً كاذباً.',
    },
  },
  {
    hex: '#0B0F17',
    bg: '#0B0F17',
    fg: '#F4F5F7',
    name: { en: 'Obsidian Carbon', ar: 'كربون أسود' },
    role: { en: '24/7 Silent Guard', ar: 'حارس صامت على مدار الساعة' },
    body: {
      en: 'The OLED surface and the always-on guard: 500 Hz sensing and a 324 KB INT8 model running offline on the ESP32-S3.',
      ar: 'شاشة OLED والحارس الدائم: استشعار 500 هرتز ونموذج INT8 بحجم 324 KB يعمل بدون إنترنت على ESP32-S3.',
    },
  },
  {
    hex: '#F4F5F7',
    bg: '#F4F5F7',
    fg: '#0B0F17',
    name: { en: 'Sterile Surface', ar: 'سطح معقم' },
    role: { en: 'Clinical ECG Paper', ar: 'ورق تخطيط القلب السريري' },
    body: {
      en: 'The clinician view: a local Wi-Fi portal at ER Handoff QR shows the 4-lead strips and the signal-quality verdict, with no cloud involved.',
      ar: 'واجهة الطبيب: بوابة Wi-Fi محلية على ER Handoff QR تعرض شرائط القنوات الثلاث وحكم جودة الإشارة بدون أي سحابة.',
    },
  },
];

/** 4-column Swiss swatch strip; hover / focus / tap expands a card via a `layout` flex-grow transition. */
export default function SwatchStrip() {
  const { t, isAr } = useLanguage();
  const [active, setActive] = useState(0);

  return (
    <div className="flex flex-col md:flex-row gap-0 border border-[#8E939D]/30 overflow-hidden md:h-[440px]" role="list">
      {SWATCHES.map((s, i) => {
        const open = active === i;
        return (
          <motion.button
            key={s.hex}
            type="button"
            role="listitem"
            layout
            aria-expanded={open}
            onMouseEnter={() => setActive(i)}
            onFocus={() => setActive(i)}
            onClick={() => setActive(i)}
            style={{ flexGrow: open ? 3.2 : 1, flexBasis: 0, backgroundColor: s.bg, color: s.fg }}
            transition={{ layout: { duration: 0.6, ease: [0.85, 0, 0.15, 1] } }}
            className={`relative min-w-0 text-start p-5 sm:p-7 flex flex-col justify-between cursor-pointer overflow-hidden outline-none focus-visible:ring-2 focus-visible:ring-white/60 ${
              i > 0 ? 'border-t md:border-t-0 md:border-s border-[#8E939D]/30' : ''
            } ${open ? 'min-h-[300px]' : 'min-h-[92px]'} md:min-h-0`}
          >
            <motion.div layout="position" className="flex items-start justify-between gap-3">
              <span dir="ltr" className="tabular-clinical text-[11px] tracking-[0.14em] opacity-70">
                {String(i + 1).padStart(2, '0')} // {s.hex}
              </span>
            </motion.div>

            <div>
              <AnimatePresence initial={false}>
                {open && (
                  <motion.p
                    key="body"
                    initial={{ opacity: 0, y: 14 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: 8, transition: { duration: 0.15 } }}
                    transition={{ duration: 0.4, delay: 0.18, ease: [0.16, 1, 0.3, 1] }}
                    className="text-[14px] leading-[1.55] max-w-[34ch] mb-5 opacity-90"
                  >
                    {t(s.body.en, s.body.ar)}
                  </motion.p>
                )}
              </AnimatePresence>
              <motion.h3 layout="position" className="font-display font-semibold tracking-[-0.03em] leading-[1.05] text-[clamp(1.3rem,2.4vw,2.2rem)]">
                {t(s.name.en, s.name.ar)}
              </motion.h3>
              <motion.p layout="position" className="tabular-clinical text-[11.5px] sm:text-[12px] mt-2 opacity-75">
                {t(s.role.en, s.role.ar)}
              </motion.p>
            </div>
          </motion.button>
        );
      })}
    </div>
  );
}
