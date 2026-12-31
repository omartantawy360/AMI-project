import SwatchStrip from './motion/SwatchStrip';
import KineticText from './motion/KineticText';
import { useLanguage } from '../i18n/LanguageContext';

export default function DesignSystemSection() {
  const { t } = useLanguage();
  return (
    <section id="system" className="ischa-grid bg-[#0B0F17] text-[#F4F5F7] border-t border-white/[0.08] py-20 lg:py-28">
      <div className="max-w-[1440px] mx-auto px-6 sm:px-10">
        <div className="tabular-clinical text-[11px] uppercase tracking-[0.18em] text-[#FF3B30] mb-4">
          {t('Signal language', 'لغة الإشارات')}
        </div>
        <KineticText
          as="h2"
          className="font-display font-medium text-[clamp(2rem,4.4vw,3.8rem)] leading-[1.02] tracking-[-0.04em] max-w-[18ch] mb-12"
          lines={[t('Four colors.', 'أربعة ألوان.'), t('Four clinical states.', 'أربع حالات سريرية.')]}
        />
        <SwatchStrip />
      </div>
    </section>
  );
}
