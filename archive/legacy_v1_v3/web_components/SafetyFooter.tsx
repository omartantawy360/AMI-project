import React from 'react';
import { ArrowUp } from 'lucide-react';
import IschaLogo from './IschaLogo';
import { useLanguage } from '../i18n/LanguageContext';

interface SafetyFooterProps {
  onOpenDossier: () => void;
}

export default function SafetyFooter({ onOpenDossier }: SafetyFooterProps) {
  const { t } = useLanguage();
  return (
    <footer className="bg-[#0B0F17] text-[#F4F5F7] border-t border-white/[0.1]">
      {/* Electrical Safety & HIL Verification Monograph */}
      <div className="max-w-[1440px] mx-auto px-6 sm:px-10 pt-24 pb-16">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-12 pb-16 border-b border-white/[0.1]">
          <div className="lg:col-span-5">
            <span className="tabular-clinical text-[11px] uppercase tracking-[0.14em] text-[#FF3B30] block mb-4">
              {t('Electrical Safety & Compliance', 'الأمان الكهربائي والمعايير الهندسية')}
            </span>
            <h2 className="font-display font-medium text-[32px] sm:text-[40px] leading-[1.1] tracking-[-0.035em] text-white mb-5">
              {t('Galvanic Battery Isolation. Hardware-in-the-Loop Verified.', 'عزل كهربائي كامل بالبطارية. موثق باختبارات HIL.')}
            </h2>
            <p className="text-[15px] leading-relaxed text-[#F4F5F7]/60">
              {t(
                'Powered strictly by an isolated 3.7V LiPo battery adhering to IEC 60601-1 principles with zero mains connection, validated directly against physical AFE hardware via Hardware-in-the-Loop (HIL) DAC playback.',
                'يعمل الجهاز حصرياً ببطارية 3.7V معزولة وفق مبادئ IEC 60601-1 بدون أي اتصال بالتيار الكهربائي، مع التحقق المعملي عبر حقن إشارات Fold 10 رقمياً (HIL DAC).'
              )}
            </p>
          </div>

          <div className="lg:col-span-7 grid grid-cols-1 sm:grid-cols-2 border-t border-white/[0.12]">
            {[
              {
                label: 'Power Isolation',
                value: '3.7V LiPo Battery Only',
                sub: 'Zero mains connection during patient electrode contact.',
              },
              {
                label: 'Safety Standard',
                value: 'IEC 60601-1 Principles',
                sub: 'Designed around medical cardiac floating-patient safety limits.',
              },
              {
                label: 'Hardware Verification',
                value: 'HIL DAC Signal Injection',
                sub: 'End-to-end PTB-XL analog replay through 24-bit ECG AFE.',
              },
              {
                label: 'Pipeline Assurance',
                value: '50 / 50 Automated pytest',
                sub: 'Patient-isolated Fold 10 zero-leakage validation suite.',
              },
            ].map((item, idx) => (
              <div
                key={item.label}
                className={`py-6 ${
                  idx % 2 === 1 ? 'sm:pl-8 sm:border-l sm:border-white/[0.1]' : 'sm:pr-8'
                } ${idx >= 2 ? 'border-t border-white/[0.1]' : ''}`}
              >
                <div className="tabular-clinical text-[10px] uppercase tracking-[0.12em] text-[#F4F5F7]/45 mb-2">
                  {item.label}
                </div>
                <div className="font-display text-[19px] font-medium text-white mb-1">
                  {item.value}
                </div>
                <p className="text-[13px] leading-relaxed text-[#F4F5F7]/55">{item.sub}</p>
              </div>
            ))}
          </div>
        </div>

        {/* Required Verbatim Clinical Disclaimer */}
        <div className="py-10 border-b border-white/[0.1] grid grid-cols-1 lg:grid-cols-12 gap-4 items-baseline">
          <div className="lg:col-span-3 tabular-clinical text-[11px] uppercase tracking-[0.14em] text-[#FF3B30] font-semibold">
            {t('Clinical Disclaimer', 'إخلاء المسؤولية السريرية')}
          </div>
          <p className="lg:col-span-9 text-[15px] leading-relaxed text-[#F4F5F7]/82">
            {t(
              'ischa is an educational research prototype and early screening/decision-support alert tool. It is not a replacement for hospital 12-lead ECG diagnosis or emergency medical care.',
              'نظام ischa هو نموذج بحثي تعليمي وأداة إنذار مبكر ودعم قرار، ولا يغني بأي حال عن فحص تخطيط القلب الـ 12 قناة في المستشفى أو الرعاية الطبية الطارئة.'
            )}
          </p>
        </div>

        {/* Monumental Architectural Footer Brand Closure */}
        <div className="pt-14 flex flex-col lg:flex-row lg:items-end justify-between gap-10">
          <div>
            <IschaLogo variant="light" size="xl" />
            <p className="tabular-clinical text-[11px] uppercase tracking-[0.12em] text-[#F4F5F7]/40 mt-5">
              EDGE-AI ACUTE MYOCARDIAL INFARCTION SCREENING · PTB-XL v1.0.3 · ESP32-S3
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-6 text-[13px] text-[#F4F5F7]/60">
            <a href="#problem" className="hover:text-white transition-colors">
              Time is Muscle
            </a>
            <a href="#protocol" className="hover:text-white transition-colors">
              Protocol
            </a>
            <a href="#technology" className="hover:text-white transition-colors">
              Technology
            </a>
            <a href="#benchmarks" className="hover:text-white transition-colors">
              Benchmarks
            </a>
            <a href="#access" className="hover:text-white transition-colors">
              Access
            </a>
            <button
              type="button"
              onClick={onOpenDossier}
              className="text-white hover:text-[#FF3B30] transition-colors cursor-pointer"
            >
              Clinical Dossier
            </button>
            <a
              href="#top"
              aria-label="Back to top"
              className="inline-flex items-center justify-center w-9 h-9 border border-white/20 hover:border-[#FF3B30] text-white transition-colors"
            >
              <ArrowUp className="w-4 h-4" />
            </a>
          </div>
        </div>
      </div>
    </footer>
  );
}
