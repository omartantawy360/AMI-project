import React from 'react';
import { ArrowUpRight } from 'lucide-react';
import { useLanguage } from '../i18n/LanguageContext';

interface AccessEconomicsProps {
  onOpenDossier: () => void;
}

export default function AccessEconomics({ onOpenDossier }: AccessEconomicsProps) {
  const { t } = useLanguage();
  return (
    <section
      id="access"
      className="bg-[#F4F5F7] text-[#0B0F17] py-24 lg:py-36 border-t border-[#0B0F17]/12"
    >
      <div className="max-w-[1440px] mx-auto px-6 sm:px-10">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-14 lg:gap-20 items-start">
          {/* Left Column: Target Users Editorial Monograph (7 cols) */}
          <div className="lg:col-span-7">
            <span className="tabular-clinical text-[11px] uppercase tracking-[0.14em] text-[#FF3B30] block mb-4">
              {t('Target Segments & Clinical Reach', 'الفئات المستهدفة والانتشار السريري')}
            </span>
            <h2 className="font-display font-medium text-[clamp(2.25rem,4.2vw,3.75rem)] leading-[1.06] tracking-[-0.04em] text-[#0B0F17] mb-12">
              {t('Designed for the Populations Cardiac Tech Left Behind.', 'مصمم للفئات التي تجاهلتها تكنولوجيا القلب باهظة الثمن.')}
            </h2>

            <div className="border-t border-[#0B0F17]/15 divide-y divide-[#0B0F17]/12">
              {[
                {
                  num: '01',
                  title: t('High-Risk Patients', 'المرضى ذوو الخطورة العالية'),
                  scope: t('Diabetes · Hypertension · Post-MI · Smokers', 'السكري · ارتفاع الضغط · جلطات سابقة · المدخنون'),
                  desc: t(
                    'Immediate, affordable home ischemia screening for individuals carrying elevated risk of silent or recurrent myocardial infarction.',
                    'فحص منزلي فوري وميسور التكلفة لنقص التروية للأشخاص الأكثر عرضة للجلطة الصامتة أو المتكررة.'
                  ),
                },
                {
                  num: '02',
                  title: t('Seniors Living Alone (55+)', 'كبار السن ومن يعيشون بمفردهم (+55)'),
                  scope: t('Automatic GPS + ECG PDF Alerts · Offline Reliability', 'تنبيه تلقائي بالموقع GPS + تقرير ECG PDF · يعمل بدون إنترنت'),
                  desc: t(
                    'Screenless daily wristband simplicity paired with automatic BLE 5.0 GPS SOS dispatch and clinical ECG strip export for family and paramedics.',
                    'بساطة ارتداء يومية مع إرسال تلقائي لموقع الطوارئ GPS وتقرير رسم القلب للأسرة والإسعاف عبر BLE 5.0.'
                  ),
                },
                {
                  num: '03',
                  title: t('Rural Clinics & Telemedicine Networks', 'العيادات النائية وشبكات التطبيب عن بُعد (B2B)'),
                  scope: t('B2B Chest-Pain Triage · Zero Cloud Dependency', 'فرز حالات آلام الصدر · بدون الحاجة للاتصال الدائم بالسحابة'),
                  desc: t(
                    'Equips underserved primary care clinics and telemedicine triage teams with 3-lead AMI screening at 300x lower cost than hospital ECG carts.',
                    'يزوّد عيادات الرعاية الأولية وفرق التطبيب عن بُعد بفرز دقيق لآلام الصدر بتكلفة أقل بـ 300 مرة من أجهزة المستشفى.'
                  ),
                },
              ].map((seg) => (
                <div key={seg.num} className="py-8 grid grid-cols-1 sm:grid-cols-12 gap-4 items-baseline">
                  <div className="sm:col-span-2 tabular-clinical text-[13px] text-[#FF3B30] font-semibold">
                    {seg.num}
                  </div>
                  <div className="sm:col-span-10">
                    <h3 className="font-display text-[24px] font-medium tracking-[-0.025em] text-[#0B0F17] mb-1.5">
                      {seg.title}
                    </h3>
                    <div className="tabular-clinical text-[11px] uppercase tracking-[0.08em] text-[#0B0F17]/50 mb-3">
                      {seg.scope}
                    </div>
                    <p className="text-[15px] leading-relaxed text-[#0B0F17]/70 max-w-[540px]">
                      {seg.desc}
                    </p>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Right Column: Monumental Unit Economics & Pricing Architecture (5 cols) */}
          <div className="lg:col-span-5 lg:pl-8 lg:border-l lg:border-[#0B0F17]/12">
            <span className="tabular-clinical text-[11px] uppercase tracking-[0.14em] text-[#0B0F17]/55 block mb-4">
              Business Model &amp; Unit Economics
            </span>

            {/* Hardware Monumental Price Block */}
            <div className="pb-10 border-b border-[#0B0F17]/15 mb-10">
              <div className="tabular-clinical text-[clamp(3.2rem,5.5vw,4.75rem)] font-semibold tracking-[-0.05em] leading-none text-[#0B0F17] mb-3">
                $45–$55
              </div>
              <div className="tabular-clinical text-[12px] uppercase tracking-[0.08em] text-[#FF3B30] font-semibold mb-4">
                Hardware Retail · 7× Cheaper Than Smartwatches
              </div>
              <p className="text-[15px] leading-relaxed text-[#0B0F17]/72 mb-6">
                Engineered for mass manufacturing at a{' '}
                <span className="tabular-clinical font-semibold text-[#0B0F17]">~$22</span> Bill of
                Materials, sustaining a{' '}
                <span className="tabular-clinical font-semibold text-[#0B0F17]">~48%</span> gross
                margin without pricing out developing markets.
              </p>

              {/* Crisp Hairline BOM / Margin Ratio Bar */}
              <div>
                <div className="flex justify-between tabular-clinical text-[10px] uppercase tracking-[0.1em] text-[#0B0F17]/55 mb-2">
                  <span>Mass BOM (~$22)</span>
                  <span>Gross Margin (~48%)</span>
                </div>
                <div className="h-2 w-full bg-[#0B0F17]/12 flex">
                  <div className="h-full bg-[#0B0F17]" style={{ width: '44%' }} />
                  <div className="h-full bg-[#FF3B30]" style={{ width: '48%' }} />
                </div>
              </div>
            </div>

            {/* Companion App & B2B Tiers */}
            <div className="space-y-8 mb-10">
              <div>
                <div className="flex items-baseline justify-between gap-4 mb-2">
                  <h3 className="font-display text-[20px] font-medium text-[#0B0F17]">
                    Companion App (Freemium SaaS)
                  </h3>
                  <span className="tabular-clinical text-[13px] font-semibold text-[#0B0F17]">
                    $3–$5 / mo
                  </span>
                </div>
                <p className="text-[14px] leading-relaxed text-[#0B0F17]/68">
                  <strong className="text-[#0B0F17] font-medium">Free local offline SOS alerts</strong>{' '}
                  for every wearer. Optional{' '}
                  <span className="tabular-clinical text-[#0B0F17]">$3–$5/month</span> subscription
                  for cloud ECG history, family monitoring, and cardiologist review.
                </p>
              </div>

              <div className="pt-8 border-t border-[#0B0F17]/12">
                <div className="flex items-baseline justify-between gap-4 mb-2">
                  <h3 className="font-display text-[20px] font-medium text-[#0B0F17]">
                    B2B Partnerships
                  </h3>
                  <span className="tabular-clinical text-[11px] uppercase tracking-[0.08em] text-[#0B0F17]/55">
                    Bulk Licensing
                  </span>
                </div>
                <p className="text-[14px] leading-relaxed text-[#0B0F17]/68">
                  Volume hardware deployment and clinical triage licensing for telemedicine
                  networks, rural clinics, and health insurers.
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={onOpenDossier}
              className="w-full inline-flex items-center justify-between bg-[#0B0F17] hover:bg-[#FF3B30] text-[#F4F5F7] px-6 py-4 text-[13px] uppercase tracking-[0.08em] tabular-clinical font-medium transition-colors cursor-pointer"
            >
              <span>Request Clinical Dossier &amp; Pilot Terms</span>
              <ArrowUpRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      </div>
    </section>
  );
}
