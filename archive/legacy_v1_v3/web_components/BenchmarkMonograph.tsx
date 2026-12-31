import React, { useState } from 'react';
import { motion } from 'framer-motion';
import { useLanguage } from '../i18n/LanguageContext';

type ArtifactTab = 'comparison' | 'gradcam' | 'filter' | 'roc';

const ARTIFACT_TABS: Record<ArtifactTab, { label: string; src: string; caption: string }> = {
  comparison: {
    label: 'Multi-Tier Strategy Comparison',
    src: '/images/multi_tier_hybrid_comparison.png',
    caption: 'Empirical Sensitivity vs. Specificity across all 5 strategies on PTB-XL Held-Out Fold 10 (1,369 records).',
  },
  gradcam: {
    label: '1D Grad-CAM XAI',
    src: '/images/xai_gradcam_ami_explanation.png',
    caption: 'Real 1D Grad-CAM saliency overlay on a true Fold 10 AMI case confirming attention on QRS and ST-segment.',
  },
  filter: {
    label: 'Zero-Phase Filtering',
    src: '/images/filter_comparison.png',
    caption: 'Raw signal vs. Zero-Phase Butterworth (0.5–40 Hz, θ(ω)=0) preserving true J-point & ST morphology.',
  },
  roc: {
    label: '4-Lead Hybrid ROC',
    src: '/images/hybrid_3lead_roc_curve.png',
    caption: 'Receiver Operating Characteristic curve for the 4-Lead (I, II, V2, V5) Hybrid Fusion model on Fold 10.',
  },
};

interface BenchmarkEntry {
  id: string;
  device: string;
  note: string;
  leads: string;
  sensitivity: string;
  sensitivityBar: number;
  specificity: string;
  price: string;
  offlineEdge: string;
  tier?: 'flagship' | 'adaptive';
}

const ROWS: BenchmarkEntry[] = [
  {
    id: 'hospital',
    device: 'Hospital 12-Lead ECG',
    note: 'Stationary clinical cart baseline',
    leads: '12 Leads',
    sensitivity: '87.2% (1D-CNN)',
    sensitivityBar: 87.2,
    specificity: '96.8%',
    price: '$15,000+',
    offlineEdge: 'Stationary',
  },
  {
    id: 'watch',
    device: 'Apple / Samsung Watch',
    note: 'Consumer single-lead AFib wearable',
    leads: '1 Lead (I)',
    sensitivity: 'Misses ~29–36% (AFib only)',
    sensitivityBar: 34,
    specificity: 'N/A for AMI',
    price: '$400+',
    offlineEdge: 'No AMI clearance',
  },
  {
    id: 'ischa-v4-council',
    device: 'ischa v4 (10-Teacher Council)',
    note: 'ECGFounder 10M + ECG-FM 800k + CODE-ResNet1D + XResNet1D101 (server reference)',
    leads: '12L → 4L Council',
    sensitivity: '0.9806 AMI/Norm · 0.9417 MI/All',
    sensitivityBar: 98.1,
    specificity: '0.8670 ACS/OMI (DSA)',
    price: 'Research',
    offlineEdge: 'Teacher -> Distilled',
    tier: 'adaptive',
  },
  {
    id: 'ischa-v4',
    device: 'ischa v4 (Edge-AI + Conformal + Multi-Task)',
    note: '324 KB INT8 · Conformal 90.4% Sens / 2.08% FPR · Culprit LAD 0.818 · V12L r=0.948',
    leads: '4 Leads (I, II, V2, V5)',
    sensitivity: '95.2% STEMI · 73.5% NSTEMI',
    sensitivityBar: 95.2,
    specificity: '97.9% Conformal (92.5% cov.)',
    price: '$45–$55',
    offlineEdge: 'Yes (324 KB INT8)',
    tier: 'flagship',
  },
];

export default function BenchmarkMonograph() {
  const { t } = useLanguage();
  const [activeTab, setActiveTab] = useState<ArtifactTab>('comparison');
  return (
    <section
      id="benchmarks"
      className="bg-[#F4F5F7] text-[#0B0F17] py-24 lg:py-32 border-t border-[#0B0F17]/12"
    >
      <div className="max-w-[1440px] mx-auto px-6 sm:px-10">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-end mb-16">
          <div className="lg:col-span-8">
            <span className="tabular-clinical text-[11px] uppercase tracking-[0.14em] text-[#FF3B30] block mb-4">
              {t('Verified Benchmark Comparison', 'مقارنة النتائج السريرية الموثقة')}
            </span>
            <h2 className="font-display font-medium text-[clamp(2.25rem,4.4vw,3.9rem)] leading-[1.06] tracking-[-0.04em] text-[#0B0F17]">
              {t('Outperforming Single-Lead Watches. Matching Clinical Screening at $45–$55.', 'يتفوق على ساعات القناة الواحدة. ويضاهي فحص المستشفى بسعر $45–$55.')}
            </h2>
          </div>
          <div className="lg:col-span-4 lg:text-right">
            <span className="tabular-clinical text-[11px] uppercase tracking-[0.1em] text-[#0B0F17]/55">
              PTB-XL FOLD 10 (N=2,055) · ACS/OMI (N=2,691)
            </span>
          </div>
        </div>

        {/* Unboxed Swiss Hairline Specification Table */}
        <div className="overflow-x-auto border-t-2 border-[#0B0F17]">
          <table className="w-full text-left border-collapse min-w-[820px]">
            <thead>
              <tr className="border-b border-[#0B0F17]/20 tabular-clinical text-[11px] uppercase tracking-[0.1em] text-[#0B0F17]/55">
                <th className="py-5 pr-6 font-medium">System</th>
                <th className="py-5 px-4 font-medium">Leads</th>
                <th className="py-5 px-4 font-medium">AMI Sensitivity</th>
                <th className="py-5 px-4 font-medium">Specificity</th>
                <th className="py-5 px-4 font-medium">Price</th>
                <th className="py-5 pl-4 text-right font-medium">Offline Wearable</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#0B0F17]/12">
              {ROWS.map((row) => {
                const isFlagship = row.tier === 'flagship';
                const isAdaptive = row.tier === 'adaptive';
                return (
                  <tr
                    key={row.id}
                    className={`transition-colors ${
                      isFlagship
                        ? 'bg-[#0B0F17] text-[#F4F5F7]'
                        : isAdaptive
                          ? 'bg-[#0B0F17]/[0.045]'
                          : 'hover:bg-[#0B0F17]/[0.025]'
                    }`}
                  >
                    <td className={`py-7 pr-6 align-top ${isFlagship ? 'pl-5' : ''}`}>
                      <div className="font-display text-[19px] font-medium tracking-[-0.02em]">
                        {row.device}
                      </div>
                      <div
                        className={`text-[12px] mt-1 ${
                          isFlagship ? 'text-[#F4F5F7]/55' : 'text-[#0B0F17]/55'
                        }`}
                      >
                        {row.note}
                      </div>
                    </td>

                    <td className="py-7 px-4 align-top tabular-clinical text-[13px]">
                      {row.leads}
                    </td>

                    <td className="py-7 px-4 align-top min-w-[230px]">
                      <div
                        className={`tabular-clinical text-[14px] mb-2.5 ${
                          isFlagship
                            ? 'text-[#FF3B30] font-semibold'
                            : isAdaptive
                              ? 'text-[#0B0F17] font-semibold'
                              : ''
                        }`}
                      >
                        {row.sensitivity}
                      </div>
                      <div
                        className={`h-[3px] w-full overflow-hidden ${
                          isFlagship ? 'bg-white/15' : 'bg-[#0B0F17]/12'
                        }`}
                      >
                        <motion.div
                          initial={{ width: '0%' }}
                          whileInView={{ width: `${row.sensitivityBar}%` }}
                          viewport={{ once: true, amount: 0.4 }}
                          transition={{ duration: 0.9, ease: [0.22, 1, 0.36, 1] }}
                          className={`h-full ${
                            isFlagship
                              ? 'bg-[#FF3B30]'
                              : isAdaptive
                                ? 'bg-[#0B0F17]'
                                : 'bg-[#0B0F17]/35'
                          }`}
                        />
                      </div>
                    </td>

                    <td className="py-7 px-4 align-top tabular-clinical text-[14px] font-medium">
                      {row.specificity}
                    </td>

                    <td
                      className={`py-7 px-4 align-top tabular-clinical text-[15px] ${
                        isFlagship || isAdaptive ? 'font-semibold' : ''
                      }`}
                    >
                      {row.price}
                    </td>

                    <td
                      className={`py-7 pl-4 text-right align-top tabular-clinical text-[13px] ${
                        isFlagship ? 'pr-5 text-white font-medium' : ''
                      }`}
                    >
                      {row.offlineEdge}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {/* Actual Python Pipeline Diagnostic Artifacts Panel */}
        <motion.div
          initial={{ opacity: 0, y: 24 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.2 }}
          transition={{ duration: 0.6, ease: [0.22, 1, 0.36, 1] }}
          className="mt-14 border border-[#0B0F17]/15 bg-white p-6 sm:p-8 space-y-6"
        >
          <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-[#0B0F17]/12">
            <div>
              <span className="tabular-clinical text-[11px] uppercase tracking-[0.14em] text-[#FF3B30] block">
                Actual Python Pipeline Diagnostic Artifacts
              </span>
              <h3 className="font-display text-xl font-medium text-[#0B0F17] mt-1">
                PTB-XL Fold 10 &amp; ACS/OMI Angiography Plots (v4 INT8 Δ = 0.00017)
              </h3>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {(Object.keys(ARTIFACT_TABS) as ArtifactTab[]).map((tab) => (
                <button
                  key={tab}
                  type="button"
                  onClick={() => setActiveTab(tab)}
                  className={`px-3 py-1.5 tabular-clinical text-[11px] border transition-colors ${
                    activeTab === tab
                      ? 'bg-[#0B0F17] text-[#F4F5F7] border-[#0B0F17] font-semibold'
                      : 'bg-[#F4F5F7] text-[#0B0F17]/75 border-[#0B0F17]/15 hover:text-[#0B0F17]'
                  }`}
                >
                  {ARTIFACT_TABS[tab].label}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
            <div className="lg:col-span-8 bg-[#F4F5F7] border border-[#0B0F17]/10 p-3 flex items-center justify-center">
              <img
                src={ARTIFACT_TABS[activeTab].src}
                alt={ARTIFACT_TABS[activeTab].label}
                className="max-h-[360px] w-auto object-contain"
              />
            </div>
            <div className="lg:col-span-4 space-y-3">
              <div className="tabular-clinical text-[10px] uppercase tracking-wider text-[#FF3B30]">
                ARTIFACT NOTES
              </div>
              <h4 className="font-display text-lg font-medium text-[#0B0F17]">
                {ARTIFACT_TABS[activeTab].label}
              </h4>
              <p className="text-sm text-[#0B0F17]/70 leading-relaxed">
                {ARTIFACT_TABS[activeTab].caption}
              </p>
              <div className="p-3.5 bg-[#F4F5F7] border border-[#0B0F17]/10 tabular-clinical text-[11px] space-y-1 text-[#0B0F17]/75">
                <div>COHORT: PTB-XL v1.0.3 (21,799 records)</div>
                <div>TEST SPLIT: Fold 10 (1,369 records)</div>
                <div>AMI / NORM: 415 / 954 (Zero Leakage)</div>
              </div>
            </div>
          </div>
        </motion.div>
      </div>
    </section>
  );
}
