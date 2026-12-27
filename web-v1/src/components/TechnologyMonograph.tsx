import React, { useRef, useState } from 'react';
import { motion, useScroll, useTransform } from 'framer-motion';
import LiveEcgCanvas from './LiveEcgCanvas';
import { useLanguage } from '../i18n/LanguageContext';

type LabMode = 'dsp' | 'gradcam' | 'noise';

export default function TechnologyMonograph() {
  const { t } = useLanguage();
  const [labMode, setLabMode] = useState<LabMode>('dsp');
  const [causalFilter, setCausalFilter] = useState(false);
  const [showGradCam, setShowGradCam] = useState(true);
  const [noiseAmount, setNoiseAmount] = useState(0.85);

  const macroRef = useRef<HTMLDivElement | null>(null);
  const { scrollYProgress: macroScroll } = useScroll({
    target: macroRef,
    offset: ['start end', 'end start'],
  });
  const macroScale = useTransform(macroScroll, [0, 1], [1.14, 1.0]);

  return (
    <section id="technology" className="bg-[#F4F5F7] text-[#0B0F17] py-24 lg:py-36">
      <div className="max-w-[1440px] mx-auto px-6 sm:px-10">
        {/* Editorial Chapter Heading */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-end pb-14 border-b border-[#0B0F17]/12 mb-16">
          <div className="lg:col-span-8">
            <span className="tabular-clinical text-[11px] uppercase tracking-[0.14em] text-[#FF3B30] block mb-4">
              {t('Core Technology & Differentiators', 'التكنولوجيا الأساسية ومزايا الابتكار')}
            </span>
            <h2 className="font-display font-medium text-[clamp(2.35rem,4.8vw,4.25rem)] leading-[1.06] tracking-[-0.04em] text-[#0B0F17]">
              {t('Zero Phase Shift. Explainable TinyML. Zero Leakage.', 'صفر إزاحة طور. ذكاء اصطناعي قابل للتفسير. صفر تسرب بيانات.')}
            </h2>
          </div>
          <div className="lg:col-span-4">
            <p className="text-[15px] leading-relaxed text-[#0B0F17]/65">
              {t(
                "Inspect ischa v4's live 500 Hz signal pipeline directly below — engineered from first principles to preserve ischemic ST-segment morphology in 324 KB INT8 weights on ESP32-S3.",
                'افحص معالجة الإشارة الحية لـ ischa v4 عند تردد 500 Hz بالأسفل — مصممة للحفاظ على شكل قطعة ST الحقيقي وتشغيل أوزان بحجم 324 KB INT8 على شريحة ESP32-S3.'
              )}
            </p>
          </div>
        </div>

        {/* FULL-WIDTH INTERACTIVE 500 Hz SIGNAL LABORATORY */}
        <div className="mb-24 lg:mb-32">
          {/* Precision Instrument Mode Selector Strip */}
          <div className="grid grid-cols-1 md:grid-cols-3 border-t border-b border-[#0B0F17]/15 divide-y md:divide-y-0 md:divide-x divide-[#0B0F17]/15 mb-0">
            {[
              {
                id: 'dsp' as LabMode,
                kicker: 'ZERO-PHASE DSP',
                title: 'θ(ω) = 0 Butterworth filtfilt',
                metric: '0° Phase Skew',
              },
              {
                id: 'gradcam' as LabMode,
                kicker: '10-TEACHER COUNCIL + ECGFOUNDER 10M',
                title: 'Distilled 4-Lead + Conformal + Multi-Task',
                metric: '0.9806 Council',
              },
              {
                id: 'noise' as LabMode,
                kicker: '7-BENCHMARK SAFETY STRESS TEST',
                title: 'SQI · Flatline · EMG · Drift · IMU',
                metric: '100% Gate Pass',
              },
            ].map((tab) => {
              const active = labMode === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setLabMode(tab.id)}
                  className={`text-left px-6 py-5 transition-colors cursor-pointer flex items-center justify-between gap-4 ${
                    active ? 'bg-[#0B0F17] text-[#F4F5F7]' : 'bg-transparent hover:bg-[#0B0F17]/[0.04]'
                  }`}
                >
                  <div>
                    <div
                      className={`tabular-clinical text-[10px] uppercase tracking-[0.12em] mb-1 ${
                        active ? 'text-[#FF3B30]' : 'text-[#0B0F17]/50'
                      }`}
                    >
                      {tab.kicker}
                    </div>
                    <div className="font-display text-[17px] font-medium tracking-[-0.02em]">
                      {tab.title}
                    </div>
                  </div>
                  <span
                    className={`tabular-clinical text-[12px] shrink-0 ${
                      active ? 'text-white' : 'text-[#0B0F17]/60'
                    }`}
                  >
                    {tab.metric}
                  </span>
                </button>
              );
            })}
          </div>

          {/* Embedded Full-Width Obsidian Oscilloscope Canvas */}
          <div className="bg-[#0B0F17] text-[#F4F5F7] px-6 sm:px-10 py-8">
            {/* Top Control Strip */}
            <div className="flex flex-wrap items-center justify-between gap-4 pb-6 border-b border-white/[0.1]">
              {labMode === 'dsp' && (
                <>
                  <div>
                    <span className="tabular-clinical text-[11px] uppercase tracking-[0.1em] text-[#FF3B30] block mb-1">
                      Forward-Backward Butterworth (filtfilt) vs. Causal IIR
                    </span>
                    <p className="text-[14px] text-[#F4F5F7]/70 max-w-[640px]">
                      Toggle the filter below: standard causal wearable filters bend phase and
                      distort the J-point &amp; ST-segment. ischa&apos;s Zero-Phase DSP preserves exact
                      morphology (<span className="tabular-clinical text-white">θ(ω) = 0</span>).
                    </p>
                  </div>
                  <div className="inline-flex border border-white/20">
                    <button
                      type="button"
                      onClick={() => setCausalFilter(false)}
                      className={`px-4 py-2 tabular-clinical text-[11px] uppercase tracking-[0.08em] transition-colors cursor-pointer ${
                        !causalFilter
                          ? 'bg-[#F4F5F7] text-[#0B0F17] font-semibold'
                          : 'text-[#F4F5F7]/60 hover:text-white'
                      }`}
                    >
                      Zero-Phase (θ=0)
                    </button>
                    <button
                      type="button"
                      onClick={() => setCausalFilter(true)}
                      className={`px-4 py-2 tabular-clinical text-[11px] uppercase tracking-[0.08em] transition-colors cursor-pointer ${
                        causalFilter
                          ? 'bg-[#FF3B30] text-white font-semibold'
                          : 'text-[#F4F5F7]/60 hover:text-white'
                      }`}
                    >
                      Causal IIR Distortion
                    </button>
                  </div>
                </>
              )}

              {labMode === 'gradcam' && (
                <>
                  <div>
                    <span className="tabular-clinical text-[11px] uppercase tracking-[0.1em] text-[#FF3B30] block mb-1">
                      Explainable AI · 1D Grad-CAM + 149 Median Beat Clinical Features
                    </span>
                    <p className="text-[14px] text-[#F4F5F7]/70 max-w-[660px]">
                      Fuses <span className="tabular-clinical text-white">1D-CNN</span> deep
                      waveform embeddings with{' '}
                      <span className="tabular-clinical text-white">149</span> engineered features (
                      <span className="tabular-clinical text-white">
                        J+40/60/80ms, ST slope, T/R ratio
                      </span>
                      ). Saliency proves attention locks onto QRS and ischemic ST-T — never noise.
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowGradCam((v) => !v)}
                    className={`px-4 py-2 tabular-clinical text-[11px] uppercase tracking-[0.08em] border transition-colors cursor-pointer ${
                      showGradCam
                        ? 'bg-[#FF3B30] border-[#FF3B30] text-white font-semibold'
                        : 'border-white/25 text-[#F4F5F7]/75 hover:text-white'
                    }`}
                  >
                    1D Grad-CAM Saliency: {showGradCam ? 'ON' : 'OFF'}
                  </button>
                </>
              )}

              {labMode === 'noise' && (
                <>
                  <div>
                    <span className="tabular-clinical text-[11px] uppercase tracking-[0.1em] text-[#FF3B30] block mb-1">
                      6-Benchmark Stress Test · 100% SQI / IMU / 2-of-3 Safety Gates
                    </span>
                    <p className="text-[14px] text-[#F4F5F7]/70 max-w-[620px]">
                      Drag the stress slider to inject motion artifacts, baseline wander, and
                      muscle EMG noise — watch ischa&apos;s filtered clinical waveform stay anchored.
                    </p>
                  </div>
                  <div className="flex items-center gap-4 min-w-[240px]">
                    <span className="tabular-clinical text-[11px] uppercase text-[#F4F5F7]/60">
                      SNR STRESS
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={noiseAmount}
                      onChange={(e) => setNoiseAmount(Number(e.target.value))}
                      aria-label="Inject noise stress level"
                      className="clinical-slider flex-1"
                    />
                    <span className="tabular-clinical text-[12px] text-[#FF3B30] font-semibold w-14 text-right">
                      {noiseAmount < 0.15 ? 'CLEAN' : `${Math.round(25 - noiseAmount * 20)} dB`}
                    </span>
                  </div>
                </>
              )}
            </div>

            {/* Live 60fps Oscilloscope Viewport */}
            <div className="h-[230px] sm:h-[280px] w-full my-2">
              <LiveEcgCanvas
                stElevation={0.78}
                causalDistortion={labMode === 'dsp' && causalFilter ? 1 : 0}
                showReference={labMode === 'dsp' && causalFilter}
                showGradCam={labMode === 'gradcam' && showGradCam}
                frozenBeat={labMode === 'gradcam'}
                noiseLevel={labMode === 'noise' ? noiseAmount : 0}
                speed={0.21}
                showGrid
                strokeColor={labMode === 'dsp' && causalFilter ? '#FF7A70' : '#F4F5F7'}
              />
            </div>

            {/* Bottom Oscilloscope Readout Bar */}
            <div className="pt-4 border-t border-white/[0.1] flex flex-wrap items-center justify-between gap-4 tabular-clinical text-[11px] uppercase tracking-[0.1em] text-[#F4F5F7]/50">
              <span>SAMPLING RATE: 500 Hz · 24-BIT AFE</span>
              <span>
                {labMode === 'dsp'
                  ? causalFilter
                    ? 'STATUS: CAUSAL PHASE SHIFT DISTORTING J-POINT'
                    : 'STATUS: ZERO-PHASE θ(ω) = 0 VERIFIED'
                  : labMode === 'gradcam'
                    ? '10-TEACHER COUNCIL: 0.9806 AUROC · STEMI 95.2% · CONFORMAL 2.08% FPR · V12L r=0.948'
                    : 'SAFETY GATES: 100% CLEAN/FLATLINE/EMG/DRIFT/50HZ/IMU/2-OF-3'}
              </span>
            </div>
          </div>
        </div>

        {/* HARDWARE MACRO + SWISS HAIRLINE SPECIFICATION MONOGRAPH */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-12 lg:gap-16 items-start">
          {/* Left: Seamless Scroll-Parallax Sensor Array Macro */}
          <div ref={macroRef} className="lg:col-span-6">
            <div className="bg-[#0B0F17] overflow-hidden aspect-[5/4] relative">
              <motion.img
                style={{ scale: macroScale }}
                src="/images/ischa-underside-macro.png"
                alt="Macro photograph of ischa CNC-machined 316L stainless-steel dual ECG electrodes and sapphire PPG optical window"
                className="w-full h-full object-cover hardware-mask will-change-transform"
              />
              <div className="absolute bottom-5 left-6 right-6 flex items-center justify-between tabular-clinical text-[11px] uppercase tracking-[0.1em] text-[#F4F5F7]/70">
                <span>DUAL 316L ELECTRODES + SAPPHIRE PPG</span>
                <span>24-BIT MAX30001 / ADS1292R</span>
              </div>
            </div>
          </div>

          {/* Right: Unboxed Hairline Architectural Specification Ledger */}
          <div className="lg:col-span-6 flex flex-col justify-between">
            <div className="mb-10">
              <span className="tabular-clinical text-[11px] uppercase tracking-[0.14em] text-[#FF3B30] block mb-3">
                Edge Hardware &amp; Scientific Rigor
              </span>
              <h3 className="font-display text-[30px] sm:text-[38px] font-medium tracking-[-0.035em] leading-[1.08] text-[#0B0F17]">
                324 KB Offline Intelligence. Multi-Task Clinical Suite.
              </h3>
            </div>

            <div className="border-t border-[#0B0F17]/15 divide-y divide-[#0B0F17]/12">
              {[
                {
                  key: 'TinyML Edge-First (v4)',
                  metric: '324 KB INT8 · Δ = 0.00017',
                  detail:
                    'Runs completely offline on ESP32-S3 with MAX30001 + esp-nn SIMD. Chest 4-Lead (324 KB) + Wrist 1-Lead (323 KB) + Personal Baseline Delta (32 KB) + Conformal Gate (0.72 KB).',
                },
                {
                  key: '10-Teacher Council + Conformal Gate',
                  metric: '0.9806 Council · 2.08% FPR',
                  detail:
                    'Distills ECG-FM (32.0%), ECGFounder 10M (24.8%), CODE-ResNet1D (17.1%), ResNet-SE, Inception1D & Clinical XGBoost. Conformal Gate delivers 90.4% Sens / 97.9% Spec on 92.5% decisive scans.',
                },
                {
                  key: 'DSA Angiography & Culprit Artery',
                  metric: '95.2% STEMI · LAD 0.818 / RCA 0.800',
                  detail:
                    'Evaluated on n=2,691 held-out angiography records: STEMI recall 95.24% (200/210), NSTEMI 73.54% (139/189), plus 9.5 KB INT8 culprit artery localization & VF/VT watch (84.8% Sens).',
                },
                {
                  key: 'Virtual 12-Lead & Personal Baseline',
                  metric: 'V12L r = 0.948 · Real Patient 0.915',
                  detail:
                    'Companion Virtual 12-Lead reconstructs V1/V3/V4/V6 at mean Pearson r = 0.9475 (median 0.968–0.989); Personal Baseline hits 0.9152 AUROC (97.3% Sens) on real longitudinal patients + 100% Safety Gates.',
                },
              ].map((row) => (
                <div key={row.key} className="py-6 grid grid-cols-1 sm:grid-cols-12 gap-3 items-baseline">
                  <div className="sm:col-span-5">
                    <div className="font-display text-[17px] font-medium text-[#0B0F17]">
                      {row.key}
                    </div>
                    <div className="tabular-clinical text-[12px] text-[#FF3B30] font-semibold mt-1">
                      {row.metric}
                    </div>
                  </div>
                  <p className="sm:col-span-7 text-[14px] leading-relaxed text-[#0B0F17]/68">
                    {row.detail}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
