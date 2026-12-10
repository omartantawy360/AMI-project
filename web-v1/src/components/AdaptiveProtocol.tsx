import React, { useRef, useState } from 'react';
import { motion, useMotionValueEvent, useScroll, useSpring, useTransform } from 'framer-motion';
import LiveEcgCanvas from './LiveEcgCanvas';
import { useLanguage } from '../i18n/LanguageContext';

const STAGES = [
  {
    num: '01',
    short: 'Background Guard',
    shortAr: 'المراقبة الصامتة',
    kicker: 'IMU + PPG · 24/7 PASSIVE GUARD',
    title: 'Silent Background Guard',
    titleAr: 'الحراسة الصامتة في الخلفية (IMU + PPG)',
    body: 'Continuous 24/7 rest-state and pulse anomaly monitoring with minimal battery drain. When IMU confirms rest and PPG detects an anomalous hemodynamic shift, ischa cues a rapid scan.',
    bodyAr: 'مراقبة مستمرة للنبض وحالة السكون على مدار الساعة بأقل استهلاك للبطارية. عند رصد أي اضطراب نبضي أثناء الراحة، يطلب الجهاز مسحاً سريعاً.',
    telemetry: [
      { label: 'Sensors', value: 'IMU + Optical PPG' },
      { label: 'Duty Cycle', value: '24/7 Ultra-Low Power' },
      { label: 'Trigger', value: 'Rest-State Pulse Anomaly' },
    ],
  },
  {
    num: '02',
    short: '30s Wrist Scan',
    shortAr: 'فحص المعصم 30 ثانية',
    kicker: 'LEAD I · ZERO-PHASE 0.5–40 Hz',
    title: '30-Second Wrist Scan',
    titleAr: 'فحص المعصم في 30 ثانية (Lead I)',
    body: 'Touch the stainless-steel bezel for 30s. Zero-Phase filtering (0.5–40 Hz) preserves true ST-segment & J-point morphology. 80.2% of cases are resolved instantly on the wrist.',
    bodyAr: 'المس الإطار المعدني لمدة 30 ثانية. تحافظ فلترة Zero-Phase (0.5–40 Hz) على شكل نقطة J-point وقطعة ST، ويتم حسم 80.2% من الحالات فوراً من المعصم.',
    telemetry: [
      { label: 'Resolved on Wrist', value: '80.2% of Cases' },
      { label: 'DSP Passband', value: '0.5–40 Hz · θ(ω) = 0' },
      { label: 'Capture Duration', value: '30 Seconds (Lead I)' },
    ],
  },
  {
    num: '03',
    short: '15s Chest Touch',
    shortAr: 'لمس الصدر 15 ثانية',
    kicker: 'PRECORDIAL V2 · AMBIGUOUS GRAY ZONE (19.8%)',
    title: '15-Second Chest Touch Escalation',
    titleAr: 'تصعيد لمس الصدر لمدة 15 ثانية (V2)',
    body: 'Only for the ambiguous gray zone (19.8% of cases), the band prompts: "Hold the band against your chest for 15 seconds" — unlocking full 3-lead coverage (I, II, V2).',
    bodyAr: 'لحالات منطقة الشك فقط (19.8% من الفحوصات)، يطلب السوار وضعه على الصدر لـ 15 ثانية فقط — لفتح تغطية 3 قنوات كاملة (I, II, V2).',
    telemetry: [
      { label: 'Escalation Rate', value: '19.8% Gray Zone Only' },
      { label: 'Unlocked Leads', value: 'Lead I, II, V2' },
      { label: 'Capture Duration', value: '15 Seconds' },
    ],
  },
  {
    num: '04',
    short: 'Edge-AI & SOS',
    shortAr: 'قرار فوري وتنبيه طوارئ',
    kicker: '1D-CNN + 500 Hz J-POINT FUSION · BLE 5.0',
    title: 'Instant Edge-AI Decision & SOS',
    titleAr: 'قرار الذكاء الاصطناعي وتنبيه الطوارئ الفوري',
    body: 'On-device 1D-CNN + 500 Hz J-Point Fusion evaluates risk against a 0.30 safety threshold in 10.3 ms and dispatches GPS SOS + a clinical ECG PDF report via BLE 5.0.',
    bodyAr: 'يقيّم نموذج 1D-CNN + 500 Hz الجلطة خلال 10.3 مللي ثانية عند عتبة أمان 0.30 ويرسل إحداثيات GPS وتقرير رسم القلب PDF عبر BLE 5.0.',
    telemetry: [
      { label: 'Safety Threshold', value: '0.30 Risk Gate' },
      { label: 'Edge Inference', value: '10.33 ms · 589 KB INT8' },
      { label: 'Dispatch', value: 'GPS SOS + ECG PDF (BLE 5.0)' },
    ],
  },
];

export default function AdaptiveProtocol() {
  const { t } = useLanguage();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const { scrollYProgress } = useScroll({
    target: containerRef,
    offset: ['start start', 'end end'],
  });
  const smooth = useSpring(scrollYProgress, { stiffness: 120, damping: 24, restDelta: 0.001 });
  const [stageIdx, setStageIdx] = useState(0);

  useMotionValueEvent(smooth, 'change', (latest) => {
    if (latest < 0.25) setStageIdx(0);
    else if (latest < 0.5) setStageIdx(1);
    else if (latest < 0.75) setStageIdx(2);
    else setStageIdx(3);
  });

  const scrollToStage = (idx: number) => {
    const el = containerRef.current;
    if (!el) return;
    const top = el.getBoundingClientRect().top + window.scrollY;
    const scrollable = el.offsetHeight - window.innerHeight;
    const targetY = top + scrollable * (idx * 0.25 + 0.1);
    window.scrollTo({ top: targetY, behavior: 'smooth' });
  };

  const barScale = useTransform(smooth, [0, 1], ['0%', '100%']);
  const stage = STAGES[stageIdx];

  return (
    <section
      id="protocol"
      ref={containerRef}
      className="relative h-[380vh] bg-[#0B0F17] text-[#F4F5F7] border-t border-white/[0.08]"
    >
      <div className="sticky top-0 h-screen w-full overflow-hidden flex flex-col justify-between">
        {/* Top Chapter Bar + Clickable Scrub Tabs */}
        <div className="max-w-[1440px] w-full mx-auto px-6 sm:px-10 pt-24">
          <div className="flex flex-wrap items-baseline justify-between gap-4 mb-5">
            <div>
              <span className="tabular-clinical text-[11px] uppercase tracking-[0.14em] text-[#FF3B30] block mb-1">
                Multi-Tier Adaptive Protocol
              </span>
              <h2 className="font-display text-[22px] sm:text-[28px] font-medium tracking-[-0.03em] text-white">
                Wrist Convenience Meets Chest Accuracy
              </h2>
            </div>

            <div className="flex flex-wrap items-center gap-5 sm:gap-7">
              {STAGES.map((s, idx) => (
                <button
                  key={s.num}
                  type="button"
                  onClick={() => scrollToStage(idx)}
                  className={`tabular-clinical text-[11px] uppercase tracking-[0.1em] transition-colors cursor-pointer pb-1 border-b ${
                    stageIdx === idx
                      ? 'text-white border-[#FF3B30]'
                      : 'text-[#F4F5F7]/40 border-transparent hover:text-[#F4F5F7]/75'
                  }`}
                >
                  {s.num} {t(s.short, s.shortAr)}
                </button>
              ))}
            </div>
          </div>

          <div className="relative h-px w-full bg-white/[0.1]">
            <motion.div className="h-[2px] -top-[0.5px] relative bg-[#FF3B30]" style={{ width: barScale }} />
          </div>
        </div>

        {/* Main Pinned Asymmetric Stage */}
        <div className="max-w-[1440px] w-full mx-auto px-6 sm:px-10 my-auto grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-14 items-center">
          {/* Left Column: Monumental Narrative */}
          <div className="lg:col-span-5">
            <motion.div
              key={stage.num}
              initial={{ opacity: 0, y: 22 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.42, ease: [0.22, 1, 0.36, 1] }}
            >
              <div className="flex items-baseline gap-4 mb-4">
                <span className="tabular-clinical text-[clamp(3.2rem,5.5vw,4.75rem)] font-medium tracking-[-0.05em] leading-none text-[#FF3B30]">
                  {stage.num}
                </span>
                <span className="tabular-clinical text-[11px] uppercase tracking-[0.12em] text-[#F4F5F7]/50">
                  {stage.kicker}
                </span>
              </div>

              <h3 className="font-display text-[30px] sm:text-[40px] font-medium tracking-[-0.035em] leading-[1.1] text-white mb-5">
                {t(stage.title, stage.titleAr)}
              </h3>

              <p className="text-[16px] leading-[1.65] text-[#F4F5F7]/72 mb-8">
                {t(stage.body, stage.bodyAr)}
              </p>

              {/* Hairline Telemetry Specs */}
              <div className="border-t border-white/[0.12] divide-y divide-white/[0.08]">
                {stage.telemetry.map((t) => (
                  <div
                    key={t.label}
                    className="py-3 flex items-center justify-between gap-4 text-[13px]"
                  >
                    <span className="text-[#F4F5F7]/48">{t.label}</span>
                    <span className="tabular-clinical text-[#F4F5F7] font-medium">{t.value}</span>
                  </div>
                ))}
              </div>
            </motion.div>
          </div>

          {/* Right Column: Seamless Unboxed Dark-Studio Stage */}
          <div className="lg:col-span-7">
            <motion.div
              key={`visual-${stageIdx}`}
              initial={{ opacity: 0, scale: 0.985 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
              className="relative w-full min-h-[340px] sm:min-h-[410px] flex flex-col justify-between border-l border-white/[0.08] lg:pl-12"
            >
              {/* STAGE 1 VISUAL: Live Optical PPG + IMU */}
              {stageIdx === 0 && (
                <div className="flex flex-col justify-between h-full gap-8 py-4">
                  <div className="flex items-center justify-between tabular-clinical text-[11px] uppercase tracking-[0.12em] text-[#F4F5F7]/55">
                    <span>OPTICAL PPG · CONTINUOUS STANDBY</span>
                    <span className="text-[#F4F5F7]">RESTING · 68 BPM · IMU 0.02 g</span>
                  </div>
                  <div className="h-52 w-full">
                    <LiveEcgCanvas mode="ppg" speed={0.26} showGrid strokeColor="#F4F5F7" />
                  </div>
                  <div className="flex items-center justify-between pt-4 border-t border-white/[0.08] tabular-clinical text-[11px] text-[#F4F5F7]/45">
                    <span>BACKGROUND GUARD: ACTIVE</span>
                    <span className="text-[#FF3B30]">ANOMALY DETECTED → CUE 30s LEAD I</span>
                  </div>
                </div>
              )}

              {/* STAGE 2 VISUAL: 30s Zero-Phase Lead I + 80.2% Resolution Split */}
              {stageIdx === 1 && (
                <div className="flex flex-col justify-between h-full gap-8 py-4">
                  <div className="flex items-center justify-between tabular-clinical text-[11px] uppercase tracking-[0.12em] text-[#F4F5F7]/55">
                    <span>LEAD I WRIST SCAN · ZERO-PHASE 0.5–40 Hz</span>
                    <span className="text-white">30s STAINLESS BEZEL CONTACT</span>
                  </div>
                  <div className="h-44 w-full">
                    <LiveEcgCanvas
                      stElevation={0.28}
                      speed={0.22}
                      showGrid
                      strokeColor="#F4F5F7"
                    />
                  </div>
                  {/* Monumental 80.2% vs 19.8% Hairline Beam */}
                  <div className="pt-4 border-t border-white/[0.08]">
                    <div className="flex items-baseline justify-between mb-3">
                      <div>
                        <span className="tabular-clinical text-[34px] sm:text-[42px] font-semibold tracking-[-0.04em] text-white">
                          80.2%
                        </span>
                        <span className="ml-2.5 tabular-clinical text-[11px] uppercase tracking-[0.1em] text-[#F4F5F7]/55">
                          Resolved Instantly on Wrist
                        </span>
                      </div>
                      <div className="text-right">
                        <span className="tabular-clinical text-[20px] font-semibold text-[#FF3B30]">
                          19.8%
                        </span>
                        <span className="block tabular-clinical text-[10px] uppercase tracking-[0.1em] text-[#F4F5F7]/45">
                          Escalate to V2
                        </span>
                      </div>
                    </div>
                    <div className="h-1.5 w-full bg-white/[0.1] flex">
                      <div className="h-full bg-[#F4F5F7]" style={{ width: '80.2%' }} />
                      <div className="h-full bg-[#FF3B30]" style={{ width: '19.8%' }} />
                    </div>
                  </div>
                </div>
              )}

              {/* STAGE 3 VISUAL: Edge-Faded Editorial Chest Touch + Anatomical Vector Overlay */}
              {stageIdx === 2 && (
                <div className="relative h-[380px] sm:h-[420px] w-full overflow-hidden">
                  <img
                    src="/images/ischa-chest-touch.png"
                    alt="Holding ischa wristband against chest for 15-second precordial V2 escalation"
                    className="w-full h-full object-cover object-center opacity-85 photo-edge-fade"
                  />
                  <div className="absolute inset-0 bg-gradient-to-r from-[#0B0F17] via-transparent to-[#0B0F17]/75" />
                  <div className="absolute inset-0 bg-gradient-to-t from-[#0B0F17] via-transparent to-transparent" />

                  {/* Surgical Lead Overlay Readout */}
                  <div className="absolute bottom-6 left-6 right-6 flex flex-wrap items-end justify-between gap-4">
                    <div>
                      <span className="tabular-clinical text-[11px] uppercase tracking-[0.12em] text-[#FF3B30] block mb-1">
                        DEVICE VOICE / HAPTIC PROMPT
                      </span>
                      <p className="font-display text-[20px] sm:text-[24px] font-medium text-white max-w-[360px] leading-snug">
                        &ldquo;Hold the band against your chest for 15 seconds.&rdquo;
                      </p>
                    </div>
                    <div className="flex items-center gap-4 tabular-clinical text-[12px]">
                      <span className="px-3 py-1.5 bg-[#0B0F17]/80 border border-white/20 text-white">
                        LEAD I
                      </span>
                      <span className="px-3 py-1.5 bg-[#0B0F17]/80 border border-white/20 text-white">
                        LEAD II
                      </span>
                      <span className="px-3 py-1.5 bg-[#FF3B30] text-white font-semibold">
                        V2 ACTIVE
                      </span>
                    </div>
                  </div>
                </div>
              )}

              {/* STAGE 4 VISUAL: Instant On-Device Edge-AI Risk Gauge & BLE 5.0 SOS */}
              {stageIdx === 3 && (
                <div className="flex flex-col justify-between h-full gap-8 py-4">
                  <div className="flex flex-wrap items-baseline justify-between gap-4">
                    <div>
                      <span className="tabular-clinical text-[11px] uppercase tracking-[0.12em] text-[#FF3B30] block mb-1">
                        ON-DEVICE FUSION RISK SCORE
                      </span>
                      <div className="tabular-clinical text-[clamp(3.2rem,5.5vw,5rem)] font-semibold tracking-[-0.05em] leading-none text-white">
                        0.86{' '}
                        <span className="text-[18px] font-normal text-[#F4F5F7]/40">/ 1.00</span>
                      </div>
                    </div>
                    <div className="text-right tabular-clinical">
                      <div className="text-[12px] text-[#FF3B30] font-semibold uppercase tracking-[0.1em]">
                        EXCEEDS 0.30 THRESHOLD
                      </div>
                      <div className="text-[11px] text-[#F4F5F7]/50 mt-1">
                        LATENCY: 10.33 ms · ESP32-S3
                      </div>
                    </div>
                  </div>

                  {/* Precision Safety Threshold Gauge */}
                  <div>
                    <div className="relative h-2 w-full bg-white/[0.12]">
                      <motion.div
                        initial={{ width: '0%' }}
                        animate={{ width: '86%' }}
                        transition={{ duration: 0.75, ease: [0.22, 1, 0.36, 1] }}
                        className="h-full bg-[#FF3B30]"
                      />
                      <div
                        className="absolute -top-2 -bottom-2 w-[2px] bg-white"
                        style={{ left: '30%' }}
                      />
                    </div>
                    <div className="flex justify-between tabular-clinical text-[10px] uppercase tracking-[0.1em] text-[#F4F5F7]/45 mt-3">
                      <span>0.00 NORMAL</span>
                      <span className="text-white">0.30 SAFETY GATE</span>
                      <span>1.00 AMI ALERT</span>
                    </div>
                  </div>

                  {/* Unboxed Hairline BLE 5.0 SOS Dispatch Readout */}
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-6 pt-6 border-t border-white/[0.1]">
                    <div>
                      <div className="tabular-clinical text-[10px] uppercase tracking-[0.12em] text-[#FF3B30] mb-1">
                        BLE 5.0 DISPATCH
                      </div>
                      <div className="text-[14px] text-white font-medium">GPS SOS Coordinates</div>
                      <div className="text-[12px] text-[#F4F5F7]/50 mt-0.5">
                        Auto-alert emergency contacts &amp; EMS
                      </div>
                    </div>
                    <div>
                      <div className="tabular-clinical text-[10px] uppercase tracking-[0.12em] text-[#F4F5F7]/50 mb-1">
                        CLINICAL ATTACHMENT
                      </div>
                      <div className="text-[14px] text-white font-medium">500 Hz ECG PDF Strip</div>
                      <div className="text-[12px] text-[#F4F5F7]/50 mt-0.5">
                        3-lead trace + Grad-CAM annotations
                      </div>
                    </div>
                    <div>
                      <div className="tabular-clinical text-[10px] uppercase tracking-[0.12em] text-[#F4F5F7]/50 mb-1">
                        OFFLINE GUARANTEE
                      </div>
                      <div className="text-[14px] text-white font-medium">Zero Cloud Needed</div>
                      <div className="text-[12px] text-[#F4F5F7]/50 mt-0.5">
                        589 KB INT8 local decision core
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </motion.div>
          </div>
        </div>

        {/* Bottom Subtle Scrub Cue */}
        <div className="max-w-[1440px] w-full mx-auto px-6 sm:px-10 pb-8 flex items-center justify-between tabular-clinical text-[11px] uppercase tracking-[0.12em] text-[#F4F5F7]/40">
          <span>STAGE {stage.num} OF 04 · ADAPTIVE PROTOCOL</span>
          <span>CONTINUE SCROLLING FOR SIGNAL ARCHITECTURE</span>
        </div>
      </div>
    </section>
  );
}
