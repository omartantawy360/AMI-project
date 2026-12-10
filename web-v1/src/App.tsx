import React, { useCallback, useMemo, useState } from 'react';
import { LanguageProvider, useLanguage } from './i18n/LanguageContext';
import Navbar from './components/Navbar';
import IntroSplash from './components/motion/IntroSplash';
import EscalationSimulator from './components/motion/EscalationSimulator';
import BentoMetrics from './components/motion/BentoMetrics';
import DesignSystemSection from './components/DesignSystemSection';
import { INTRO_FLAG, IntroContext, IntroPhase, shouldPlayIntro } from './components/motion/IntroContext';
import TacticalHud from './components/TacticalHud';
import HeroCinema from './components/HeroCinema';
import GoldenHourScrub from './components/GoldenHourScrub';
import AdaptiveProtocol from './components/AdaptiveProtocol';
import TechnologyMonograph from './components/TechnologyMonograph';
import BenchmarkMonograph from './components/BenchmarkMonograph';
import AccessEconomics from './components/AccessEconomics';
import HardwareBlueprint from './components/HardwareBlueprint';
import SafetyFooter from './components/SafetyFooter';
import DossierModal from './components/DossierModal';

function AppShell() {
  const [dossierOpen, setDossierOpen] = useState(false);
  const { t } = useLanguage();
  const [phase, setPhase] = useState<IntroPhase>(() => (shouldPlayIntro() ? 'playing' : 'done'));

  const handoff = useCallback(() => setPhase((p) => (p === 'playing' ? 'handoff' : p)), []);
  const done = useCallback(() => setPhase('done'), []);
  const replay = useCallback(() => {
    try {
      window.sessionStorage.removeItem(INTRO_FLAG);
    } catch {
      /* ignore */
    }
    window.scrollTo({ top: 0, behavior: 'auto' });
    setPhase('playing');
  }, []);
  const intro = useMemo(() => ({ phase, ready: phase !== 'playing' }), [phase]);

  return (
    <IntroContext.Provider value={intro}>
    <div className="min-h-screen bg-[#0B0F17] text-[#F4F5F7] antialiased relative">
      {phase !== 'done' && <IntroSplash key="intro" phase={phase} onHandoff={handoff} onDone={done} />}
      <Navbar
        onOpenDossier={() => setDossierOpen(true)}
        onReplayIntro={replay}
        introPlaying={phase === 'playing'}
        brandHandoff={phase !== 'playing'}
      />
      <TacticalHud />

      <main>
        {/* Obsidian Scroll-Driven Pinned Cinema Chapters */}
        <HeroCinema onOpenDossier={() => setDossierOpen(true)} />

        {/* Kinetic Telemetry Marquee Bridge */}
        <div dir="ltr" className="border-y border-white/[0.08] bg-[#0D0F12] py-2.5 overflow-hidden">
          <div className="animate-marquee tabular-clinical text-[11px] uppercase tracking-[0.2em] text-[#F4F5F7]/60">
            {[1, 2].map((dup) => (
              <div key={dup} className="flex items-center gap-8 pr-8 whitespace-nowrap">
                <span className="text-[#FF3B30] font-semibold">
                  {t('9.5M IHD DEATHS / YEAR', '9.5 مليون وفاة سنوياً بأمراض نقص تروية القلب')}
                </span>
                <span>&bull;</span>
                <span>{t('~50% DIE PRE-HOSPITAL IN 1ST HOUR', '~50% من الوفيات تحدث قبل الوصول للمستشفى')}</span>
                <span>&bull;</span>
                <span className="text-[#10B981] font-semibold">
                  {t('90.8% HYBRID SENSITIVITY', '90.8% حساسية النموذج الهجين')}
                </span>
                <span>&bull;</span>
                <span>{t('96.0% SPECIFICITY', '96.0% دقة استبعاد السليم')}</span>
                <span>&bull;</span>
                <span>{t('589 KB INT8 EDGE-AI (10.3 MS)', '589 KB ذكاء اصطناعي محلي (10.3 مللي ثانية)')}</span>
                <span>&bull;</span>
                <span>PTB-XL FOLD 10 ZERO-LEAKAGE</span>
                <span>&bull;</span>
              </div>
            ))}
          </div>
        </div>

        <GoldenHourScrub />
        <AdaptiveProtocol />
        <EscalationSimulator />
        <BentoMetrics />

        {/* Gallery Alabaster Monograph Chapters (triggers light adaptive navbar) */}
        <div id="light-monograph-zone">
          <TechnologyMonograph />
          <BenchmarkMonograph />
          <AccessEconomics onOpenDossier={() => setDossierOpen(true)} />
        </div>

        {/* 230vh Scroll-Exploded CAD Hardware Blueprint */}
        <HardwareBlueprint />
        <DesignSystemSection />
      </main>

      <SafetyFooter onOpenDossier={() => setDossierOpen(true)} />
      <DossierModal open={dossierOpen} onClose={() => setDossierOpen(false)} />
    </div>
    </IntroContext.Provider>
  );
}

export default function App() {
  return (
    <LanguageProvider>
      <AppShell />
    </LanguageProvider>
  );
}
