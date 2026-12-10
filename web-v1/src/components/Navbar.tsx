import React, { useEffect, useState } from 'react';
import { motion, useScroll, useSpring } from 'framer-motion';
import { ArrowUpRight, Globe, Menu, RotateCcw, X } from 'lucide-react';
import IschaLogo from './IschaLogo';
import { useLanguage } from '../i18n/LanguageContext';

interface NavbarProps {
  onOpenDossier: () => void;
  onReplayIntro: () => void;
  /** true while the splash is still on screen: navbar stays hidden */
  introPlaying: boolean;
  /** true once the splash hands the brand mark to the navbar (shared layoutId) */
  brandHandoff: boolean;
}

const NAV_LINKS = [
  { id: 'problem', en: 'Time is Muscle', ar: 'الساعة الذهبية' },
  { id: 'protocol', en: 'Protocol', ar: 'البروتوكول' },
  { id: 'technology', en: 'Technology', ar: 'التكنولوجيا' },
  { id: 'benchmarks', en: 'Benchmarks', ar: 'النتائج' },
  { id: 'access', en: 'Access', ar: 'المستخدمون' },
  { id: 'hardware', en: 'Hardware', ar: 'الهاردوير' },
];

export default function Navbar({ onOpenDossier, onReplayIntro, introPlaying, brandHandoff }: NavbarProps) {
  const { lang, toggleLang, t } = useLanguage();
  const { scrollYProgress } = useScroll();
  const scaleX = useSpring(scrollYProgress, { stiffness: 180, damping: 28, restDelta: 0.001 });
  const [isLightSurface, setIsLightSurface] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    const onScroll = () => {
      const lightZone = document.getElementById('light-monograph-zone');
      if (!lightZone) return;
      const rect = lightZone.getBoundingClientRect();
      setIsLightSurface(rect.top <= 64 && rect.bottom > 64);
    };
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll, { passive: true });
    return () => {
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', onScroll);
    };
  }, []);

  return (
    <header
      className={`fixed top-0 inset-x-0 z-50 backdrop-blur-md transition-[opacity,background-color,color] duration-300 ${
        introPlaying ? 'opacity-0 pointer-events-none' : 'opacity-100'
      } ${
        isLightSurface
          ? 'bg-[#F4F5F7]/85 text-[#0B0F17] border-b border-[#0B0F17]/10'
          : 'bg-[#0B0F17]/75 text-[#F4F5F7] border-b border-white/[0.08]'
      }`}
    >
      <div className="max-w-[1440px] mx-auto px-6 sm:px-10 h-16 flex items-center justify-between">
        <a href="#top" className="focus:outline-none">
          <IschaLogo
            variant={isLightSurface ? 'dark' : 'light'}
            size="md"
            layoutId={brandHandoff ? 'ischa-brand-mark' : undefined}
          />
        </a>

        <nav aria-label="Primary" className="hidden lg:flex items-center gap-7">
          {NAV_LINKS.map((item) => (
            <a
              key={item.id}
              href={`#${item.id}`}
              className={`text-[13px] tracking-[0.01em] transition-opacity hover:opacity-100 ${
                isLightSurface ? 'text-[#0B0F17]/65' : 'text-[#F4F5F7]/65'
              }`}
            >
              {t(item.en, item.ar)}
            </a>
          ))}
        </nav>

        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={onReplayIntro}
            aria-label={t('Replay intro', 'إعادة المقدمة')}
            className={`hidden md:inline-flex items-center gap-1.5 text-[11px] tabular-clinical px-2.5 py-1.5 border transition-colors cursor-pointer ${
              isLightSurface
                ? 'border-[#0B0F17]/15 text-[#0B0F17]/65 hover:text-[#0B0F17]'
                : 'border-white/15 text-[#F4F5F7]/65 hover:text-white'
            }`}
          >
            <RotateCcw className="w-3 h-3" />
            <span>{t('Replay Intro', 'إعادة المقدمة')}</span>
          </button>
          {/* Bilingual EN / AR Toggle */}
          <button
            type="button"
            onClick={toggleLang}
            aria-label="Toggle Language"
            className={`inline-flex items-center gap-1.5 text-[11px] tabular-clinical font-semibold px-2.5 py-1.5 border transition-colors cursor-pointer ${
              isLightSurface
                ? 'border-[#0B0F17]/20 text-[#0B0F17] hover:bg-[#0B0F17]/5'
                : 'border-white/20 text-[#F4F5F7] hover:bg-white/10'
            }`}
          >
            <Globe className="w-3.5 h-3.5 text-[#FF3B30]" />
            <span>{lang === 'en' ? 'عربي' : 'EN'}</span>
          </button>

          <button
            type="button"
            onClick={onOpenDossier}
            className={`hidden sm:inline-flex items-center gap-1.5 text-[12px] uppercase tracking-[0.08em] tabular-clinical font-medium px-4 py-2 transition-colors cursor-pointer ${
              isLightSurface
                ? 'bg-[#0B0F17] text-[#F4F5F7] hover:bg-[#FF3B30]'
                : 'bg-[#F4F5F7] text-[#0B0F17] hover:bg-[#FF3B30] hover:text-white'
            }`}
          >
            {t('Clinical Dossier', 'الملف السريري')}
            <ArrowUpRight className="w-3.5 h-3.5" />
          </button>

          <button
            type="button"
            aria-label="Toggle menu"
            onClick={() => setMobileOpen((v) => !v)}
            className="lg:hidden p-2 cursor-pointer"
          >
            {mobileOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </button>
        </div>
      </div>

      {/* Continuous spring-smoothed arterial scroll scrub rail */}
      <motion.div
        className="h-[1.5px] bg-[#FF3B30] origin-left"
        style={{ scaleX }}
        aria-hidden="true"
      />

      {mobileOpen && (
        <div
          className={`lg:hidden px-6 py-6 space-y-4 border-b ${
            isLightSurface
              ? 'bg-[#F4F5F7] border-[#0B0F17]/10 text-[#0B0F17]'
              : 'bg-[#0B0F17] border-white/10 text-[#F4F5F7]'
          }`}
        >
          {NAV_LINKS.map((item) => (
            <a
              key={item.id}
              href={`#${item.id}`}
              onClick={() => setMobileOpen(false)}
              className="block text-[18px] font-display tracking-[-0.02em]"
            >
              {t(item.en, item.ar)}
            </a>
          ))}
          <button
            type="button"
            onClick={() => {
              setMobileOpen(false);
              onOpenDossier();
            }}
            className="w-full mt-2 py-3 bg-[#FF3B30] text-white text-[13px] uppercase tracking-[0.08em] tabular-clinical font-medium"
          >
            {t('Request Clinical Dossier', 'اطلب الملف السريري')}
          </button>
        </div>
      )}
    </header>
  );
}
