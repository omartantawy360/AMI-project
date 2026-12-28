import { useState } from 'react';
import { motion } from 'framer-motion';
import { useLanguage } from '../../i18n/LanguageContext';
import LeadMorph from './LeadMorph';

/** 45-degree vector toggle: 1-Lead Wrist vs 4-Lead Chest (I, II, V2, V5). */
export default function LeadToggle({ className = '' }: { className?: string }) {
  const { t } = useLanguage();
  const [leads, setLeads] = useState<1 | 3>(1);
  const opts: { v: 1 | 3; label: string }[] = [
    { v: 1, label: t('1-Lead Wrist', 'قناة واحدة · المعصم') },
    { v: 3, label: t('4-Lead Chest (I, II, V2, V5)', '4 قنوات · الصدر (I, II, V2, V5)') },
  ];
  return (
    <div className={`flex items-center gap-5 ${className}`}>
      <div className="relative flex flex-col border border-white/15" role="tablist" aria-label={t('Lead configuration', 'تكوين القنوات')}>
        {opts.map((o) => {
          const on = leads === o.v;
          return (
            <button
              key={o.v}
              type="button"
              role="tab"
              aria-selected={on}
              onClick={() => setLeads(o.v)}
              className={`relative tabular-clinical text-[11px] tracking-[0.04em] text-start px-4 py-2.5 transition-colors cursor-pointer ${
                on ? 'text-white' : 'text-[#8E939D] hover:text-white'
              }`}
            >
              {on && (
                <motion.span
                  layoutId="lead-toggle-pill"
                  className="absolute inset-0 bg-[#FF3B30]/15 border border-[#FF3B30]"
                  transition={{ duration: 0.4, ease: [0.85, 0, 0.15, 1] }}
                />
              )}
              <span className="relative">{o.label}</span>
            </button>
          );
        })}
      </div>
      <LeadMorph leads={leads} dark className="w-[210px] sm:w-[260px] h-auto shrink-0" />
    </div>
  );
}
