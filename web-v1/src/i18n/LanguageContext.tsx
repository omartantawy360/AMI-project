import React, { createContext, useContext, useEffect, useState } from 'react';

export type Lang = 'en' | 'ar';

interface LanguageContextValue {
  lang: Lang;
  isAr: boolean;
  setLang: (lang: Lang) => void;
  toggleLang: () => void;
  t: (en: string, ar: string) => string;
}

const LanguageContext = createContext<LanguageContextValue>({
  lang: 'en',
  isAr: false,
  setLang: () => {},
  toggleLang: () => {},
  t: (en) => en,
});

export function LanguageProvider({ children }: { children: React.ReactNode }) {
  const [lang, setLangState] = useState<Lang>(() => {
    if (typeof window !== 'undefined') {
      const saved = window.localStorage.getItem('ischa_lang');
      if (saved === 'ar' || saved === 'en') return saved;
    }
    return 'en';
  });

  const isAr = lang === 'ar';

  useEffect(() => {
    document.documentElement.lang = lang;
    document.documentElement.dir = isAr ? 'rtl' : 'ltr';
    window.localStorage.setItem('ischa_lang', lang);
  }, [lang, isAr]);

  const setLang = (next: Lang) => setLangState(next);
  const toggleLang = () => setLangState((prev) => (prev === 'en' ? 'ar' : 'en'));
  const t = (en: string, ar: string) => (isAr ? ar : en);

  return (
    <LanguageContext.Provider value={{ lang, isAr, setLang, toggleLang, t }}>
      {children}
    </LanguageContext.Provider>
  );
}

export function useLanguage() {
  return useContext(LanguageContext);
}
