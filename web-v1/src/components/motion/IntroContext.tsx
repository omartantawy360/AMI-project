import { createContext, useContext } from 'react';

export type IntroPhase = 'playing' | 'handoff' | 'done';

/** `ready` flips true the moment the splash curtain starts lifting, so page motion can start in sync. */
export const IntroContext = createContext<{ phase: IntroPhase; ready: boolean }>({
  phase: 'done',
  ready: true,
});

export const useIntro = () => useContext(IntroContext);

export const INTRO_FLAG = 'ischa_intro_seen';

export const shouldPlayIntro = () => {
  if (typeof window === 'undefined') return false;
  try {
    return window.sessionStorage.getItem(INTRO_FLAG) !== '1';
  } catch {
    return false;
  }
};
