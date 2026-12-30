import type { CSSProperties } from 'react';

interface FeatureCard {
  tag: string;
  title: string;
  desc: string;
  metric: string;
  accent: string;
}

const FEATURES: FeatureCard[] = [
  {
    tag: 'PERSONALIZATION',
    title: 'Personal Baseline + Conformal α=0.02',
    desc: '128-float resting fingerprint compares your heart to itself; Mondrian conformal gate adds a safe retake zone.',
    metric: 'FPR 0.32% · Sens 96.99% (AMI/N)',
    accent: '#2DD4BF',
  },
  {
    tag: 'LOCALIZATION',
    title: 'Culprit Artery + Silent VF/VT Note',
    desc: 'Estimates likely culprit coronary territory (LAD, RCA, LCx). VF/VT stays a silent ER note to prevent alarm fatigue.',
    metric: 'LAD 0.818 · RCA 0.800 · LCx 0.741',
    accent: '#38BDF8',
  },
  {
    tag: 'CO-SCREEN',
    title: 'Arrhythmia Co-Screen (4 Classes)',
    desc: 'Reuses the same 128-d embedding to screen AFib/AFLT, Tachy, Brady, and Conduction disorders at minimal cost.',
    metric: '9.52 KB INT8 · Macro 0.9230',
    accent: '#2DD4BF',
  },
  {
    tag: 'COMPANION VIEW',
    title: 'Virtual 12-Lead Reconstruction',
    desc: 'Generates familiar precordial views (V1, V3, V4, V6) from 4 leads on web/mobile with VIRTUAL_NOT_FOR_INTERVENTION.',
    metric: 'Mean r = 0.9475 (V6 0.966)',
    accent: '#A78BFA',
  },
  {
    tag: 'DYNAMIC TRIAGE',
    title: 'ST-Trend (dST/dt) + Grade 0–3',
    desc: 'Tracks ST evolution across clean readings with Posterior MI and Pericarditis differential advisory notes.',
    metric: '< 2 KB C99 · Header-only',
    accent: '#F59E0B',
  },
  {
    tag: 'OMI EQUIVALENTS',
    title: 'Sgarbossa · De Winter · Wellens’',
    desc: 'Heuristic C99 & Python screeners catching high-risk non-classic OMI patterns missed by standard STEMI rules.',
    metric: 'Wide QRS & V2 Patterns',
    accent: '#FB7185',
  },
  {
    tag: 'SAFETY POLICY',
    title: '3-Tier Clinical Safety Policy',
    desc: 'Never outputs “normal”, warns about Troponin, caps retakes at 2 before urgent escalation, 15-min recheck if symptomatic.',
    metric: 'Zero False Reassurance',
    accent: '#FB7185',
  },
  {
    tag: 'ROBUSTNESS',
    title: 'Tightened SQI + Dry-Electrode Test',
    desc: 'Added in-band SNR proxy (0.5–40 Hz) and tighter HF/drift caps verified across 0–24 dB synthetic mixed noise.',
    metric: '100% Reject @ 0 dB · 33.5% @ 6 dB',
    accent: '#2DD4BF',
  },
  {
    tag: 'EXPLAINABLE AI',
    title: '1D Grad-CAM Attribution',
    desc: 'Hooks Stage2-4L layer4 to highlight exact salient ECG windows and export compact JSON payloads for clinicians.',
    metric: 'Interactive Viewer Above ↑',
    accent: '#38BDF8',
  },
  {
    tag: 'HEMODYNAMICS',
    title: 'ECG + PPG → PAT Shock Monitor',
    desc: 'Synchronizes MAX30001 R-peaks and MAX30102 systolic feet to track ΔPAT + HR for early shock-risk prioritization.',
    metric: '< 1 KB C99 · 80–450 ms Guard',
    accent: '#F59E0B',
  },
  {
    tag: 'ER HANDOFF',
    title: 'Offline JSON / FHIR-Ready Packet',
    desc: 'Compact BLE/QR emergency report bundling all model outputs with mandatory Troponin warning & virtual-12L tag.',
    metric: 'schema: ischa.er_handoff.v1',
    accent: '#A78BFA',
  },
  {
    tag: 'ENGINEERING',
    title: 'Pure C99 Engine + SSOT + CI',
    desc: 'Zero-malloc INT8 inference engine, parity verifier, single-source metrics manifest, and GitHub Actions CI.',
    metric: '24/24 pytest · 3 CI Jobs',
    accent: '#2DD4BF',
  },
];

const cardStyle = (accent: string): CSSProperties => ({
  background: '#0B1120',
  border: '1px solid rgba(148, 163, 184, 0.18)',
  borderTop: `3px solid ${accent}`,
  borderRadius: 14,
  padding: '1.15rem 1.2rem',
  display: 'flex',
  flexDirection: 'column',
  justifyContent: 'space-between',
  gap: '0.55rem',
});

export default function FeatureAtlasSection() {
  return (
    <section
      id="feature-atlas"
      style={{
        padding: '4.5rem 6vw',
        background: '#070C1E',
        color: '#F8FAFC',
        borderTop: '1px solid rgba(148, 163, 184, 0.14)',
      }}
    >
      <div style={{ maxWidth: 1180, margin: '0 auto' }}>
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            justifyContent: 'space-between',
            alignItems: 'flex-end',
            gap: '1.25rem',
            marginBottom: '2rem',
          }}
        >
          <div>
            <span
              style={{
                display: 'inline-block',
                fontSize: '0.72rem',
                letterSpacing: '0.12em',
                textTransform: 'uppercase',
                color: '#2DD4BF',
                border: '1px solid rgba(45, 212, 191, 0.35)',
                padding: '0.2rem 0.65rem',
                borderRadius: 999,
                marginBottom: '0.6rem',
              }}
            >
              Ischa v4 Complete Stack
            </span>
            <h2 style={{ fontSize: 'clamp(1.65rem, 3vw, 2.4rem)', fontWeight: 800, margin: 0 }}>
              Every Module in One Feature Atlas
            </h2>
          </div>

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.6rem', alignItems: 'center' }}>
            <a
              href="/presentation.html"
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '0.5rem',
                background: '#0D9488',
                color: '#FFFFFF',
                padding: '0.72rem 1.35rem',
                borderRadius: 10,
                fontWeight: 700,
                fontSize: '0.92rem',
                textDecoration: 'none',
                border: '1px solid #2DD4BF',
              }}
            >
              Open Light Editorial Keynote (12 Slides · EN/AR) →
            </a>
            <a
              href="/presentation_ar_v4.html"
              dir="rtl"
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                background: 'rgba(15, 23, 42, 0.85)',
                color: '#CBD5E1',
                padding: '0.72rem 1.05rem',
                borderRadius: 10,
                fontWeight: 600,
                fontSize: '0.84rem',
                textDecoration: 'none',
                border: '1px solid rgba(148, 163, 184, 0.3)',
              }}
            >
              العرض العربي (27 شريحة)
            </a>
          </div>
        </div>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))',
            gap: '1rem',
          }}
        >
          {FEATURES.map((f) => (
            <article key={f.title} style={cardStyle(f.accent)}>
              <div>
                <div
                  style={{
                    fontSize: '0.68rem',
                    fontFamily: 'JetBrains Mono, Consolas, monospace',
                    letterSpacing: '0.1em',
                    color: f.accent,
                    marginBottom: '0.35rem',
                  }}
                >
                  {f.tag}
                </div>
                <h3 style={{ fontSize: '1.02rem', fontWeight: 700, margin: '0 0 0.4rem 0', color: '#F8FAFC' }}>
                  {f.title}
                </h3>
                <p style={{ fontSize: '0.84rem', lineHeight: 1.55, color: '#CBD5E1', margin: 0 }}>
                  {f.desc}
                </p>
              </div>
              <div
                style={{
                  fontSize: '0.75rem',
                  fontFamily: 'JetBrains Mono, Consolas, monospace',
                  color: '#99F6E4',
                  background: 'rgba(13, 148, 136, 0.14)',
                  border: '1px solid rgba(45, 212, 191, 0.25)',
                  borderRadius: 7,
                  padding: '0.28rem 0.6rem',
                  marginTop: '0.3rem',
                }}
              >
                {f.metric}
              </div>
            </article>
          ))}
        </div>
      </div>
    </section>
  );
}
