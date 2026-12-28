import { useEffect, useState } from 'react';

interface GradCamWindow {
  start_sec: number;
  end_sec: number;
  peak_score: number;
}

interface GradCamPayload {
  fs_hz: number;
  effective_fs_hz: number;
  leads: string[];
  logit: number;
  prob: number;
  ecg: number[][];
  heatmap: number[];
  top_windows: GradCamWindow[];
  note?: string;
}

export default function GradCamViewer() {
  const [data, setData] = useState<GradCamPayload | null>(null);
  const [leadIdx, setLeadIdx] = useState<number>(2); // Default V2

  useEffect(() => {
    fetch('/gradcam_demo.json')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => setData(d))
      .catch(() => setData(null));
  }, []);

  if (!data) return null;

  const series = data.ecg[leadIdx] ?? data.ecg[0] ?? [];
  const hm = data.heatmap ?? [];
  const W = 900;
  const H = 200;
  const minV = Math.min(...series, -0.5);
  const maxV = Math.max(...series, 1.0);
  const span = Math.max(1e-3, maxV - minV);

  const pts = series
    .map((v, i) => {
      const x = (i / Math.max(1, series.length - 1)) * W;
      const y = H - 20 - ((v - minV) / span) * (H - 40);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  return (
    <section
      id="gradcam-xai"
      style={{
        padding: '4.5rem 6vw',
        background: '#050814',
        color: '#F8FAFC',
        borderTop: '1px solid rgba(45, 212, 191, 0.18)',
      }}
    >
      <div style={{ maxWidth: 1120, margin: '0 auto' }}>
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            justifyContent: 'space-between',
            alignItems: 'flex-end',
            gap: '1rem',
            marginBottom: '1.5rem',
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
              Explainable AI · 1D Grad-CAM
            </span>
            <h2 style={{ fontSize: 'clamp(1.6rem, 3vw, 2.3rem)', fontWeight: 700, margin: 0 }}>
              Where Stage2-4L Focuses on the ECG
            </h2>
          </div>

          <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
            {data.leads.map((lead, idx) => (
              <button
                key={lead}
                type="button"
                onClick={() => setLeadIdx(idx)}
                style={{
                  padding: '0.45rem 0.9rem',
                  borderRadius: 8,
                  border: leadIdx === idx ? '1px solid #2DD4BF' : '1px solid rgba(148,163,184,0.28)',
                  background: leadIdx === idx ? 'rgba(45, 212, 191, 0.18)' : 'rgba(15, 23, 42, 0.7)',
                  color: leadIdx === idx ? '#99F6E4' : '#CBD5E1',
                  fontWeight: 600,
                  cursor: 'pointer',
                }}
              >
                Lead {lead}
              </button>
            ))}
          </div>
        </div>

        <div
          style={{
            background: '#0B1120',
            border: '1px solid rgba(148, 163, 184, 0.2)',
            borderRadius: 14,
            padding: '1rem 1.25rem',
          }}
        >
          <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
            {/* Grad-CAM temporal attention bands */}
            {hm.map((val, i) => {
              if (val < 0.08) return null;
              const bw = W / Math.max(1, hm.length);
              const x = i * bw;
              return (
                <rect
                  key={i}
                  x={x}
                  y={0}
                  width={bw + 0.5}
                  height={H}
                  fill={`rgba(244, 63, 94, ${(val * 0.42).toFixed(3)})`}
                />
              );
            })}
            {/* ECG waveform */}
            <polyline fill="none" stroke="#2DD4BF" strokeWidth={2.2} points={pts} />
          </svg>

          <div
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              justifyContent: 'space-between',
              gap: '0.75rem',
              marginTop: '0.9rem',
              fontSize: '0.82rem',
              color: '#94A3B8',
            }}
          >
            <span>
              Stage2-4L Logit: <strong style={{ color: '#F8FAFC' }}>{data.logit.toFixed(3)}</strong> · Prob:{' '}
              <strong style={{ color: '#FB7185' }}>{(data.prob * 100).toFixed(1)}%</strong>
            </span>
            <span>
              Top Windows:{' '}
              {data.top_windows.map((w) => `${w.start_sec.toFixed(2)}–${w.end_sec.toFixed(2)}s`).join(' · ') || '—'}
            </span>
          </div>
          {data.note && (
            <p style={{ marginTop: '0.55rem', fontSize: '0.76rem', color: '#64748B', marginBottom: 0 }}>
              Note: {data.note}
            </p>
          )}
        </div>
      </div>
    </section>
  );
}
