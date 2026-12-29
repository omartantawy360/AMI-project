import { useEffect, useState } from 'react';
import QRCode from 'qrcode';

interface SandboxResult {
  status: string;
  baseline_mode?: string;
  imu?: { is_stationary: boolean; reason: string };
  sqi?: { is_acceptable: boolean; sqi_score: number; reasons: string[] };
  ami_prob?: number;
  conformal_status?: number;
  conformal_label?: string;
  culprit_probs?: Record<string, number>;
  arrhythmia_probs?: Record<string, number>;
  omi_equivalent?: { code: number; label: string; advisory_en: string; advisory_ar: string };
  pat_shock?: { pat_ms: number | null; delta_pat_ms: number | null; risk_label: string; priority_escalate: boolean };
  safety_policy?: {
    alert_level: number;
    serial_recheck_min: number;
    vf_vt_er_report_note: boolean;
    virtual_12l_tag: string;
    patient_message_en: string;
    patient_message_ar: string;
  };
  gradcam?: { heatmap: number[]; top_windows: Array<{ start_sec: number; end_sec: number; peak_score: number }> } | null;
  er_handoff_json?: string | null;
}

interface SandboxCase {
  id: string;
  title_en: string;
  title_ar: string;
  description: string;
  synthetic_demo: boolean;
  leads: string[];
  effective_fs_hz: number;
  ecg_preview: number[][];
  result: SandboxResult;
}

interface SandboxPayload {
  schema: string;
  model_source: string;
  disclaimer: string;
  cases: SandboxCase[];
}

const CONF_COLORS: Record<number, { bg: string; border: string; text: string }> = {
  0: { bg: 'rgba(16,185,129,0.16)', border: '#10B981', text: '#6EE7B7' },
  1: { bg: 'rgba(245,158,11,0.16)', border: '#F59E0B', text: '#FDE68A' },
  2: { bg: 'rgba(244,63,94,0.18)', border: '#F43F5E', text: '#FDA4AF' },
};

export default function JudgeSandboxSection() {
  const [payload, setPayload] = useState<SandboxPayload | null>(null);
  const [caseIdx, setCaseIdx] = useState(1); // Default: Anterior STEMI-like
  const [qrUrl, setQrUrl] = useState<string>('');

  useEffect(() => {
    fetch('/sandbox_cases_v4.json')
      .then((r) => (r.ok ? r.json() : null))
      .then((d: SandboxPayload | null) => setPayload(d))
      .catch(() => setPayload(null));
  }, []);

  const current = payload?.cases?.[caseIdx] ?? null;

  useEffect(() => {
    const raw = current?.result?.er_handoff_json;
    if (!raw) {
      setQrUrl('');
      return;
    }
    QRCode.toDataURL(raw, {
      width: 196,
      margin: 1,
      color: { dark: '#0B132B', light: '#FFFFFF' },
    })
      .then((url) => setQrUrl(url))
      .catch(() => setQrUrl(''));
  }, [current]);

  if (!payload || !current) return null;

  const r = current.result;
  const v2Series = current.ecg_preview[2] ?? current.ecg_preview[0] ?? [];
  const hm = r.gradcam?.heatmap ?? [];
  const W = 760;
  const H = 165;
  const minV = Math.min(...v2Series, -0.5);
  const maxV = Math.max(...v2Series, 1.0);
  const span = Math.max(1e-3, maxV - minV);
  const pts = v2Series
    .map((v, i) => `${((i / Math.max(1, v2Series.length - 1)) * W).toFixed(1)},${(H - 18 - ((v - minV) / span) * (H - 36)).toFixed(1)}`)
    .join(' ');

  const confStyle = CONF_COLORS[r.conformal_status ?? 1] ?? CONF_COLORS[1];

  return (
    <section
      id="judge-sandbox"
      style={{
        padding: '4.5rem 6vw',
        background: '#050814',
        color: '#F8FAFC',
        borderTop: '1px solid rgba(45, 212, 191, 0.2)',
      }}
    >
      <div style={{ maxWidth: 1180, margin: '0 auto' }}>
        <div style={{ marginBottom: '1.5rem' }}>
          <span
            style={{
              display: 'inline-block',
              fontSize: '0.72rem',
              letterSpacing: '0.12em',
              textTransform: 'uppercase',
              color: '#2DD4BF',
              border: '1px solid rgba(45,212,191,0.35)',
              padding: '0.2rem 0.65rem',
              borderRadius: 999,
              marginBottom: '0.55rem',
            }}
          >
            Interactive Judge Sandbox · Real INT8 Header Weights
          </span>
          <h2 style={{ fontSize: 'clamp(1.65rem, 3vw, 2.3rem)', fontWeight: 800, margin: 0 }}>
            Test All 5 Pipeline Scenarios Live
          </h2>
          <p style={{ color: '#94A3B8', fontSize: '0.86rem', marginTop: '0.35rem', marginBottom: 0 }}>
            {payload.disclaimer}
          </p>
        </div>

        {/* Scenario buttons */}
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.55rem', marginBottom: '1.25rem' }}>
          {payload.cases.map((c, idx) => {
            const active = idx === caseIdx;
            return (
              <button
                key={c.id}
                type="button"
                onClick={() => setCaseIdx(idx)}
                style={{
                  padding: '0.52rem 0.95rem',
                  borderRadius: 10,
                  border: active ? '1px solid #2DD4BF' : '1px solid rgba(148,163,184,0.28)',
                  background: active ? 'rgba(13,148,136,0.28)' : '#0B1120',
                  color: active ? '#99F6E4' : '#CBD5E1',
                  fontWeight: 600,
                  fontSize: '0.84rem',
                  cursor: 'pointer',
                }}
              >
                {idx + 1}. {c.title_en}
              </button>
            );
          })}
        </div>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))',
            gap: '1.1rem',
            alignItems: 'start',
          }}
        >
          {/* Left: ECG + Grad-CAM + Pipeline verdicts */}
          <div
            style={{
              gridColumn: 'span 2',
              background: '#0B1120',
              border: '1px solid rgba(148,163,184,0.2)',
              borderRadius: 14,
              padding: '1.1rem 1.25rem',
            }}
          >
            <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', gap: '0.6rem', marginBottom: '0.8rem' }}>
              <div>
                <div style={{ fontWeight: 700, fontSize: '1.05rem' }}>{current.title_en} — <span dir="rtl">{current.title_ar}</span></div>
                <div style={{ fontSize: '0.82rem', color: '#94A3B8' }}>{current.description}</div>
              </div>
              <span
                style={{
                  alignSelf: 'center',
                  padding: '0.3rem 0.8rem',
                  borderRadius: 999,
                  fontSize: '0.76rem',
                  fontWeight: 700,
                  fontFamily: 'JetBrains Mono, Consolas, monospace',
                  background: r.status === 'OK' ? confStyle.bg : 'rgba(244,63,94,0.18)',
                  border: `1px solid ${r.status === 'OK' ? confStyle.border : '#F43F5E'}`,
                  color: r.status === 'OK' ? confStyle.text : '#FDA4AF',
                }}
              >
                {r.status === 'OK' ? `CONFORMAL: ${r.conformal_label}` : r.status}
              </span>
            </div>

            <div style={{ background: '#050914', borderRadius: 10, padding: '0.5rem', border: '1px solid rgba(148,163,184,0.12)' }}>
              <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
                {hm.map((val, i) => {
                  if (val < 0.08) return null;
                  const bw = W / Math.max(1, hm.length);
                  return <rect key={i} x={i * bw} y={0} width={bw + 0.5} height={H} fill={`rgba(244,63,94,${(val * 0.42).toFixed(3)})`} />;
                })}
                <polyline fill="none" stroke={r.status === 'OK' ? '#2DD4BF' : '#FB7185'} strokeWidth={2} points={pts} />
              </svg>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.72rem', color: '#64748B', padding: '0.25rem 0.4rem 0' }}>
                <span>Lead V2 Preview ({current.effective_fs_hz} Hz downsampled)</span>
                <span>SQI: {r.sqi ? `${(r.sqi.sqi_score * 100).toFixed(0)}% (${r.sqi.is_acceptable ? 'PASS' : r.sqi.reasons.join(', ')})` : '—'}</span>
              </div>
            </div>

            {r.status === 'OK' ? (
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: '0.65rem', marginTop: '0.9rem', fontSize: '0.78rem' }}>
                <div style={{ background: '#0F172A', padding: '0.6rem 0.75rem', borderRadius: 9 }}>
                  <div style={{ color: '#94A3B8' }}>AMI Delta Prob</div>
                  <div style={{ fontSize: '1.05rem', fontWeight: 700, color: '#2DD4BF' }}>{((r.ami_prob ?? 0) * 100).toFixed(1)}%</div>
                  <div style={{ color: '#64748B', fontSize: '0.7rem' }}>{r.baseline_mode}</div>
                </div>
                <div style={{ background: '#0F172A', padding: '0.6rem 0.75rem', borderRadius: 9 }}>
                  <div style={{ color: '#94A3B8' }}>Culprit (LAD / RCA / LCx)</div>
                  <div style={{ fontWeight: 700, color: '#F8FAFC', marginTop: 2 }}>
                    {r.culprit_probs ? `${(r.culprit_probs.LAD * 100).toFixed(0)}% / ${(r.culprit_probs.RCA * 100).toFixed(0)}% / ${(r.culprit_probs.LCx * 100).toFixed(0)}%` : '—'}
                  </div>
                </div>
                <div style={{ background: '#0F172A', padding: '0.6rem 0.75rem', borderRadius: 9 }}>
                  <div style={{ color: '#94A3B8' }}>AFib / Tachy / Brady</div>
                  <div style={{ fontWeight: 700, color: '#F8FAFC', marginTop: 2 }}>
                    {r.arrhythmia_probs ? `${(r.arrhythmia_probs.AFIB_AFLT * 100).toFixed(0)}% / ${(r.arrhythmia_probs.TACHY * 100).toFixed(0)}% / ${(r.arrhythmia_probs.BRADY * 100).toFixed(0)}%` : '—'}
                  </div>
                </div>
                <div style={{ background: '#0F172A', padding: '0.6rem 0.75rem', borderRadius: 9 }}>
                  <div style={{ color: '#94A3B8' }}>OMI / PAT Shock</div>
                  <div style={{ fontWeight: 700, color: '#FDE68A', marginTop: 2 }}>
                    {r.omi_equivalent?.label ?? 'none'} · {r.pat_shock?.risk_label ?? 'none'}
                  </div>
                </div>
              </div>
            ) : (
              <div style={{ marginTop: '0.9rem', padding: '0.75rem 0.9rem', borderRadius: 9, background: 'rgba(244,63,94,0.14)', border: '1px solid rgba(244,63,94,0.4)', color: '#FECDD3', fontSize: '0.84rem' }}>
                Pipeline safely stopped before neural inference: <strong>{r.status}</strong>{' '}
                {r.sqi?.reasons?.length ? `(${r.sqi.reasons.join(', ')})` : ''}
              </div>
            )}

            {r.safety_policy && (
              <div style={{ marginTop: '0.85rem', padding: '0.7rem 0.9rem', borderRadius: 9, background: 'rgba(13,148,136,0.12)', border: '1px solid rgba(45,212,191,0.3)', fontSize: '0.82rem', lineHeight: 1.5 }}>
                <div style={{ color: '#E2E8F0' }}>{r.safety_policy.patient_message_en}</div>
                <div dir="rtl" style={{ color: '#99F6E4', marginTop: 3 }}>{r.safety_policy.patient_message_ar}</div>
              </div>
            )}
          </div>

          {/* Right: Scannable ER Handoff QR */}
          <div
            style={{
              background: '#0B1120',
              border: '1px solid rgba(45,212,191,0.28)',
              borderRadius: 14,
              padding: '1.1rem',
              textAlign: 'center',
            }}
          >
            <div style={{ fontSize: '0.72rem', letterSpacing: '0.1em', color: '#2DD4BF', fontWeight: 700, marginBottom: '0.45rem' }}>
              ER HANDOFF QR PACKET
            </div>
            {qrUrl ? (
              <img
                src={qrUrl}
                alt="ER Handoff QR Code"
                style={{ width: 196, height: 196, borderRadius: 10, background: '#FFFFFF', padding: 6, margin: '0 auto', display: 'block' }}
              />
            ) : (
              <div
                style={{
                  width: 196,
                  height: 196,
                  margin: '0 auto',
                  borderRadius: 10,
                  background: '#050914',
                  border: '1px dashed rgba(148,163,184,0.35)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  fontSize: '0.78rem',
                  color: '#94A3B8',
                  padding: '0.75rem',
                }}
              >
                No handoff packet emitted (signal rejected by gate).
              </div>
            )}
            <div style={{ fontSize: '0.74rem', color: '#94A3B8', marginTop: '0.65rem', lineHeight: 1.45 }}>
              Scan with any phone camera to view the compact <code>ischa.er_handoff.v1</code> JSON including the mandatory Troponin warning &amp; <code>VIRTUAL_NOT_FOR_INTERVENTION</code> tag.
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
