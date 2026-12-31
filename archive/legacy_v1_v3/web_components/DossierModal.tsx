import React, { useEffect, useState } from 'react';
import { CheckCircle2, X } from 'lucide-react';
import IschaLogo from './IschaLogo';

interface DossierModalProps {
  open: boolean;
  onClose: () => void;
}

export default function DossierModal({ open, onClose }: DossierModalProps) {
  const [track, setTrack] = useState<'dossier' | 'b2b' | 'research'>('dossier');
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [org, setOrg] = useState('');
  const [submitted, setSubmitted] = useState(false);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitted(true);
  };

  const resetAndClose = () => {
    setSubmitted(false);
    setName('');
    setEmail('');
    setOrg('');
    onClose();
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="dossier-modal-title"
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-[#0B0F17]/80 backdrop-blur-sm"
      onClick={resetAndClose}
    >
      <div
        className="w-full max-w-[520px] bg-[#F4F5F7] text-[#0B0F17] border border-[#0B0F17]/15 shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between px-6 py-4 border-b border-[#0B0F17]/12">
          <IschaLogo variant="dark" size="sm" />
          <button
            type="button"
            aria-label="Close modal"
            onClick={resetAndClose}
            className="w-8 h-8 inline-flex items-center justify-center text-[#0B0F17]/60 hover:text-[#0B0F17] transition-colors cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-6 sm:p-7">
          {submitted ? (
            <div className="py-6 text-center space-y-4">
              <div className="w-12 h-12 rounded-full bg-[#EDF7F3] border border-[#BBE2D3] mx-auto flex items-center justify-center">
                <CheckCircle2 className="w-6 h-6 text-[#16805A]" />
              </div>
              <h3 className="font-display text-[24px] font-semibold text-[#111214]">
                Request Logged
              </h3>
              <p className="text-[14px] text-[#52565E] max-w-sm mx-auto leading-relaxed">
                Thank you, <strong className="text-[#111214]">{name || 'Colleague'}</strong>. Your{' '}
                <span className="tabular-clinical text-[#111214]">ischa</span> clinical dossier and
                PTB-XL Fold 10 validation summary request has been recorded for{' '}
                <span className="tabular-clinical text-[#111214]">{email}</span>.
              </p>
              <button
                type="button"
                onClick={resetAndClose}
                className="mt-2 inline-flex items-center justify-center bg-[#111214] text-white text-[13px] font-medium px-6 py-2.5 rounded-sm cursor-pointer"
              >
                Return to Overview
              </button>
            </div>
          ) : (
            <>
              <div className="tabular-clinical text-[11px] uppercase tracking-[0.1em] text-[#D92D20] font-semibold mb-1.5">
                TECHNICAL &amp; CLINICAL BRIEFING
              </div>
              <h3
                id="dossier-modal-title"
                className="font-display text-[24px] font-semibold tracking-[-0.02em] text-[#111214] mb-2"
              >
                Request the ischa Clinical Dossier
              </h3>
              <p className="text-[13px] text-[#52565E] leading-relaxed mb-5">
                Includes PTB-XL v1.0.3 Fold 10 evaluation report, 1D Grad-CAM saliency appendix,
                ESP32-S3 INT8 quantization benchmarks, and HIL DAC verification notes.
              </p>

              <div className="grid grid-cols-3 gap-2 mb-5">
                {[
                  { id: 'dossier', label: 'Validation PDF' },
                  { id: 'b2b', label: 'Clinic / B2B Pilot' },
                  { id: 'research', label: 'Research Access' },
                ].map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setTrack(opt.id as 'dossier' | 'b2b' | 'research')}
                    className={`py-2 px-2 text-[12px] font-medium rounded-sm border transition-colors cursor-pointer ${
                      track === opt.id
                        ? 'bg-[#111214] border-[#111214] text-white'
                        : 'bg-white border-[#D9D6CE] text-[#52565E] hover:text-[#111214]'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>

              <form onSubmit={handleSubmit} className="space-y-3.5">
                <div>
                  <label className="block tabular-clinical text-[11px] uppercase tracking-[0.06em] text-[#52565E] mb-1">
                    Full Name
                  </label>
                  <input
                    type="text"
                    required
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="Dr. Elena Rostova"
                    className="w-full bg-white border border-[#D9D6CE] focus:border-[#111214] focus:outline-none rounded-sm px-3.5 py-2.5 text-[14px] text-[#111214]"
                  />
                </div>
                <div>
                  <label className="block tabular-clinical text-[11px] uppercase tracking-[0.06em] text-[#52565E] mb-1">
                    Work or Institutional Email
                  </label>
                  <input
                    type="email"
                    required
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder="elena@cardiology-clinic.org"
                    className="w-full bg-white border border-[#D9D6CE] focus:border-[#111214] focus:outline-none rounded-sm px-3.5 py-2.5 text-[14px] text-[#111214]"
                  />
                </div>
                <div>
                  <label className="block tabular-clinical text-[11px] uppercase tracking-[0.06em] text-[#52565E] mb-1">
                    Organization / Clinic (Optional)
                  </label>
                  <input
                    type="text"
                    value={org}
                    onChange={(e) => setOrg(e.target.value)}
                    placeholder="Rural Telemedicine Network"
                    className="w-full bg-white border border-[#D9D6CE] focus:border-[#111214] focus:outline-none rounded-sm px-3.5 py-2.5 text-[14px] text-[#111214]"
                  />
                </div>

                <button
                  type="submit"
                  className="w-full mt-2 bg-[#D92D20] hover:bg-[#111214] text-white font-medium text-[14px] py-3 rounded-sm transition-colors cursor-pointer"
                >
                  Request Clinical Dossier
                </button>
                <p className="text-[11px] text-[#7A7E87] text-center">
                  Prototype &amp; research documentation inquiry — not a medical device purchase.
                </p>
              </form>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
