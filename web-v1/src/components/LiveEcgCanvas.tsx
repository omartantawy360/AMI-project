import React, { useEffect, useRef } from 'react';

interface LiveEcgCanvasProps {
  /** 0 = healthy sinus, 1 = acute STEMI J-point elevation */
  stElevation?: number;
  /** 0 = Zero-Phase (theta=0), 1 = Causal IIR phase distortion */
  causalDistortion?: number;
  /** 0 = Clean 500 Hz, 1 = 5 dB SNR noise stress (motion + baseline wander + EMG) */
  noiseLevel?: number;
  /** Renders 1D Grad-CAM glowing attention over QRS and ST-T */
  showGradCam?: boolean;
  /** Switches between clinical ECG and smooth optical PPG pulse wave */
  mode?: 'ecg' | 'ppg';
  /** Trace scrolling speed multiplier */
  speed?: number;
  /** Show subtle 1mm clinical grid lines */
  showGrid?: boolean;
  /** Accent color of primary trace */
  strokeColor?: string;
  /** Show dashed true physiological reference when causalDistortion > 0 */
  showReference?: boolean;
  /** Show static centered median beat instead of scrolling sweep */
  frozenBeat?: boolean;
  className?: string;
}

/**
 * Synthesizes one normalized clinical ECG cardiac cycle at phase u in [0, 1).
 * Models P wave, Q dip, R peak, S dip, tunable ST-segment J-point elevation, and T wave.
 */
function sampleEcgCycle(u: number, stElevation: number, causalDistortion: number): number {
  const gauss = (center: number, width: number, amp: number) => {
    const d = (u - center) / width;
    return amp * Math.exp(-0.5 * d * d);
  };

  // Causal IIR phase skew shifts high-frequency QRS differently from low-frequency ST-T
  const shift = causalDistortion * 0.032;

  const pWave = gauss(0.18 + shift * 0.5, 0.032, 0.12);
  const qDip = gauss(0.315 + shift * 0.3, 0.011, -0.14);
  const rPeak = gauss(0.345 + shift * 0.2, 0.013, 1.0);
  const sDip = gauss(0.378 + shift * 0.3, 0.012, -0.26);

  // J-point & ST-segment elevation (morphs cleanly with ischemia or gets artificially depressed by causal filter)
  const stDome =
    stElevation * gauss(0.47 + shift, 0.068, 0.42) +
    stElevation * gauss(0.415 + shift, 0.025, 0.24);

  // Causal phase-ringing distortion artificially bends the J-point down/up and smears ST slope
  const causalRinging =
    causalDistortion *
    (gauss(0.41, 0.028, -0.34) + gauss(0.49, 0.048, -0.16) + gauss(0.58, 0.04, 0.14));

  const tWave = gauss(0.58 + shift * 1.1, 0.056, 0.26 + stElevation * 0.14);

  return pWave + qDip + rPeak + sDip + stDome + tWave + causalRinging;
}

/**
 * Synthesizes an optical PPG arterial pulse wave with systolic peak and dicrotic notch.
 */
function samplePpgCycle(u: number): number {
  const gauss = (center: number, width: number, amp: number) => {
    const d = (u - center) / width;
    return amp * Math.exp(-0.5 * d * d);
  };
  return gauss(0.28, 0.085, 0.88) + gauss(0.49, 0.11, 0.42) - 0.18;
}

export default function LiveEcgCanvas({
  stElevation = 0.65,
  causalDistortion = 0,
  noiseLevel = 0,
  showGradCam = false,
  mode = 'ecg',
  speed = 0.22,
  showGrid = false,
  strokeColor = '#F4F5F7',
  showReference = false,
  frozenBeat = false,
  className = '',
}: LiveEcgCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const propsRef = useRef({
    stElevation,
    causalDistortion,
    noiseLevel,
    showGradCam,
    mode,
    speed,
    showGrid,
    strokeColor,
    showReference,
    frozenBeat,
  });

  propsRef.current = {
    stElevation,
    causalDistortion,
    noiseLevel,
    showGradCam,
    mode,
    speed,
    showGrid,
    strokeColor,
    showReference,
    frozenBeat,
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    let rafId = 0;
    let phaseOffset = 0;
    let lastTime = performance.now();

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      if (rect.width === 0 || rect.height === 0) return;
      canvas.width = Math.round(rect.width * dpr);
      canvas.height = Math.round(rect.height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(canvas);

    const draw = (now: number) => {
      const dt = Math.min(0.05, (now - lastTime) / 1000);
      lastTime = now;

      const p = propsRef.current;
      if (!prefersReduced && !p.frozenBeat) {
        phaseOffset += dt * p.speed;
      }

      const rect = canvas.getBoundingClientRect();
      const w = rect.width;
      const h = rect.height;
      if (w === 0 || h === 0) {
        rafId = requestAnimationFrame(draw);
        return;
      }

      ctx.clearRect(0, 0, w, h);

      // Subtle precision clinical grid
      if (p.showGrid) {
        const minor = 24;
        ctx.lineWidth = 1;
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.04)';
        ctx.beginPath();
        for (let x = 0; x <= w; x += minor) {
          ctx.moveTo(x + 0.5, 0);
          ctx.lineTo(x + 0.5, h);
        }
        for (let y = 0; y <= h; y += minor) {
          ctx.moveTo(0, y + 0.5);
          ctx.lineTo(w, y + 0.5);
        }
        ctx.stroke();

        ctx.strokeStyle = 'rgba(255, 59, 48, 0.07)';
        ctx.beginPath();
        for (let x = 0; x <= w; x += minor * 5) {
          ctx.moveTo(x + 0.5, 0);
          ctx.lineTo(x + 0.5, h);
        }
        for (let y = 0; y <= h; y += minor * 5) {
          ctx.moveTo(0, y + 0.5);
          ctx.lineTo(w, y + 0.5);
        }
        ctx.stroke();
      }

      const baseline = h * 0.64;
      const amp = h * 0.46;
      const cyclesVisible = p.frozenBeat ? 1.0 : Math.max(1.8, w / 340);

      // Isoelectric dashed baseline
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.09)';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 5]);
      ctx.beginPath();
      ctx.moveTo(0, baseline);
      ctx.lineTo(w, baseline);
      ctx.stroke();
      ctx.setLineDash([]);

      // 1D Grad-CAM Saliency Glow Field (over QRS + ST-T region of each cycle)
      if (p.showGradCam && p.mode === 'ecg') {
        const steps = 160;
        for (let i = 0; i < steps; i++) {
          const x0 = (i / steps) * w;
          const x1 = ((i + 1) / steps) * w;
          const uRaw = (i / steps) * cyclesVisible + (p.frozenBeat ? 0 : phaseOffset);
          const u = ((uRaw % 1) + 1) % 1;

          // High saliency over QRS (0.31-0.39) and especially ischemic J-point / ST-T (0.39-0.63)
          const qrsWeight = Math.exp(-Math.pow((u - 0.35) / 0.045, 2)) * 0.55;
          const stWeight = Math.exp(-Math.pow((u - 0.49) / 0.095, 2)) * 0.92;
          const intensity = Math.min(1, qrsWeight + stWeight);

          if (intensity > 0.06) {
            const grad = ctx.createLinearGradient(0, h * 0.1, 0, h * 0.92);
            grad.addColorStop(0, `rgba(255, 59, 48, 0)`);
            grad.addColorStop(0.45, `rgba(255, 59, 48, ${(intensity * 0.34).toFixed(3)})`);
            grad.addColorStop(1, `rgba(255, 59, 48, 0)`);
            ctx.fillStyle = grad;
            ctx.fillRect(x0, 0, x1 - x0 + 1, h);
          }
        }
      }

      // Optional raw 5 dB SNR noisy input overlay (baseline wander + motion artifact + EMG burst)
      if (p.noiseLevel > 0.02) {
        ctx.beginPath();
        ctx.strokeStyle = `rgba(255, 59, 48, ${0.18 + p.noiseLevel * 0.34})`;
        ctx.lineWidth = 1.15;
        const samples = Math.min(460, Math.round(w));
        for (let i = 0; i <= samples; i++) {
          const x = (i / samples) * w;
          const uRaw = (i / samples) * cyclesVisible + (p.frozenBeat ? 0 : phaseOffset);
          const u = ((uRaw % 1) + 1) % 1;
          const clean =
            p.mode === 'ppg'
              ? samplePpgCycle(u)
              : sampleEcgCycle(u, p.stElevation, p.causalDistortion);

          // Deterministic multi-frequency physiological noise: baseline wander + high-freq EMG
          const wander = Math.sin(uRaw * Math.PI * 1.4 + now * 0.0014) * 0.22 * p.noiseLevel;
          const emg =
            (Math.sin(i * 1.73 + now * 0.02) * 0.5 +
              Math.sin(i * 4.19 - now * 0.031) * 0.35 +
              Math.cos(i * 7.81) * 0.25) *
            0.18 *
            p.noiseLevel;

          const y = baseline - (clean + wander + emg) * amp;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }

      // Optional dashed true zero-phase physiological reference when comparing causal IIR distortion
      if (p.showReference && p.mode === 'ecg') {
        ctx.beginPath();
        ctx.strokeStyle = 'rgba(243, 242, 237, 0.32)';
        ctx.lineWidth = 1.4;
        ctx.setLineDash([4, 4]);
        const samples = Math.min(420, Math.round(w));
        for (let i = 0; i <= samples; i++) {
          const x = (i / samples) * w;
          const uRaw = (i / samples) * cyclesVisible + (p.frozenBeat ? 0 : phaseOffset);
          const u = ((uRaw % 1) + 1) % 1;
          const val = sampleEcgCycle(u, p.stElevation, 0);
          const y = baseline - val * amp;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Primary crisp waveform trace
      const samples = Math.min(520, Math.round(w));
      ctx.beginPath();
      ctx.lineWidth = 2.1;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.strokeStyle = p.strokeColor;

      for (let i = 0; i <= samples; i++) {
        const x = (i / samples) * w;
        const uRaw = (i / samples) * cyclesVisible + (p.frozenBeat ? 0 : phaseOffset);
        const u = ((uRaw % 1) + 1) % 1;
        const val =
          p.mode === 'ppg'
            ? samplePpgCycle(u)
            : sampleEcgCycle(u, p.stElevation, p.causalDistortion);
        const y = baseline - val * amp;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Highlight arterial crimson ST-segment & J-point elevation overlay when stElevation > 0.25
      if (p.mode === 'ecg' && p.stElevation > 0.22 && p.causalDistortion < 0.5) {
        ctx.lineWidth = 2.8;
        ctx.strokeStyle = '#FF3B30';
        let drawing = false;
        ctx.beginPath();
        for (let i = 0; i <= samples; i++) {
          const x = (i / samples) * w;
          const uRaw = (i / samples) * cyclesVisible + (p.frozenBeat ? 0 : phaseOffset);
          const u = ((uRaw % 1) + 1) % 1;
          const inSt = u >= 0.39 && u <= 0.62;
          if (inSt) {
            const val = sampleEcgCycle(u, p.stElevation, p.causalDistortion);
            const y = baseline - val * amp;
            if (!drawing) {
              ctx.moveTo(x, y);
              drawing = true;
            } else {
              ctx.lineTo(x, y);
            }
          } else {
            drawing = false;
          }
        }
        ctx.stroke();
      }

      // Frozen median beat J+40 / J+60 / J+80ms surgical callout dots
      if (p.frozenBeat && p.mode === 'ecg') {
        const marks = [
          { u: 0.405, label: 'J' },
          { u: 0.445, label: 'J+40ms' },
          { u: 0.485, label: 'J+60ms' },
          { u: 0.525, label: 'J+80ms' },
        ];
        marks.forEach((m, idx) => {
          const x = m.u * w;
          const val = sampleEcgCycle(m.u, p.stElevation, p.causalDistortion);
          const y = baseline - val * amp;

          ctx.strokeStyle = idx === 0 ? 'rgba(255,255,255,0.35)' : 'rgba(255, 59, 48,0.55)';
          ctx.lineWidth = 1;
          ctx.setLineDash([2, 3]);
          ctx.beginPath();
          ctx.moveTo(x, y);
          ctx.lineTo(x, h - 22);
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.fillStyle = idx === 0 ? '#F4F5F7' : '#FF3B30';
          ctx.beginPath();
          ctx.arc(x, y, idx === 0 ? 3.5 : 4, 0, Math.PI * 2);
          ctx.fill();

          ctx.fillStyle = idx === 0 ? '#9FA4AE' : '#FF7A70';
          ctx.font = '500 10px "JetBrains Mono", monospace';
          ctx.textAlign = 'center';
          ctx.fillText(m.label, x, h - 8);
        });
      }

      rafId = requestAnimationFrame(draw);
    };

    rafId = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, []);

  return <canvas ref={canvasRef} className={`block w-full h-full ${className}`} />;
}
