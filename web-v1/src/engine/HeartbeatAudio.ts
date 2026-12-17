/**
 * HeartbeatAudio.ts — High-Gain, Room-Filling Mastered Web Audio Heartbeat Engine
 *
 * STAGE SOUNDCHECK TUNING:
 * Adjust HEARTBEAT_GAIN below (default 2.2) to match hall / projector speaker output.
 * The DynamicsCompressorNode master limiter prevents digital clipping near 0 dBFS.
 */
export const HEARTBEAT_GAIN = 2.2;

export class HeartbeatAudioEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private compressor: DynamicsCompressorNode | null = null;
  private wetGain: GainNode | null = null;
  private convolver: ConvolverNode | null = null;
  private noiseBuffer: AudioBuffer | null = null;
  private muted = false;
  private gainLevel = HEARTBEAT_GAIN;

  /**
   * Synchronously initialize & resume AudioContext inside a user gesture
   * (e.g., presenter pressing ArrowRight / Space / Click) so browsers never block playback.
   */
  public unlock(): void {
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;

    if (!this.ctx) {
      this.ctx = new AudioCtx();

      // Master Limiter / Compressor (safe loudness near 0 dBFS without clipping)
      this.compressor = this.ctx.createDynamicsCompressor();
      this.compressor.threshold.setValueAtTime(-8, this.ctx.currentTime);
      this.compressor.knee.setValueAtTime(6, this.ctx.currentTime);
      this.compressor.ratio.setValueAtTime(12, this.ctx.currentTime);
      this.compressor.attack.setValueAtTime(0.003, this.ctx.currentTime);
      this.compressor.release.setValueAtTime(0.15, this.ctx.currentTime);

      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.setValueAtTime(this.muted ? 0 : this.gainLevel, this.ctx.currentTime);

      this.masterGain.connect(this.compressor);
      this.compressor.connect(this.ctx.destination);

      // Subtle Room Decay (180ms synthesized impulse response, wet = 0.18)
      this.convolver = this.ctx.createConvolver();
      this.convolver.buffer = this.createRoomImpulse(0.18);
      this.wetGain = this.ctx.createGain();
      this.wetGain.gain.setValueAtTime(0.18, this.ctx.currentTime);
      this.convolver.connect(this.wetGain);
      this.wetGain.connect(this.masterGain);

      // Valve closure transient noise buffer (100ms)
      const noiseLen = Math.floor(this.ctx.sampleRate * 0.1);
      this.noiseBuffer = this.ctx.createBuffer(1, noiseLen, this.ctx.sampleRate);
      const data = this.noiseBuffer.getChannelData(0);
      for (let i = 0; i < noiseLen; i++) {
        data[i] = Math.random() * 2 - 1;
      }
    }

    if (this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }
    if (this.masterGain && !this.muted) {
      this.masterGain.gain.cancelScheduledValues(this.ctx.currentTime);
      this.masterGain.gain.setValueAtTime(this.gainLevel, this.ctx.currentTime);
    }
  }

  private createRoomImpulse(durationSec: number): AudioBuffer {
    const ctx = this.ctx!;
    const length = Math.floor(ctx.sampleRate * durationSec);
    const impulse = ctx.createBuffer(2, length, ctx.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const channelData = impulse.getChannelData(ch);
      for (let i = 0; i < length; i++) {
        const decay = Math.pow(1 - i / length, 2.6);
        channelData[i] = (Math.random() * 2 - 1) * decay;
      }
    }
    return impulse;
  }

  public setMuted(muted: boolean): void {
    this.muted = muted;
    if (!this.ctx || !this.masterGain) return;
    const now = this.ctx.currentTime;
    this.masterGain.gain.cancelScheduledValues(now);
    this.masterGain.gain.setTargetAtTime(muted ? 0 : this.gainLevel, now, 0.015);
  }

  public setGain(level: number): void {
    this.gainLevel = Math.max(0, level);
    if (!this.ctx || !this.masterGain || this.muted) return;
    const now = this.ctx.currentTime;
    this.masterGain.gain.cancelScheduledValues(now);
    this.masterGain.gain.setTargetAtTime(this.gainLevel, now, 0.015);
  }

  /**
   * Immediately fade master output down over fadeMs (default 150ms) when presenter skips.
   */
  public fadeOut(fadeMs = 150): void {
    if (!this.ctx || !this.masterGain) return;
    const now = this.ctx.currentTime;
    const dur = Math.max(0.02, fadeMs / 1000);
    this.masterGain.gain.cancelScheduledValues(now);
    this.masterGain.gain.setValueAtTime(this.masterGain.gain.value, now);
    this.masterGain.gain.linearRampToValueAtTime(0.0001, now + dur);
  }

  /**
   * Fires a full layered LUB (t=0) + DUB (t=+260ms) cardiac cycle.
   */
  public playLubDub(): void {
    this.unlock();
    if (this.muted || !this.ctx || !this.masterGain || !this.convolver) return;

    const now = this.ctx.currentTime;
    this.masterGain.gain.cancelScheduledValues(now);
    this.masterGain.gain.setValueAtTime(this.gainLevel, now);

    // ── S1 (LUB — Deeper, heavier thump at t = 0) ──────────────────────────
    // Layer A: Sub-Chest Thump (Sine sweep 78 Hz -> 36 Hz over 160ms)
    this.fireSweep(now, 'sine', 78, 36, 0.16, 0.92);

    // Layer B: Mid-Bass Punch for Laptop/Hall Audibility (Bandpass triangle 145 Hz -> 85 Hz over 120ms)
    this.fireFilteredSweep(now, 'triangle', 145, 85, 0.12, 'bandpass', 120, 1.4, 0.68);

    // Layer C: Valve Closure Transient (25ms low-pass filtered noise burst at 220 Hz)
    this.fireValveTransient(now, 0.025, 220, 0.48);

    // ── S2 (DUB — Tighter, slightly higher at t = +260ms) ──────────────────
    const tDub = now + 0.26;
    // Layer A: Sine sweep 96 Hz -> 48 Hz over 110ms
    this.fireSweep(tDub, 'sine', 96, 48, 0.11, 0.80);

    // Layer B: Punch harmonic (Bandpass triangle 180 Hz -> 110 Hz over 90ms)
    this.fireFilteredSweep(tDub, 'triangle', 180, 110, 0.09, 'bandpass', 150, 1.5, 0.56);
  }

  /**
   * Low resonant sub-transition sweep launching seamlessly into Slide 04 3D CG-01 reveal.
   */
  public playSubTransition(durationSec = 0.72): void {
    this.unlock();
    if (this.muted || !this.ctx || !this.masterGain || !this.convolver) return;

    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    const g = this.ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(42, now);
    osc.frequency.exponentialRampToValueAtTime(92, now + durationSec * 0.45);
    osc.frequency.exponentialRampToValueAtTime(34, now + durationSec);

    g.gain.setValueAtTime(0.001, now);
    g.gain.linearRampToValueAtTime(0.42, now + 0.08);
    g.gain.exponentialRampToValueAtTime(0.0008, now + durationSec);

    osc.connect(g);
    g.connect(this.masterGain);
    g.connect(this.convolver);
    osc.start(now);
    osc.stop(now + durationSec + 0.05);
  }

  private fireSweep(
    startTime: number,
    type: OscillatorType,
    fStart: number,
    fEnd: number,
    dur: number,
    peakGain: number
  ): void {
    const ctx = this.ctx!;
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(fStart, startTime);
    osc.frequency.exponentialRampToValueAtTime(fEnd, startTime + dur);

    g.gain.setValueAtTime(0.0008, startTime);
    g.gain.linearRampToValueAtTime(peakGain, startTime + 0.012);
    g.gain.exponentialRampToValueAtTime(0.0008, startTime + dur + 0.03);

    osc.connect(g);
    g.connect(this.masterGain!);
    g.connect(this.convolver!);
    osc.start(startTime);
    osc.stop(startTime + dur + 0.05);
  }

  private fireFilteredSweep(
    startTime: number,
    type: OscillatorType,
    fStart: number,
    fEnd: number,
    dur: number,
    filterType: BiquadFilterType,
    filterFreq: number,
    q: number,
    peakGain: number
  ): void {
    const ctx = this.ctx!;
    const osc = ctx.createOscillator();
    const filter = ctx.createBiquadFilter();
    const g = ctx.createGain();

    osc.type = type;
    osc.frequency.setValueAtTime(fStart, startTime);
    osc.frequency.exponentialRampToValueAtTime(fEnd, startTime + dur);

    filter.type = filterType;
    filter.frequency.setValueAtTime(filterFreq, startTime);
    filter.Q.setValueAtTime(q, startTime);

    g.gain.setValueAtTime(0.0008, startTime);
    g.gain.linearRampToValueAtTime(peakGain, startTime + 0.01);
    g.gain.exponentialRampToValueAtTime(0.0008, startTime + dur + 0.02);

    osc.connect(filter);
    filter.connect(g);
    g.connect(this.masterGain!);
    g.connect(this.convolver!);
    osc.start(startTime);
    osc.stop(startTime + dur + 0.04);
  }

  private fireValveTransient(startTime: number, dur: number, cutoffHz: number, peakGain: number): void {
    if (!this.noiseBuffer) return;
    const ctx = this.ctx!;
    const src = ctx.createBufferSource();
    src.buffer = this.noiseBuffer;

    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(cutoffHz, startTime);

    const g = ctx.createGain();
    g.gain.setValueAtTime(peakGain, startTime);
    g.gain.exponentialRampToValueAtTime(0.001, startTime + dur);

    src.connect(lp);
    lp.connect(g);
    g.connect(this.masterGain!);
    g.connect(this.convolver!);
    src.start(startTime);
    src.stop(startTime + dur + 0.01);
  }
}

export const HeartbeatAudio = new HeartbeatAudioEngine();
