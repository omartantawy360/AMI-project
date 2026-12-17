/* eslint-disable */
/**
 * ArterialGlimmerVale — Minimal Clinical Precision WebGL2 Horizon for ischa
 * Strict 3-color palette:
 *  - Obsidian Carbon (#07090E -> #0A0D14)
 *  - Arterial Vermilion (#FF3B30) -> Deep Dark Crimson (#5C0E17)
 *  - Sterile White (#F4F5F7) peak micro-dots + <5% Clinical Mint (#10B981) telemetry glints
 */

import * as React from 'react';
import { useEffect, useRef } from 'react';

export interface ArterialGlimmerValeProps {
  style?: React.CSSProperties;
}

const MAX_PTS = 22000;
const ROWS = 22;
const BLOOM_LEVELS = 3;

const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));

function mulberry32(a: number) {
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function buildHorizonDots(): Float32Array {
  const rnd = mulberry32(7919);
  const data = new Float32Array(MAX_PTS * 4);
  const perRow = Math.floor(MAX_PTS / ROWS);
  let idx = 0;

  for (let r = 0; r < ROWS; r++) {
    const vBase = r / (ROWS - 1);
    const rowOff = rnd();
    for (let c = 0; c < perRow && idx < MAX_PTS; c++) {
      const u = -0.06 + (1.12 * (c + rowOff + (rnd() - 0.5) * 0.45)) / perRow;
      const v = clamp(vBase + (rnd() - 0.5) * (0.35 / ROWS), 0, 1);
      const o = idx++ * 4;
      data[o] = u;
      data[o + 1] = v;
      data[o + 2] = rnd();
      data[o + 3] = rnd();
    }
  }
  return data;
}

const FS_VS = `#version 300 es
in vec2 a_p;
out vec2 v_uv;
void main() {
  v_uv = a_p * 0.5 + 0.5;
  gl_Position = vec4(a_p, 0.0, 1.0);
}`;

const BACKDROP_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform vec2 u_res;
uniform float u_time;
uniform vec2 u_mouse;
uniform float u_scroll;
uniform float u_pulse;
out vec4 o;

float horizonY(float x, float t, float scroll) {
  float xs = x + u_mouse.x * 0.018 + scroll * 0.14;
  float w1 = 0.036 * sin(xs * 4.4 - t * 0.34);
  float w2 = 0.016 * sin(xs * 8.6 + t * 0.24 + 1.2);
  float w3 = 0.008 * cos(xs * 14.0 - t * 0.18);
  return 0.505 + w1 + w2 + w3 - scroll * 0.045 - u_mouse.y * 0.012;
}

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

void main() {
  vec2 uv = v_uv;
  vec2 px = gl_FragCoord.xy;
  float asp = u_res.x / max(u_res.y, 1.0);
  vec2 p = (uv - 0.5) * vec2(asp, 1.0);

  vec3 cDark = vec3(0.027, 0.035, 0.055);
  vec3 cMid  = vec3(0.039, 0.051, 0.078);
  float centerBand = exp(-pow((uv.y - 0.50) * 3.2, 2.0));
  vec3 col = mix(cDark, cMid, centerBand * 0.85);

  float radMask = smoothstep(1.18, 0.22, length(p));

  float dpr = max(1.0, min(2.0, u_res.x / 1280.0));
  float gridStep = 28.0 * dpr;
  vec2 gMod = mod(px, gridStep);
  float gx = 1.0 - smoothstep(0.0, 1.05, min(gMod.x, gridStep - gMod.x));
  float gy = 1.0 - smoothstep(0.0, 1.05, min(gMod.y, gridStep - gMod.y));
  float gridLine = max(gx, gy);
  col += vec3(1.0) * gridLine * 0.024 * radMask;

  float diagDist = abs(p.x + p.y) / 1.41421356;
  float pixelSize = 1.0 / max(u_res.y, 1.0);
  float diagLine = 1.0 - smoothstep(0.0, pixelSize * 1.4, diagDist);
  col += vec3(1.0) * diagLine * 0.040 * radMask;

  float hy = horizonY(uv.x, u_time, u_scroll);
  float dH = uv.y - hy;

  vec3 vermilion = vec3(1.0, 0.231, 0.188);
  vec3 crimson   = vec3(0.361, 0.055, 0.090);
  vec3 sterile   = vec3(0.957, 0.961, 0.969);

  float lowerCut = smoothstep(0.35, 0.46, uv.y);
  float crestGlow = exp(-abs(dH) * 38.0) * lowerCut;
  float deepGlow  = exp(-pow(dH * 10.5, 2.0)) * lowerCut;
  col += crimson * deepGlow * 0.42;
  col += vermilion * crestGlow * 0.14;

  float lineW = pixelSize * 1.35;
  float c0 = 1.0 - smoothstep(0.0, lineW, abs(dH));
  float c1 = 1.0 - smoothstep(0.0, lineW, abs(dH + 0.022 + 0.008 * sin(uv.x * 5.0 + u_time * 0.25)));
  float c2 = 1.0 - smoothstep(0.0, lineW, abs(dH + 0.048 - 0.006 * cos(uv.x * 3.8 - u_time * 0.20)));

  col += mix(vermilion, sterile, 0.55) * c0 * 0.34 * lowerCut;
  col += vermilion * c1 * 0.16 * lowerCut;
  col += crimson * c2 * 0.22 * lowerCut;

  if (u_pulse >= 0.0 && u_pulse < 2.2) {
    vec2 center = vec2(0.0, 0.01) + u_mouse * vec2(0.025, -0.02);
    float dist = length(p - center);
    float radius = 0.08 + u_pulse * 0.48;
    float fade = pow(1.0 - u_pulse / 2.2, 1.5);
    float ringEdge = exp(-pow((dist - radius) * 32.0, 2.0));
    float ringCore = 1.0 - smoothstep(0.0, pixelSize * 2.2, abs(dist - radius));
    col += vermilion * (ringEdge * 0.18 + ringCore * 0.32) * fade;
  }

  float vig = smoothstep(1.38, 0.32, length(p));
  col *= mix(0.68, 1.0, vig);
  col += (hash(px + fract(u_time)) - 0.5) * 0.006;

  o = vec4(col, 1.0);
}`;

const DOTS_VS = `#version 300 es
precision highp float;
in vec4 a_pt;
uniform vec2 u_res;
uniform float u_dpr;
uniform float u_time;
uniform vec2 u_mouse;
uniform float u_scroll;
out vec3 v_col;
out float v_alpha;

float horizonY(float x, float t, float scroll) {
  float xs = x + u_mouse.x * 0.018 + scroll * 0.14;
  float w1 = 0.036 * sin(xs * 4.4 - t * 0.34);
  float w2 = 0.016 * sin(xs * 8.6 + t * 0.24 + 1.2);
  float w3 = 0.008 * cos(xs * 14.0 - t * 0.18);
  return 0.505 + w1 + w2 + w3 - scroll * 0.045 - u_mouse.y * 0.012;
}

void main() {
  float u = a_pt.x;
  float v = a_pt.y;
  float s1 = a_pt.z;
  float s2 = a_pt.w;

  float depthWave = 0.012 * sin(u * 6.5 - u_time * 0.42 + v * 3.1);
  float y = horizonY(u, u_time, u_scroll) - pow(v, 1.35) * 0.115 + depthWave * (1.0 - v * 0.5);
  float x = u - u_mouse.x * (0.010 + v * 0.018);

  gl_Position = vec4(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);

  vec3 sterile   = vec3(0.957, 0.961, 0.969);
  vec3 vermilion = vec3(1.0, 0.231, 0.188);
  vec3 crimson   = vec3(0.361, 0.055, 0.090);
  vec3 mint      = vec3(0.063, 0.725, 0.506);

  float peakMask = exp(-v * 9.0);
  vec3 col = mix(crimson, vermilion, smoothstep(0.85, 0.12, v));
  col = mix(col, sterile, peakMask * (0.55 + 0.45 * s1));

  bool isMint = s2 > 0.965 && v < 0.55;
  if (isMint) {
    col = mint;
  }

  float tw = 0.62 + 0.38 * pow(0.5 + 0.5 * sin(u_time * 1.4 + s1 * 42.0), 4.0);
  float lowerMask = smoothstep(0.36, 0.43, y);
  float shoulderFade = (1.0 - smoothstep(0.55, 1.0, v)) * (0.42 + 0.58 * peakMask);
  float intensity = shoulderFade * tw * lowerMask * (isMint ? 0.85 : (0.55 + 0.75 * peakMask));

  v_col = col * intensity;
  v_alpha = clamp(intensity, 0.0, 1.0);

  float ptPx = mix(1.0, 2.0, peakMask * 0.65 + s1 * 0.35) * u_dpr;
  gl_PointSize = lowerMask > 0.01 ? clamp(ptPx, 1.0, 2.2 * u_dpr) : 0.0;
}`;

const DOTS_FS = `#version 300 es
precision highp float;
in vec3 v_col;
in float v_alpha;
out vec4 o;
void main() {
  vec2 q = gl_PointCoord * 2.0 - 1.0;
  float d = dot(q, q);
  if (d > 1.0) discard;
  float crisp = 1.0 - smoothstep(0.35, 1.0, d);
  o = vec4(v_col * crisp, v_alpha * crisp);
}`;

const DOWN_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_src;
uniform vec2 u_texel;
uniform float u_pre;
out vec4 o;
void main() {
  vec2 h = u_texel * 0.5;
  vec3 s = texture(u_src, v_uv).rgb * 4.0;
  s += texture(u_src, v_uv - h).rgb;
  s += texture(u_src, v_uv + h).rgb;
  s += texture(u_src, v_uv + vec2(h.x, -h.y)).rgb;
  s += texture(u_src, v_uv - vec2(h.x, -h.y)).rgb;
  s /= 8.0;
  if (u_pre > 0.5) {
    float lum = max(s.r, max(s.g, s.b));
    float w = smoothstep(0.28, 0.85, lum);
    s *= w;
  }
  o = vec4(s, 1.0);
}`;

const UP_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_src;
uniform vec2 u_texel;
out vec4 o;
void main() {
  vec2 h = u_texel * 0.5;
  vec3 s = texture(u_src, v_uv + vec2(-h.x * 2.0, 0.0)).rgb;
  s += texture(u_src, v_uv + vec2(-h.x, h.y)).rgb * 2.0;
  s += texture(u_src, v_uv + vec2(0.0, h.y * 2.0)).rgb;
  s += texture(u_src, v_uv + vec2(h.x, h.y)).rgb * 2.0;
  s += texture(u_src, v_uv + vec2(h.x * 2.0, 0.0)).rgb;
  s += texture(u_src, v_uv + vec2(h.x, -h.y)).rgb * 2.0;
  s += texture(u_src, v_uv + vec2(0.0, -h.y * 2.0)).rgb;
  s += texture(u_src, v_uv + vec2(-h.x, -h.y)).rgb * 2.0;
  o = vec4(s / 12.0, 1.0);
}`;

const COMPOSITE_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_scene;
uniform sampler2D u_bloom;
out vec4 o;
void main() {
  vec3 scene = texture(u_scene, v_uv).rgb;
  vec3 bloom = texture(u_bloom, v_uv).rgb;
  vec3 col = scene + bloom * 0.24;
  o = vec4(col, 1.0);
}`;

type Uniforms = Record<string, WebGLUniformLocation | null>;
interface Target {
  tex: WebGLTexture;
  fb: WebGLFramebuffer;
  w: number;
  h: number;
}

function makeProgram(gl: WebGL2RenderingContext, vs: string, fs: string, names: string[]) {
  const compile = (type: number, src: string) => {
    const s = gl.createShader(type)!;
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(s) || 'shader compile failed');
    }
    return s;
  };
  const prog = gl.createProgram()!;
  gl.attachShader(prog, compile(gl.VERTEX_SHADER, vs));
  gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(prog) || 'program link failed');
  }
  const u: Uniforms = {};
  for (const n of names) u[n] = gl.getUniformLocation(prog, n);
  return { prog, u };
}

function makeTarget(gl: WebGL2RenderingContext, w: number, h: number, hdr: boolean): Target {
  const tex = gl.createTexture()!;
  gl.bindTexture(gl.TEXTURE_2D, tex);
  if (hdr) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
  else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  const fb = gl.createFramebuffer()!;
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  return { tex, fb, w, h };
}

function freeTarget(gl: WebGL2RenderingContext, t: Target) {
  gl.deleteTexture(t.tex);
  gl.deleteFramebuffer(t.fb);
}

export default function ArterialGlimmerVale({ style }: ArterialGlimmerValeProps) {
  const rootRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const root = rootRef.current;
    const canvas = canvasRef.current;
    if (!root || !canvas) return;

    const gl = canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      powerPreference: 'high-performance',
    }) as WebGL2RenderingContext | null;
    if (!gl) return;

    let hdr = !!gl.getExtension('EXT_color_buffer_float');
    let visible = true;
    const heroEl = document.getElementById('hero-runway');
    const io = new IntersectionObserver(
      (entries) => {
        visible = entries[0].isIntersecting;
      },
      { threshold: 0.01 }
    );
    if (heroEl) io.observe(heroEl);

    const quadBuf = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);

    const makeQuadVao = (prog: WebGLProgram) => {
      const vao = gl.createVertexArray()!;
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
      const loc = gl.getAttribLocation(prog, 'a_p');
      if (loc >= 0) {
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
      }
      gl.bindVertexArray(null);
      return vao;
    };

    const backdrop = makeProgram(gl, FS_VS, BACKDROP_FS, ['u_res', 'u_time', 'u_mouse', 'u_scroll', 'u_pulse']);
    const backdropVao = makeQuadVao(backdrop.prog);

    const dots = makeProgram(gl, DOTS_VS, DOTS_FS, ['u_res', 'u_dpr', 'u_time', 'u_mouse', 'u_scroll']);
    const dotsBuf = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, dotsBuf);
    gl.bufferData(gl.ARRAY_BUFFER, buildHorizonDots(), gl.STATIC_DRAW);
    const dotsVao = gl.createVertexArray()!;
    gl.bindVertexArray(dotsVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, dotsBuf);
    const ptLoc = gl.getAttribLocation(dots.prog, 'a_pt');
    gl.enableVertexAttribArray(ptLoc);
    gl.vertexAttribPointer(ptLoc, 4, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    const down = makeProgram(gl, FS_VS, DOWN_FS, ['u_src', 'u_texel', 'u_pre']);
    const downVao = makeQuadVao(down.prog);
    const up = makeProgram(gl, FS_VS, UP_FS, ['u_src', 'u_texel']);
    const upVao = makeQuadVao(up.prog);
    const comp = makeProgram(gl, FS_VS, COMPOSITE_FS, ['u_scene', 'u_bloom']);
    const compVao = makeQuadVao(comp.prog);

    let sceneT: Target | null = null;
    let bloom: Target[] = [];

    const allocate = (cw: number, ch: number) => {
      if (sceneT) freeTarget(gl, sceneT);
      bloom.forEach((t) => freeTarget(gl, t));
      sceneT = makeTarget(gl, cw, ch, hdr);
      gl.bindFramebuffer(gl.FRAMEBUFFER, sceneT.fb);
      if (hdr && gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
        freeTarget(gl, sceneT);
        hdr = false;
        sceneT = makeTarget(gl, cw, ch, false);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      bloom = [];
      let w = cw;
      let h = ch;
      for (let i = 0; i < BLOOM_LEVELS; i++) {
        w = Math.max(1, w >> 1);
        h = Math.max(1, h >> 1);
        bloom.push(makeTarget(gl, w, h, hdr));
      }
    };

    const mouse = { tx: 0, ty: 0, x: 0, y: 0 };
    const onMove = (e: PointerEvent) => {
      mouse.tx = clamp((e.clientX / Math.max(1, window.innerWidth)) * 2 - 1, -1, 1);
      mouse.ty = clamp((e.clientY / Math.max(1, window.innerHeight)) * 2 - 1, -1, 1);
    };
    window.addEventListener('pointermove', onMove, { passive: true });

    let pulseT = -1;
    let autoPulseTimer = 1.8;
    const triggerPulse = () => {
      pulseT = 0;
      autoPulseTimer = 0;
    };
    const pulseBtn = document.getElementById('btn-hero-pulse');
    if (pulseBtn) pulseBtn.addEventListener('click', triggerPulse);

    let sizeW = root.offsetWidth || window.innerWidth || 1280;
    let sizeH = root.offsetHeight || window.innerHeight || 800;
    const ro = new ResizeObserver(() => {
      sizeW = root.offsetWidth || window.innerWidth || 1280;
      sizeH = root.offsetHeight || window.innerHeight || 800;
    });
    ro.observe(root);

    let prev = performance.now();
    let scrollSm = 0;
    let raf = 0;

    const frame = (now: number) => {
      raf = requestAnimationFrame(frame);
      const dt = Math.min(0.05, Math.max(0, (now - prev) / 1000));
      prev = now;
      if (!visible || sizeW < 2 || sizeH < 2) return;
      const ov = document.getElementById('intro-overlay');
      if (ov && !ov.classList.contains('p5') && !ov.classList.contains('is-gone')) return;

      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const cw = Math.round(sizeW * dpr);
      const ch = Math.round(sizeH * dpr);
      if (canvas.width !== cw || canvas.height !== ch || !sceneT || sceneT.w !== cw || sceneT.h !== ch) {
        canvas.width = cw;
        canvas.height = ch;
        allocate(cw, ch);
      }

      mouse.x += (mouse.tx - mouse.x) * (1 - Math.exp(-4.5 * dt));
      mouse.y += (mouse.ty - mouse.y) * (1 - Math.exp(-4.5 * dt));

      let rawSp = 0;
      if (heroEl) {
        const r = heroEl.getBoundingClientRect();
        const maxS = Math.max(1, heroEl.offsetHeight - window.innerHeight);
        rawSp = clamp(-r.top / maxS, 0, 1);
      }
      scrollSm += (rawSp - scrollSm) * (1 - Math.exp(-7 * dt));

      autoPulseTimer += dt;
      if (autoPulseTimer >= 4.5) {
        autoPulseTimer = 0;
        pulseT = 0;
      }
      if (pulseT >= 0) {
        pulseT += dt;
        if (pulseT >= 2.2) pulseT = -1;
      }

      const tSec = now * 0.001;

      gl.bindFramebuffer(gl.FRAMEBUFFER, sceneT!.fb);
      gl.viewport(0, 0, cw, ch);
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.BLEND);

      gl.useProgram(backdrop.prog);
      gl.uniform2f(backdrop.u.u_res, cw, ch);
      gl.uniform1f(backdrop.u.u_time, tSec);
      gl.uniform2f(backdrop.u.u_mouse, mouse.x, mouse.y);
      gl.uniform1f(backdrop.u.u_scroll, scrollSm);
      gl.uniform1f(backdrop.u.u_pulse, pulseT);
      gl.bindVertexArray(backdropVao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.useProgram(dots.prog);
      gl.uniform2f(dots.u.u_res, cw, ch);
      gl.uniform1f(dots.u.u_dpr, dpr);
      gl.uniform1f(dots.u.u_time, tSec);
      gl.uniform2f(dots.u.u_mouse, mouse.x, mouse.y);
      gl.uniform1f(dots.u.u_scroll, scrollSm);
      gl.bindVertexArray(dotsVao);
      gl.drawArrays(gl.POINTS, 0, MAX_PTS);

      gl.disable(gl.BLEND);
      gl.useProgram(down.prog);
      gl.bindVertexArray(downVao);
      gl.activeTexture(gl.TEXTURE0);
      gl.uniform1i(down.u.u_src, 0);
      let src: Target = sceneT!;
      for (let i = 0; i < bloom.length; i++) {
        const dst = bloom[i];
        gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fb);
        gl.viewport(0, 0, dst.w, dst.h);
        gl.bindTexture(gl.TEXTURE_2D, src.tex);
        gl.uniform2f(down.u.u_texel, 1 / src.w, 1 / src.h);
        gl.uniform1f(down.u.u_pre, i === 0 ? 1 : 0);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        src = dst;
      }

      gl.useProgram(up.prog);
      gl.bindVertexArray(upVao);
      gl.uniform1i(up.u.u_src, 0);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      for (let i = bloom.length - 1; i > 0; i--) {
        const from = bloom[i];
        const dst = bloom[i - 1];
        gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fb);
        gl.viewport(0, 0, dst.w, dst.h);
        gl.bindTexture(gl.TEXTURE_2D, from.tex);
        gl.uniform2f(up.u.u_texel, 1 / from.w, 1 / from.h);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }

      gl.disable(gl.BLEND);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, cw, ch);
      gl.useProgram(comp.prog);
      gl.bindVertexArray(compVao);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, sceneT!.tex);
      gl.uniform1i(comp.u.u_scene, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, bloom[0].tex);
      gl.uniform1i(comp.u.u_bloom, 1);
      gl.activeTexture(gl.TEXTURE0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindVertexArray(null);
    };

    raf = requestAnimationFrame(frame);

    return () => {
      cancelAnimationFrame(raf);
      io.disconnect();
      ro.disconnect();
      window.removeEventListener('pointermove', onMove);
      if (pulseBtn) pulseBtn.removeEventListener('click', triggerPulse);
      if (sceneT) freeTarget(gl, sceneT);
      bloom.forEach((t) => freeTarget(gl, t));
    };
  }, []);

  return (
    <div
      ref={rootRef}
      aria-hidden="true"
      style={{
        position: 'absolute',
        inset: 0,
        width: '100%',
        height: '100%',
        overflow: 'hidden',
        background: '#07090E',
        isolation: 'isolate',
        pointerEvents: 'none',
        ...style,
      }}
    >
      <canvas
        ref={canvasRef}
        style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', display: 'block' }}
      />
    </div>
  );
}
