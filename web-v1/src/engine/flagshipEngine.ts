// @ts-nocheck
/* eslint-disable */
/**
 * Modular interactive engine for the ischa flagship experience:
 * Blueprint Intro, Adaptive Navbar, WebGL2 Arterial Horizon, Three.js 3D Bracelet,
 * 360vh Time-is-Muscle Simulator, 3D Clinical Folders, Viscous Liquid X-Ray,
 * Catmull-Rom Protocol + Lanyard Physics, Live 3-Lead ECG Lab, Benchmarks,
 * Design System Accordion, Monumental Footer Spring Capsules, and EN/AR i18n.
 */

export function bootFlagshipEngine(): void {
  const introEl = document.getElementById('intro-overlay');
  if (introEl && introEl.dataset.booted === '1') return;
  if (introEl) introEl.dataset.booted = '1';

      'use strict';

      const lerp = (a, b, t) => a + (b - a) * t;
      const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
      let currentLang = 'en';
      let triggerHeroRise = function () {};
      let triggerHeroShockwave = function () {};

      /* =========================================================
         0. VIDEO-ACCURATE BRAND ARCHITECTURE INTRO + CURTAIN WIPE
      ========================================================== */
      let introTimers = [];
      let introTickerRaf = 0;

      function clearIntroTimers() {
        introTimers.forEach((id) => clearTimeout(id));
        introTimers = [];
        cancelAnimationFrame(introTickerRaf);
      }

      function skipIntro() {
        const ov = document.getElementById('intro-overlay');
        if (!ov) return;
        clearIntroTimers();
        ov.classList.remove('is-resetting');
        ov.classList.add('p1', 'p2', 'p3', 'p4', 'p5');
        triggerHeroRise();
        introTimers.push(setTimeout(() => { ov.classList.add('is-gone'); }, 600));
      }

      function playIntro(_forcePlay) {
        const ov = document.getElementById('intro-overlay');
        const pctEl = document.getElementById('intro-pct');
        const tcEl = document.getElementById('intro-timecode');
        if (!ov) { triggerHeroRise(); return; }
        clearIntroTimers();

        // Instantly snap curtains & SVG guides back to frame 0 without reverse-transitioning
        ov.classList.add('is-resetting');
        ov.classList.remove('is-gone', 'p1', 'p2', 'p3', 'p4', 'p5');
        if (pctEl) pctEl.textContent = '00%';
        if (tcEl) tcEl.textContent = '00:00:00';
        void ov.offsetWidth;

        requestAnimationFrame(() => {
          ov.classList.remove('is-resetting');
          void ov.offsetWidth;

          const startT = performance.now();
          const dur = 3100;
          function tickPct(now) {
            const elapsed = now - startT;
            const p = clamp(elapsed / dur, 0, 1);
            if (pctEl) pctEl.textContent = `${String(Math.round(p * 100)).padStart(2, '0')}%`;
            if (tcEl) {
              const secs = Math.floor(elapsed / 1000);
              const frames = Math.floor(((elapsed % 1000) / 1000) * 30);
              tcEl.textContent = `00:${String(secs).padStart(2, '0')}:${String(frames).padStart(2, '0')}`;
            }
            if (p < 1) introTickerRaf = requestAnimationFrame(tickPct);
          }
          introTickerRaf = requestAnimationFrame(tickPct);

          // Exact Video Choreography: Blueprint Lines -> Capsules -> Vermilion Dot -> ischa Lockup -> Curtain Wipe
          introTimers.push(setTimeout(() => ov.classList.add('p1'), 50));
          introTimers.push(setTimeout(() => ov.classList.add('p2'), 820));
          introTimers.push(setTimeout(() => ov.classList.add('p3'), 1520));
          introTimers.push(setTimeout(() => ov.classList.add('p4'), 2180));
          introTimers.push(setTimeout(() => {
            ov.classList.add('p5');
            triggerHeroRise();
            triggerHeroShockwave();
          }, 3120));
          introTimers.push(setTimeout(() => ov.classList.add('is-gone'), 3950));
        });
      }

      /* =========================================================
         1. ARCHITECTURAL NAVBAR, SCROLL PROGRESS & CHAPTER RAIL
      ========================================================== */
      function initNavbar() {
        const nav = document.getElementById('editorial-nav');
        const bar = document.getElementById('top-progress-bar');
        const navLinks = Array.from(document.querySelectorAll('.ed-link'));
        const railDots = Array.from(document.querySelectorAll('.rail-dot'));
        const lightSections = Array.from(document.querySelectorAll('.light-section'));
        const trackedIds = ['hero-runway', 'time-is-muscle', 'clinical-case', 'protocol', 'ecglab', 'benchmarks'];
        const trackedEls = trackedIds.map((id) => document.getElementById(id)).filter(Boolean);

        const mobBtn = document.getElementById('mobile-menu-btn');
        const mobDrawer = document.getElementById('mobile-drawer');
        if (mobBtn && mobDrawer) {
          mobBtn.addEventListener('click', () => mobDrawer.classList.toggle('is-open'));
          mobDrawer.querySelectorAll('.mob-link').forEach((a) => {
            a.addEventListener('click', () => mobDrawer.classList.remove('is-open'));
          });
        }

        let ticking = false;
        function updateNav() {
          ticking = false;
          const scrollY = window.scrollY || window.pageYOffset || 0;
          const docH = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
          if (bar) bar.style.transform = `scaleX(${clamp(scrollY / docH, 0, 1).toFixed(4)})`;

          if (nav) {
            nav.classList.toggle('is-scrolled', scrollY > 24);
            let overLight = false;
            for (const sec of lightSections) {
              const r = sec.getBoundingClientRect();
              if (r.top <= 48 && r.bottom >= 48) { overLight = true; break; }
            }
            nav.classList.toggle('is-light', overLight);
          }

          let activeId = 'hero-runway';
          const probe = window.innerHeight * 0.35;
          for (const el of trackedEls) {
            const r = el.getBoundingClientRect();
            if (r.top <= probe && r.bottom >= probe) { activeId = el.id; break; }
          }
          navLinks.forEach((a) => a.classList.toggle('active', a.dataset.sec === activeId));
          railDots.forEach((d) => d.classList.toggle('active', d.dataset.sec === activeId));
        }

        window.addEventListener('scroll', () => {
          if (!ticking) { ticking = true; requestAnimationFrame(updateNav); }
        }, { passive: true });
        window.addEventListener('resize', updateNav, { passive: true });
        updateNav();
      }

      /* =========================================================
         2. HERO BACKGROUND: ARTERIAL VOLUMETRIC WEBGL2 HORIZON
      ========================================================== */
      function initGlimmerHorizon() {
        const canvas = document.getElementById('glimmer-canvas');
        const hero = document.getElementById('hero-runway');
        if (!canvas || !hero) return;

        let visible = true;
        const io = new IntersectionObserver((entries) => {
          visible = entries[0].isIntersecting;
        }, { threshold: 0.01 });
        io.observe(hero);

        const mouse = { tx: 0, ty: 0, x: 0, y: 0 };
        let shockwaveT = -10;
        triggerHeroShockwave = function () { shockwaveT = 0; };

        window.addEventListener('pointermove', (e) => {
          mouse.tx = (e.clientX / Math.max(1, window.innerWidth)) * 2 - 1;
          mouse.ty = (e.clientY / Math.max(1, window.innerHeight)) * 2 - 1;
        }, { passive: true });

        const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, powerPreference: 'high-performance' });
        if (!gl) {
          const ctx = canvas.getContext('2d');
          if (!ctx) return;
          const resize2d = () => {
            canvas.width = canvas.clientWidth || window.innerWidth;
            canvas.height = canvas.clientHeight || window.innerHeight;
          };
          resize2d();
          window.addEventListener('resize', resize2d, { passive: true });
          const draw2d = (now) => {
            requestAnimationFrame(draw2d);
            if (!visible) return;
            const w = canvas.width, h = canvas.height;
            const t = now * 0.0006;
            const g = ctx.createRadialGradient(w * 0.65, h * 0.48, 20, w * 0.65, h * 0.48, Math.max(w, h) * 0.75);
            g.addColorStop(0, `rgba(255,59,48,${(0.16 + 0.05 * Math.sin(t * 2)).toFixed(3)})`);
            g.addColorStop(0.45, 'rgba(60,12,24,0.22)');
            g.addColorStop(1, '#07070A');
            ctx.fillStyle = '#07070A';
            ctx.fillRect(0, 0, w, h);
            ctx.fillStyle = g;
            ctx.fillRect(0, 0, w, h);
          };
          requestAnimationFrame(draw2d);
          return;
        }

        const vsSrc = `#version 300 es
        in vec2 a_p;
        out vec2 v_uv;
        void main() { v_uv = a_p * 0.5 + 0.5; gl_Position = vec4(a_p, 0.0, 1.0); }`;

        const fsSrc = `#version 300 es
        precision highp float;
        in vec2 v_uv;
        uniform vec2 u_res;
        uniform float u_time;
        uniform vec2 u_mouse;
        uniform float u_shock;
        out vec4 o;

        float hash(vec2 p) {
          return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
        }
        float noise(vec2 p) {
          vec2 i = floor(p), f = fract(p);
          f = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
            mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x),
            f.y
          );
        }

        void main() {
          vec2 uv = v_uv;
          float asp = u_res.x / max(u_res.y, 1.0);
          vec2 p = (uv - 0.5) * vec2(asp, 1.0);

          vec3 col = mix(vec3(0.025, 0.028, 0.045), vec3(0.05, 0.022, 0.035), smoothstep(0.0, 0.85, 1.0 - uv.y));

          // Two overlapping volumetric arterial ridges
          float x = uv.x + u_mouse.x * 0.04;
          float rFar = 0.38 + 0.08 * sin(x * 4.2 + u_time * 0.35) + 0.035 * sin(x * 9.5 - u_time * 0.5);
          float rNear = 0.28 + 0.095 * sin(x * 3.1 - u_time * 0.42 + 1.4) + 0.03 * cos(x * 7.8 + u_time * 0.3);

          float dFar = uv.y - rFar;
          float dNear = uv.y - rNear;

          // Far ridge glow & glitter band
          float farBand = exp(-pow(max(0.0, dFar) * 9.5, 1.8)) * smoothstep(-0.18, 0.02, dFar);
          float farSpark = pow(noise(vec2(x * 90.0, uv.y * 65.0 - u_time * 0.4)), 4.0);
          col += vec3(0.75, 0.14, 0.22) * farBand * (0.28 + 0.9 * farSpark);

          // Near ridge occludes far ridge cleanly
          float nearMask = smoothstep(0.012, -0.012, dNear);
          col = mix(col, vec3(0.03, 0.032, 0.048), nearMask * 0.88);

          float nearCrest = exp(-abs(dNear) * 28.0);
          float nearShoulder = exp(-max(0.0, -dNear) * 10.0) * nearMask;
          float nearSpark = pow(noise(vec2(x * 130.0 + u_time * 0.25, uv.y * 95.0)), 3.6);
          float mintSpark = step(0.87, noise(vec2(x * 160.0, uv.y * 120.0 + floor(u_time * 2.0) * 0.17)));

          vec3 crestCol = mix(vec3(1.0, 0.23, 0.19), vec3(0.98, 0.95, 0.96), nearCrest * 0.65);
          col += crestCol * (nearCrest * 0.62 + nearShoulder * (0.18 + 1.15 * nearSpark));
          col += vec3(0.06, 0.72, 0.50) * mintSpark * nearShoulder * 0.55;

          // 3D R-Peak Heartbeat Shockwave radiating from bracelet focal point
          vec2 center = vec2(0.26 * asp, 0.02) + u_mouse * vec2(0.04, -0.03);
          float dist = length(p - center);
          if (u_shock >= 0.0 && u_shock < 2.2) {
            float rad = u_shock * 0.85;
            float ring = exp(-pow((dist - rad) * 14.0, 2.0)) * (1.0 - u_shock / 2.2);
            col += vec3(1.0, 0.26, 0.21) * ring * 0.52;
          }

          // Ambient soft glow behind 3D bracelet
          col += vec3(0.95, 0.18, 0.18) * exp(-dist * dist * 3.6) * 0.16;

          // Vignette + micro film grain
          float vig = smoothstep(1.35, 0.35, length(p));
          col *= mix(0.55, 1.0, vig);
          col += (hash(uv * u_res + fract(u_time)) - 0.5) * 0.018;

          o = vec4(col, 1.0);
        }`;

        function compile(type, src) {
          const s = gl.createShader(type);
          gl.shaderSource(s, src);
          gl.compileShader(s);
          if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) || 'shader fail');
          return s;
        }
        const prog = gl.createProgram();
        gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
        gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
        gl.linkProgram(prog);

        const buf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
        const loc = gl.getAttribLocation(prog, 'a_p');
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

        const uRes = gl.getUniformLocation(prog, 'u_res');
        const uTime = gl.getUniformLocation(prog, 'u_time');
        const uMouse = gl.getUniformLocation(prog, 'u_mouse');
        const uShock = gl.getUniformLocation(prog, 'u_shock');

        function resize() {
          const dpr = Math.min(1.5, window.devicePixelRatio || 1);
          const w = Math.max(1, Math.round((canvas.clientWidth || window.innerWidth) * dpr));
          const h = Math.max(1, Math.round((canvas.clientHeight || window.innerHeight) * dpr));
          if (canvas.width !== w || canvas.height !== h) {
            canvas.width = w;
            canvas.height = h;
          }
        }
        resize();
        window.addEventListener('resize', resize, { passive: true });

        let prev = performance.now();
        let autoPulse = 0;
        function render(now) {
          requestAnimationFrame(render);
          const dt = Math.min(0.05, (now - prev) / 1000);
          prev = now;
          if (!visible) return;

          mouse.x = lerp(mouse.x, mouse.tx, 1 - Math.exp(-4 * dt));
          mouse.y = lerp(mouse.y, mouse.ty, 1 - Math.exp(-4 * dt));

          autoPulse += dt;
          if (autoPulse > 3.8) { autoPulse = 0; shockwaveT = 0; }
          if (shockwaveT >= 0) shockwaveT += dt;

          gl.viewport(0, 0, canvas.width, canvas.height);
          gl.useProgram(prog);
          gl.uniform2f(uRes, canvas.width, canvas.height);
          gl.uniform1f(uTime, now * 0.001);
          gl.uniform2f(uMouse, mouse.x, mouse.y);
          gl.uniform1f(uShock, shockwaveT);
          gl.drawArrays(gl.TRIANGLES, 0, 3);
        }
        requestAnimationFrame(render);
      }

      /* =========================================================
         3. STUDIO-LIT THREE.JS 3D ISCHA BRACELET + 380VH CHOREOGRAPHY
      ========================================================== */
      function initThreeBand() {
        const canvas = document.getElementById('three-canvas');
        const hero = document.getElementById('hero-runway');
        if (!canvas || !hero || typeof THREE === 'undefined') return;

        let visible = true;
        const io = new IntersectionObserver((entries) => {
          visible = entries[0].isIntersecting;
        }, { threshold: 0.01 });
        io.observe(hero);

        const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: 'high-performance' });
        renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
        renderer.toneMapping = THREE.ACESFilmicToneMapping;
        renderer.toneMappingExposure = 1.18;

        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(32, 1, 0.1, 100);
        camera.position.set(0, 0.15, 8.6);

        // Studio Softbox Equirectangular Environment Map (Procedural, Zero External URLs)
        function createStudioEnv() {
          const c = document.createElement('canvas');
          c.width = 512; c.height = 256;
          const ctx = c.getContext('2d');
          ctx.fillStyle = '#090B12';
          ctx.fillRect(0, 0, 512, 256);
          const drawSoftbox = (x, y, w, h, col) => {
            const g = ctx.createRadialGradient(x + w / 2, y + h / 2, 4, x + w / 2, y + h / 2, Math.max(w, h) * 0.6);
            g.addColorStop(0, col);
            g.addColorStop(1, 'rgba(0,0,0,0)');
            ctx.fillStyle = g;
            ctx.fillRect(x - w, y - h, w * 3, h * 3);
          };
          drawSoftbox(90, 28, 170, 50, 'rgba(255,255,255,0.95)');
          drawSoftbox(310, 40, 140, 44, 'rgba(210,225,255,0.75)');
          drawSoftbox(190, 165, 160, 42, 'rgba(255,68,58,0.48)');
          const tex = new THREE.CanvasTexture(c);
          tex.mapping = THREE.EquirectangularReflectionMapping;
          return tex;
        }
        scene.environment = createStudioEnv();

        const keyLight = new THREE.DirectionalLight(0xffffff, 2.2);
        keyLight.position.set(5, 7, 6);
        scene.add(keyLight);

        const rimLight = new THREE.DirectionalLight(0xff453a, 1.35);
        rimLight.position.set(-6, -3, -4);
        scene.add(rimLight);

        const fillLight = new THREE.DirectionalLight(0x9fb8ff, 0.9);
        fillLight.position.set(-5, 4, 4);
        scene.add(fillLight);

        scene.add(new THREE.AmbientLight(0xffffff, 0.35));

        const rootGroup = new THREE.Group();
        scene.add(rootGroup);

        // Materials
        const steelMat = new THREE.MeshStandardMaterial({
          color: 0xd4d8e0,
          metalness: 0.92,
          roughness: 0.22,
        });
        const darkMetalMat = new THREE.MeshStandardMaterial({
          color: 0x161922,
          metalness: 0.82,
          roughness: 0.34,
        });
        const strapMat = new THREE.MeshStandardMaterial({
          color: 0x141720,
          metalness: 0.14,
          roughness: 0.58,
        });
        const goldMat = new THREE.MeshStandardMaterial({
          color: 0xe7c167,
          metalness: 0.95,
          roughness: 0.2,
        });
        const vermilionMat = new THREE.MeshStandardMaterial({
          color: 0xff3b30,
          emissive: 0xff2a1f,
          emissiveIntensity: 0.55,
          roughness: 0.25,
        });
        const mintGlowMat = new THREE.MeshStandardMaterial({
          color: 0x10b981,
          emissive: 0x10b981,
          emissiveIntensity: 1.5,
          roughness: 0.2,
        });

        // Live OLED Screen Texture
        const oledCanvas = document.createElement('canvas');
        oledCanvas.width = 256; oledCanvas.height = 512;
        const octx = oledCanvas.getContext('2d');
        const oledTex = new THREE.CanvasTexture(oledCanvas);
        oledTex.anisotropy = 4;

        let oledPhase = 0;
        let pulseBoost = 0;
        function drawOled(t) {
          octx.fillStyle = '#05070C';
          octx.fillRect(0, 0, 256, 512);

          // Subtle grid
          octx.strokeStyle = 'rgba(255,255,255,0.05)';
          octx.lineWidth = 1;
          for (let y = 32; y < 512; y += 32) {
            octx.beginPath(); octx.moveTo(0, y); octx.lineTo(256, y); octx.stroke();
          }

          // Top brand
          octx.fillStyle = '#FFFFFF';
          octx.font = '700 28px "Space Grotesk", sans-serif';
          octx.fillText('ischa', 24, 54);
          octx.fillStyle = '#FF3B30';
          octx.beginPath(); octx.arc(112, 36, 5.5, 0, Math.PI * 2); octx.fill();

          // Status badge
          octx.fillStyle = 'rgba(16,185,129,0.18)';
          octx.fillRect(24, 74, 208, 30);
          octx.fillStyle = '#10B981';
          octx.font = '600 13px "JetBrains Mono", monospace';
          octx.fillText('LEAD I • SQI 100% PASS', 34, 94);

          // BPM Readout
          const bpm = Math.round(72 + Math.sin(t * 0.9) * 2 + pulseBoost * 14);
          octx.fillStyle = '#FFFFFF';
          octx.font = '700 84px "Space Grotesk", sans-serif';
          octx.fillText(String(bpm), 24, 205);
          octx.fillStyle = 'rgba(255,255,255,0.45)';
          octx.font = '600 18px "JetBrains Mono", monospace';
          octx.fillText('BPM', 142, 200);

          // Live ECG trace
          octx.strokeStyle = pulseBoost > 0.25 ? '#FF3B30' : '#10B981';
          octx.lineWidth = 3.2;
          octx.beginPath();
          for (let x = 0; x <= 216; x += 2) {
            const p = ((x / 216) * 2.2 + t * 0.9) % 1;
            let y = 0;
            if (p > 0.15 && p < 0.25) y = -10 * Math.sin(((p - 0.15) / 0.1) * Math.PI);
            else if (p >= 0.32 && p < 0.35) y = 14;
            else if (p >= 0.35 && p < 0.40) y = -68 * Math.sin(((p - 0.35) / 0.05) * Math.PI);
            else if (p >= 0.40 && p < 0.44) y = 20;
            else if (p >= 0.52 && p < 0.68) y = -16 * Math.sin(((p - 0.52) / 0.16) * Math.PI);
            const px = 20 + x;
            const py = 316 + y;
            if (x === 0) octx.moveTo(px, py); else octx.lineTo(px, py);
          }
          octx.stroke();

          // Bottom telemetry
          octx.fillStyle = 'rgba(255,255,255,0.45)';
          octx.font = '500 13px "JetBrains Mono", monospace';
          octx.fillText('ESP32-S3 • OFFLINE', 24, 434);
          octx.fillStyle = '#FF3B30';
          octx.fillText('10.33 ms INT8', 24, 462);

          oledTex.needsUpdate = true;
        }
        drawOled(0);

        // Zero-Twist Continuous Sculpted Elliptical Bracelet Geometry
        function buildLoftedBracelet() {
          const segs = 128;
          const profileSegs = 20;
          const rx = 1.62;
          const ry = 1.24;
          const positions = [];
          const indices = [];

          for (let i = 0; i <= segs; i++) {
            const u = (i / segs) * Math.PI * 2;
            const cx = Math.cos(u) * rx;
            const cy = Math.sin(u) * ry;
            // Tangent in XY plane (Z is width across wrist)
            const tx = -Math.sin(u) * rx;
            const ty = Math.cos(u) * ry;
            const tLen = Math.hypot(tx, ty) || 1;
            const nx = ty / tLen;
            const ny = -tx / tLen;

            // Taper slightly toward clasp at bottom (u ~ 1.5*PI)
            const topness = Math.max(0, Math.sin(u));
            const halfW = 0.54 + 0.12 * topness;
            const halfT = 0.095 + 0.03 * topness;

            for (let j = 0; j <= profileSegs; j++) {
              const v = (j / profileSegs) * Math.PI * 2;
              // Superellipse cross-section for rounded-chamfer strap
              const cv = Math.cos(v), sv = Math.sin(v);
              const px = Math.sign(cv) * Math.pow(Math.abs(cv), 0.55) * halfT;
              const pz = Math.sign(sv) * Math.pow(Math.abs(sv), 0.45) * halfW;

              positions.push(cx + nx * px, cy + ny * px, pz);
            }
          }

          const ring = profileSegs + 1;
          for (let i = 0; i < segs; i++) {
            for (let j = 0; j < profileSegs; j++) {
              const a = i * ring + j;
              const b = (i + 1) * ring + j;
              const c = (i + 1) * ring + (j + 1);
              const d = i * ring + (j + 1);
              indices.push(a, b, d, b, c, d);
            }
          }

          const geo = new THREE.BufferGeometry();
          geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
          geo.setIndex(indices);
          geo.computeVertexNormals();
          return geo;
        }

        // Assemble Bracelet Centered on Origin (Top Pod faces +Z, Rear V2 faces -Z)
        const bandBody = new THREE.Group();
        rootGroup.add(bandBody);

        // Strap rotated so pod sits at +Z front
        const strapGroup = new THREE.Group();
        const strapMesh = new THREE.Mesh(buildLoftedBracelet(), strapMat);
        strapMesh.rotation.y = Math.PI / 2;
        strapMesh.rotation.x = Math.PI / 2;
        strapGroup.add(strapMesh);

        // Clasp at -Z
        const clasp = new THREE.Mesh(new THREE.BoxGeometry(0.92, 0.34, 0.22), steelMat);
        clasp.position.set(0, 0, -1.24);
        strapGroup.add(clasp);
        const claspLine = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.04, 0.24), vermilionMat);
        claspLine.position.set(0, 0, -1.24);
        strapGroup.add(claspLine);
        bandBody.add(strapGroup);

        // Front Hardware Pod (+Z) — Explodable Layers for X-Ray Mode
        const podBaseZ = 1.24;

        // 1. Mid Chassis & Lugs
        const chassisGroup = new THREE.Group();
        chassisGroup.position.set(0, 0, podBaseZ);
        const chassis = new THREE.Mesh(new THREE.BoxGeometry(1.16, 2.32, 0.34), darkMetalMat);
        chassisGroup.add(chassis);
        // Side Dry Electrode Button
        const sideBtn = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.62, 0.14), steelMat);
        sideBtn.position.set(0.6, 0.22, 0);
        chassisGroup.add(sideBtn);
        const sideAccent = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.16, 0.06), vermilionMat);
        sideAccent.position.set(0.61, 0.22, 0.03);
        chassisGroup.add(sideAccent);
        bandBody.add(chassisGroup);

        // 2. Front Brushed 316L Bezel + OLED + Sapphire Glass
        const frontGroup = new THREE.Group();
        frontGroup.position.set(0, 0, podBaseZ + 0.16);
        const bezel = new THREE.Mesh(new THREE.BoxGeometry(1.22, 2.38, 0.14), steelMat);
        frontGroup.add(bezel);
        const screenMesh = new THREE.Mesh(
          new THREE.PlaneGeometry(0.96, 2.02),
          new THREE.MeshBasicMaterial({ map: oledTex })
        );
        screenMesh.position.z = 0.075;
        frontGroup.add(screenMesh);
        const glassMesh = new THREE.Mesh(
          new THREE.PlaneGeometry(1.04, 2.12),
          new THREE.MeshPhysicalMaterial({
            color: 0xffffff,
            transparent: true,
            opacity: 0.18,
            roughness: 0.05,
            metalness: 0.1,
            clearcoat: 1.0,
          })
        );
        glassMesh.position.z = 0.085;
        frontGroup.add(glassMesh);
        bandBody.add(frontGroup);

        // 3. Explodable Internal ESP32-S3 PCB Core
        const pcbGroup = new THREE.Group();
        pcbGroup.position.set(0, 0, podBaseZ);
        const pcbBoard = new THREE.Mesh(
          new THREE.BoxGeometry(0.96, 1.96, 0.07),
          new THREE.MeshStandardMaterial({ color: 0x0d2b22, metalness: 0.4, roughness: 0.5 })
        );
        pcbGroup.add(pcbBoard);
        const rfShield = new THREE.Mesh(new THREE.BoxGeometry(0.66, 0.72, 0.12), steelMat);
        rfShield.position.set(0, 0.34, 0.04);
        pcbGroup.add(rfShield);
        const battery = new THREE.Mesh(new THREE.BoxGeometry(0.76, 0.82, 0.11), darkMetalMat);
        battery.position.set(0, -0.52, 0.02);
        pcbGroup.add(battery);
        // Gold copper trace accents
        for (let i = -2; i <= 2; i++) {
          const pin = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.24, 0.09), goldMat);
          pin.position.set(i * 0.12, -0.04, 0.04);
          pcbGroup.add(pin);
        }
        bandBody.add(pcbGroup);

        // 4. Rear Underside V2 Chest Electrode + Pulsing MAX30102 PPG Sensor (-Z of Pod)
        const rearGroup = new THREE.Group();
        rearGroup.position.set(0, 0, podBaseZ - 0.17);
        const v2Ring = new THREE.Mesh(new THREE.TorusGeometry(0.42, 0.085, 16, 48), steelMat);
        rearGroup.add(v2Ring);
        const ppgLens = new THREE.Mesh(new THREE.CircleGeometry(0.32, 32), darkMetalMat);
        ppgLens.rotation.y = Math.PI;
        ppgLens.position.z = -0.02;
        rearGroup.add(ppgLens);
        const ppgLed1 = new THREE.Mesh(new THREE.CircleGeometry(0.065, 16), mintGlowMat);
        ppgLed1.rotation.y = Math.PI;
        ppgLed1.position.set(0, 0.11, -0.035);
        rearGroup.add(ppgLed1);
        const ppgLed2 = new THREE.Mesh(new THREE.CircleGeometry(0.065, 16), vermilionMat);
        ppgLed2.rotation.y = Math.PI;
        ppgLed2.position.set(0, -0.11, -0.035);
        rearGroup.add(ppgLed2);
        // 3 Gold Pogo Pins
        for (let i = -1; i <= 1; i++) {
          const pogo = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.04, 0.06, 12), goldMat);
          pogo.rotation.x = Math.PI / 2;
          pogo.position.set(i * 0.14, -0.76, -0.02);
          rearGroup.add(pogo);
        }
        bandBody.add(rearGroup);

        // Interaction & Choreography State
        let mode = 'wrist'; // 'wrist' | 'v2' | 'xray'
        let riseProgress = 0;
        let rising = false;
        triggerHeroRise = function () { rising = true; };

        let dragging = false;
        let lastX = 0, lastY = 0;
        let userRotY = 0, userRotX = 0;

        canvas.addEventListener('pointerdown', (e) => {
          dragging = true;
          lastX = e.clientX; lastY = e.clientY;
        });
        window.addEventListener('pointermove', (e) => {
          if (!dragging) return;
          const dx = e.clientX - lastX;
          const dy = e.clientY - lastY;
          lastX = e.clientX; lastY = e.clientY;
          userRotY += dx * 0.0085;
          userRotX = clamp(userRotX + dy * 0.006, -0.75, 0.75);
        }, { passive: true });
        window.addEventListener('pointerup', () => { dragging = false; });

        const dockBtns = Array.from(document.querySelectorAll('#hero-dock [data-mode]'));
        function setMode(next) {
          mode = next;
          userRotY = 0; userRotX = 0;
          dockBtns.forEach((b) => {
            b.classList.toggle('is-active', b.dataset.mode === next);
          });
        }
        dockBtns.forEach((b) => b.addEventListener('click', () => setMode(b.dataset.mode)));

        const pulseBtn = document.getElementById('btn-hero-pulse');
        if (pulseBtn) {
          pulseBtn.addEventListener('click', () => {
            pulseBoost = 1;
            triggerHeroShockwave();
          });
        }
        const b4V2 = document.getElementById('b4-mode-v2');
        const b4Xray = document.getElementById('b4-mode-xray');
        const b4Reset = document.getElementById('b4-mode-reset');
        if (b4V2) b4V2.addEventListener('click', () => setMode('v2'));
        if (b4Xray) b4Xray.addEventListener('click', () => setMode('xray'));
        if (b4Reset) b4Reset.addEventListener('click', () => setMode('wrist'));

        const beatPanels = Array.from(document.querySelectorAll('#hero-runway .beat-panel'));
        const depthStage = document.getElementById('hero-depth-stage');

        function resize() {
          const w = canvas.clientWidth || window.innerWidth;
          const h = canvas.clientHeight || window.innerHeight;
          renderer.setSize(w, h, false);
          camera.aspect = w / Math.max(1, h);
          camera.updateProjectionMatrix();
        }
        resize();
        window.addEventListener('resize', resize, { passive: true });

        let prev = performance.now();
        let oledAcc = 0;
        let curX = 1.6, curY = -3.8, curScale = 0.72, curRotY = -0.5, curRotX = 0.16, curRotZ = -0.35;
        let explode = 0;

        function animate(now) {
          requestAnimationFrame(animate);
          const dt = Math.min(0.05, (now - prev) / 1000);
          prev = now;
          if (!visible) return;

          if (rising && riseProgress < 1) riseProgress = Math.min(1, riseProgress + dt * 1.15);
          pulseBoost = Math.max(0, pulseBoost - dt * 1.4);

          oledAcc += dt;
          if (oledAcc > 0.08) {
            oledAcc = 0;
            oledPhase += 0.08;
            drawOled(oledPhase);
          }

          // Compute scroll progress through 380vh runway
          const rect = hero.getBoundingClientRect();
          const maxScroll = Math.max(1, hero.offsetHeight - window.innerHeight);
          const sp = clamp(-rect.top / maxScroll, 0, 1);

          let beat = 0;
          if (sp > 0.76) beat = 3;
          else if (sp > 0.48) beat = 2;
          else if (sp > 0.22) beat = 1;

          beatPanels.forEach((p, idx) => p.classList.toggle('active', idx === beat));
          if (depthStage) depthStage.style.opacity = beat === 0 ? '1' : '0.18';

          const isMobile = window.innerWidth < 1024;
          const rtlSign = document.documentElement.dir === 'rtl' ? -1 : 1;

          let tx = isMobile ? 0 : 1.55 * rtlSign;
          let ty = isMobile ? -0.35 : 0.05;
          let ts = isMobile ? 0.62 : 0.74;
          let tRotY = -0.52 * rtlSign;
          let tRotX = 0.18;
          let tRotZ = -0.36 * rtlSign;
          let tExplode = 0;

          if (beat === 1) {
            tx = isMobile ? 0 : 1.35 * rtlSign;
            ts = isMobile ? 0.68 : 0.84;
            tRotY = -0.18 * rtlSign;
            tRotX = 0.08;
            tRotZ = -0.12 * rtlSign;
          } else if (beat === 2) {
            tx = isMobile ? 0 : -1.45 * rtlSign;
            ts = isMobile ? 0.66 : 0.80;
            tRotY = Math.PI + 0.26 * rtlSign;
            tRotX = -0.12;
            tRotZ = 0.18 * rtlSign;
          } else if (beat === 3) {
            tx = 0;
            ty = 0.32;
            ts = isMobile ? 0.65 : 0.78;
            tRotY = Math.sin(now * 0.0005) * 0.45;
            tRotX = 0.14;
            tRotZ = -0.16;
          }

          // Instant Dock Mode overrides (active on Beat 0 and Beat 3)
          if (beat === 0 || beat === 3) {
            if (mode === 'v2') {
              tRotY = Math.PI + 0.32;
              tRotX = -0.12;
            } else if (mode === 'xray') {
              tRotY = -0.68;
              tRotX = 0.22;
              tExplode = 1;
            }
          }

          const easeRise = 1 - Math.pow(1 - riseProgress, 3);
          const targetY = lerp(-4.2, ty + Math.sin(now * 0.0016) * 0.08, easeRise);

          const k = 1 - Math.exp(-6.5 * dt);
          curX = lerp(curX, tx, k);
          curY = lerp(curY, targetY, k);
          curScale = lerp(curScale, ts, k);
          curRotY = lerp(curRotY, tRotY + userRotY, k);
          curRotX = lerp(curRotX, tRotX + userRotX, k);
          curRotZ = lerp(curRotZ, tRotZ, k);
          explode = lerp(explode, tExplode, k);

          rootGroup.position.set(curX, curY, 0);
          rootGroup.scale.setScalar(curScale);
          rootGroup.rotation.set(curRotX, curRotY, curRotZ);

          // Exploded ESP32-S3 Interior Offsets
          frontGroup.position.z = podBaseZ + 0.16 + explode * 0.85;
          pcbGroup.position.z = podBaseZ + explode * 0.35;
          rearGroup.position.z = podBaseZ - 0.17 - explode * 0.65;
          strapMat.transparent = explode > 0.05;
          strapMat.opacity = 1 - explode * 0.62;
          mintGlowMat.emissiveIntensity = 1.2 + 0.9 * Math.abs(Math.sin(now * 0.004)) + pulseBoost * 1.4;

          renderer.render(scene, camera);
        }
        requestAnimationFrame(animate);
      }

      /* =========================================================
         4. ACT 2: TIME IS MUSCLE (360VH CORONARY OCCLUSION STAGE)
      ========================================================== */
      function initTimeIsMuscle() {
        const sec = document.getElementById('time-is-muscle');
        const clockEl = document.getElementById('tim-clock');
        const pctEl = document.getElementById('tim-ring-pct');
        const stageEl = document.getElementById('tim-stage-badge');
        const stMvEl = document.getElementById('tim-st-mv');
        const caliperEl = document.getElementById('tim-ecg-caliper');
        const terrEl = document.getElementById('tim-terr-val');
        const alertEl = document.getElementById('tim-alert-val');
        const progFill = document.getElementById('tim-prog-fill');
        const viabWrap = document.getElementById('tim-viab-bars');
        const ecgCanvas = document.getElementById('tim-ecg-canvas');
        const beats = Array.from(document.querySelectorAll('#time-is-muscle .tim-beat'));
        const railBtns = Array.from(document.querySelectorAll('#time-is-muscle .tim-rail-btn'));
        if (!sec || !ecgCanvas) return;

        // Build 32 viability spectrum segments
        const segs = [];
        if (viabWrap) {
          viabWrap.innerHTML = '';
          for (let i = 0; i < 32; i++) {
            const d = document.createElement('div');
            d.className = 'viab-seg bg-mint';
            viabWrap.appendChild(d);
            segs.push(d);
          }
        }

        // Jump buttons
        railBtns.forEach((btn) => {
          btn.addEventListener('click', () => {
            const p = parseFloat(btn.dataset.timJump || '0');
            const top = sec.getBoundingClientRect().top + window.scrollY;
            const maxS = Math.max(1, sec.offsetHeight - window.innerHeight);
            window.scrollTo({ top: top + p * maxS, behavior: 'smooth' });
          });
        });

        // Interactive Cardiac Territory Radar Toggle
        let unlocked3Lead = false;
        const radarBtn = document.getElementById('tim-radar-toggle');
        const radarStatus = document.getElementById('tim-radar-status');
        const radarV2 = document.getElementById('radar-v2');
        const radarL2 = document.getElementById('radar-l2');
        const radarV2Lbl = document.getElementById('radar-v2-lbl');
        const radarL2Lbl = document.getElementById('radar-l2-lbl');

        if (radarBtn) {
          radarBtn.addEventListener('click', () => {
            unlocked3Lead = !unlocked3Lead;
            if (unlocked3Lead) {
              radarBtn.textContent = '3-LEAD COVERAGE ACTIVE ✓';
              if (radarStatus) radarStatus.textContent = 'LEADS I + II + V2 LOCKED (98.39% AUROC)';
              [radarV2, radarL2].forEach((p) => {
                if (!p) return;
                p.setAttribute('fill', 'rgba(16,185,129,0.24)');
                p.setAttribute('stroke', '#10B981');
                p.removeAttribute('stroke-dasharray');
              });
              if (radarV2Lbl) { radarV2Lbl.textContent = 'V2 LOCKED'; radarV2Lbl.setAttribute('fill', '#10B981'); }
              if (radarL2Lbl) { radarL2Lbl.textContent = 'II LOCKED'; radarL2Lbl.setAttribute('fill', '#10B981'); }
            } else {
              radarBtn.textContent = 'UNLOCK ISCHA 3-LEAD COVERAGE →';
              if (radarStatus) radarStatus.textContent = 'LEAD I ONLY (BLIND TO V2 / II)';
              [radarV2, radarL2].forEach((p) => {
                if (!p) return;
                p.setAttribute('fill', 'rgba(255,59,48,0.06)');
                p.setAttribute('stroke', 'rgba(255,59,48,0.35)');
                p.setAttribute('stroke-dasharray', '4 4');
              });
              if (radarV2Lbl) { radarV2Lbl.textContent = 'V2 BLIND'; radarV2Lbl.setAttribute('fill', 'rgba(255,59,48,0.75)'); }
              if (radarL2Lbl) { radarL2Lbl.textContent = 'II BLIND'; radarL2Lbl.setAttribute('fill', 'rgba(255,59,48,0.75)'); }
            }
          });
        }

        let visible = false;
        const io = new IntersectionObserver((entries) => { visible = entries[0].isIntersecting; }, { threshold: 0.01 });
        io.observe(sec);

        const ctx = ecgCanvas.getContext('2d');
        function resize() {
          const dpr = Math.min(2, window.devicePixelRatio || 1);
          ecgCanvas.width = Math.max(1, Math.round(ecgCanvas.clientWidth * dpr));
          ecgCanvas.height = Math.max(1, Math.round(ecgCanvas.clientHeight * dpr));
        }
        resize();
        window.addEventListener('resize', resize, { passive: true });

        let progress = 0;
        function updateMetrics() {
          const r = sec.getBoundingClientRect();
          const maxS = Math.max(1, sec.offsetHeight - window.innerHeight);
          progress = clamp(-r.top / maxS, 0, 1);

          const totalSecs = Math.round(progress * 3600);
          const mins = Math.floor(totalSecs / 60);
          const secs = totalSecs % 60;
          if (clockEl) clockEl.textContent = `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;

          const viable = Math.round(lerp(100, 32, Math.pow(progress, 1.15)));
          const stMv = +(progress * 0.42).toFixed(2);
          if (pctEl) {
            pctEl.textContent = `${viable}%`;
            pctEl.className = `${viable < 65 ? 'text-vermilion' : viable < 85 ? 'text-amber-400' : 'text-mint'} font-bold text-lg block leading-tight`;
          }
          if (stMvEl) {
            stMvEl.textContent = `ΔST +${stMv.toFixed(2)} mV`;
            stMvEl.className = `${stMv >= 0.15 ? 'text-vermilion' : 'text-mint'} font-semibold`;
          }
          if (stageEl) {
            stageEl.textContent = mins < 18 ? 'REVERSIBLE' : mins < 36 ? 'NECROSIS ONSET' : 'ACUTE STEMI';
            stageEl.className = `${mins >= 18 ? 'text-vermilion' : 'text-mint'} font-semibold`;
          }
          if (caliperEl) {
            caliperEl.textContent = stMv >= 0.15
              ? `ΔST: +${stMv.toFixed(2)} mV • ACUTE ELEVATION`
              : `ΔST: +${stMv.toFixed(2)} mV • ISOELECTRIC`;
            caliperEl.style.color = stMv >= 0.15 ? '#FF3B30' : '#10B981';
          }
          if (terrEl) terrEl.textContent = unlocked3Lead ? 'LEAD I + II + V2' : (mins >= 20 ? 'ANTERIOR V2' : 'LEAD I');
          if (alertEl) alertEl.textContent = mins >= 20 ? 'ESCALATE TO V2 CHEST' : 'STANDBY';
          if (progFill) progFill.style.height = `${clamp(8 + progress * 92, 8, 100)}%`;

          const litCount = Math.round((viable / 100) * segs.length);
          segs.forEach((s, i) => {
            if (i < litCount) {
              s.style.backgroundColor = viable < 65 ? '#FF3B30' : viable < 85 ? '#F59E0B' : '#10B981';
              s.style.opacity = '1';
            } else {
              s.style.backgroundColor = 'rgba(255,255,255,0.12)';
              s.style.opacity = '0.45';
            }
          });

          const activeIdx = progress < 0.25 ? 0 : progress < 0.52 ? 1 : progress < 0.78 ? 2 : 3;
          beats.forEach((b, i) => b.classList.toggle('active', i === activeIdx));
          railBtns.forEach((btn, i) => {
            btn.classList.toggle('is-current', i === activeIdx);
            btn.classList.toggle('is-passed', i < activeIdx);
          });
        }

        window.addEventListener('scroll', updateMetrics, { passive: true });
        updateMetrics();

        function drawEcg(now) {
          requestAnimationFrame(drawEcg);
          if (!visible || !ctx) return;
          const w = ecgCanvas.width, h = ecgCanvas.height;
          const dpr = Math.min(2, window.devicePixelRatio || 1);
          ctx.clearRect(0, 0, w, h);

          // Fine ECG paper grid
          ctx.strokeStyle = 'rgba(255,255,255,0.04)';
          ctx.lineWidth = 1;
          const step = 22 * dpr;
          for (let x = 0; x < w; x += step) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
          for (let y = 0; y < h; y += step) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }

          const base = h * 0.62;
          const stLift = progress * 46 * dpr;
          const tShift = now * 0.00055;
          const isStemi = progress > 0.28;
          const traceCol = isStemi ? '#FF3B30' : '#10B981';

          // Isoelectric reference line
          ctx.strokeStyle = 'rgba(255,255,255,0.12)';
          ctx.setLineDash([4 * dpr, 6 * dpr]);
          ctx.beginPath(); ctx.moveTo(0, base); ctx.lineTo(w, base); ctx.stroke();
          ctx.setLineDash([]);

          // Live morphing trace
          ctx.strokeStyle = traceCol;
          ctx.lineWidth = 2.4 * dpr;
          ctx.shadowColor = traceCol;
          ctx.shadowBlur = 12 * dpr;
          ctx.beginPath();
          const cycles = 4.6;
          for (let x = 0; x <= w; x += 2 * dpr) {
            const p = ((x / w) * cycles + tShift) % 1;
            let y = 0;
            if (p > 0.12 && p < 0.22) y = -9 * dpr * Math.sin(((p - 0.12) / 0.10) * Math.PI);
            else if (p >= 0.28 && p < 0.31) y = 12 * dpr;
            else if (p >= 0.31 && p < 0.36) y = -68 * dpr * Math.sin(((p - 0.31) / 0.05) * Math.PI);
            else if (p >= 0.36 && p < 0.40) y = lerp(18 * dpr, -stLift, clamp(progress * 1.4, 0, 1));
            else if (p >= 0.40 && p < 0.64) {
              const u = (p - 0.40) / 0.24;
              const tWave = -20 * dpr * Math.sin(u * Math.PI);
              y = tWave - stLift * Math.sin(Math.pow(u, 0.7) * Math.PI);
            }
            const py = base + y;
            if (x === 0) ctx.moveTo(x, py); else ctx.lineTo(x, py);
          }
          ctx.stroke();
          ctx.shadowBlur = 0;
        }
        requestAnimationFrame(drawEcg);
      }

      /* =========================================================
         5. SECTION 2: CHOREOGRAPHED 3D OPENING FOLDERS
      ========================================================== */
      function initFolders() {
        const wraps = Array.from(document.querySelectorAll('.folder-wrap'));
        const brief = document.getElementById('folder-brief');
        const briefBar = document.getElementById('folder-brief-bar');
        const briefBadge = document.getElementById('folder-brief-badge');
        const briefText = document.getElementById('folder-brief-text');
        const briefChips = document.getElementById('folder-brief-chips');
        const briefBody = document.getElementById('folder-brief-body');
        if (!wraps.length) return;

        const dossiers = [
          {
            badge: 'DOSSIER 01 // THE GOLDEN HOUR',
            bar: '#FF3B30',
            text: '9.5 million people die annually from Ischemic Heart Disease. Half of all AMI deaths occur before reaching a hospital, with irreversible necrosis starting at minute 20.',
            chips: ['WHO 9.5M / yr', '20-min Necrosis', '+7.5% / 30m'],
          },
          {
            badge: 'DOSSIER 02 // SINGLE-LEAD SMARTWATCH GAP',
            bar: '#FF3B30',
            text: 'Commercial smartwatches ($299–$799) only capture Lead I on the wrist for AFib, leaving anterior (V2) and inferior (Lead II) myocardial territories 29–36% blind.',
            chips: ['Lead I Only', '29–36% Missed', 'Phone Dependent'],
          },
          {
            badge: 'DOSSIER 03 // EMERGENCY ROOM BOTTLENECK',
            bar: '#0B0F17',
            text: 'First-contact hospital ECG catches 55–75% of dynamic AMIs visually; serial troponin assays take 1–3 hours. Early personal baseline drift before ER arrival saves myocardium.',
            chips: ['1–3 Hr Troponin', 'Baseline Drift', 'Pre-ER Triage'],
          },
          {
            badge: 'DOSSIER 04 // ISCHA OFFLINE EDGE-AI',
            bar: '#10B981',
            text: 'ischa achieves 98.39% AUROC on PTB-XL Fold 10 and 93.48% sensitivity on external PTBDB using a 589 KB INT8 model running locally in 10.33 ms on ESP32-S3.',
            chips: ['98.39% AUROC', '10.33 ms INT8', '$45–$65 Target'],
          },
        ];

        function showBrief(idx) {
          const d = dossiers[idx];
          if (!d || !briefBody) return;
          briefBody.classList.add('is-swapping');
          if (brief) brief.classList.add('is-pop');
          setTimeout(() => {
            if (briefBar) briefBar.style.backgroundColor = d.bar;
            if (briefBadge) { briefBadge.textContent = d.badge; briefBadge.style.color = d.bar; }
            if (briefText) briefText.textContent = d.text;
            if (briefChips) {
              briefChips.innerHTML = d.chips.map((c) => `<span class="px-3 py-1 rounded-full bg-ink/5 text-ink/75">${c}</span>`).join('');
            }
            briefBody.classList.remove('is-swapping');
          }, 150);
          setTimeout(() => { if (brief) brief.classList.remove('is-pop'); }, 520);
        }

        const states = wraps.map((wrap, idx) => {
          const front = wrap.querySelector('.folder-front');
          const cards = Array.from(wrap.querySelectorAll('.folder-card'));
          const st = {
            wrap, front, cards,
            hovered: false,
            locked: false,
            open: 0,
            cardOpen: [0, 0, 0],
            cardHover: [false, false, false],
          };

          wrap.addEventListener('pointerenter', () => {
            st.hovered = true;
            wrap.classList.add('is-peeking');
            showBrief(idx);
          });
          wrap.addEventListener('pointerleave', () => {
            st.hovered = false;
            wrap.classList.remove('is-peeking');
            st.cardHover = [false, false, false];
            cards.forEach((c) => c.classList.remove('is-card-hover'));
          });
          wrap.addEventListener('click', () => {
            const next = !st.locked;
            states.forEach((o) => { o.locked = false; o.wrap.classList.remove('is-open'); });
            st.locked = next;
            wrap.classList.toggle('is-open', next);
            showBrief(idx);
          });

          cards.forEach((card, ci) => {
            card.addEventListener('pointerenter', () => {
              st.cardHover[ci] = true;
              card.classList.add('is-card-hover');
            });
            card.addEventListener('pointerleave', () => {
              st.cardHover[ci] = false;
              card.classList.remove('is-card-hover');
            });
          });
          return st;
        });

        let visible = false;
        const sec = document.getElementById('clinical-case');
        const io = new IntersectionObserver((entries) => { visible = entries[0].isIntersecting; }, { threshold: 0.01 });
        if (sec) io.observe(sec);

        let prev = performance.now();
        function tick(now) {
          requestAnimationFrame(tick);
          const dt = Math.min(0.05, (now - prev) / 1000);
          prev = now;
          if (!visible) return;

          for (const st of states) {
            const target = st.locked ? 1 : (st.hovered ? 0.62 : 0);
            st.open = lerp(st.open, target, 1 - Math.exp(-8 * dt));
            if (st.front) {
              const tilt = -st.open * 24;
              const ty = st.open * 8;
              st.front.style.transform = `translateY(${ty.toFixed(2)}px) rotateX(${tilt.toFixed(2)}deg)`;
              st.front.style.setProperty('--sheen', (st.open * 0.85).toFixed(2));
            }
            const fanOffsets = [
              { y: -88, x: -10, r: -4.2 },
              { y: -56, x: 0, r: 0.6 },
              { y: -24, x: 10, r: 4.0 },
            ];
            st.cards.forEach((c, ci) => {
              const lag = 6.5 - ci * 1.1;
              st.cardOpen[ci] = lerp(st.cardOpen[ci], st.open, 1 - Math.exp(-lag * dt));
              const f = st.cardOpen[ci];
              const hoverLift = st.cardHover[ci] ? -12 : 0;
              const y = fanOffsets[ci].y * f + hoverLift;
              const x = fanOffsets[ci].x * f;
              const r = fanOffsets[ci].r * f;
              c.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0) rotate(${r.toFixed(2)}deg)`;
              c.style.opacity = (0.45 + 0.55 * clamp(f * 1.6, 0, 1)).toFixed(2);
            });
          }
        }
        requestAnimationFrame(tick);
      }

      /* =========================================================
         6. SECTION 3: VISCOUS LIQUID CURSOR X-RAY REVEAL
      ========================================================== */
      function initLiquidReveal() {
        const sec = document.getElementById('liquid-xray');
        const canvas = document.getElementById('liquid-canvas');
        const btn = document.getElementById('btn-xray-toggle');
        if (!sec || !canvas) return;

        const ctx = canvas.getContext('2d');
        let visible = false;
        let fullReveal = false;
        const io = new IntersectionObserver((entries) => { visible = entries[0].isIntersecting; }, { threshold: 0.01 });
        io.observe(sec);

        if (btn) {
          btn.addEventListener('click', () => {
            fullReveal = !fullReveal;
            btn.textContent = fullReveal ? 'Restore Frosted Glass' : 'Toggle Full X-Ray Reveal';
          });
        }

        const blobs = [];
        let pointerActive = false;
        let px = 0, py = 0;

        function resize() {
          const dpr = Math.min(1.5, window.devicePixelRatio || 1);
          canvas.width = Math.max(1, Math.round(canvas.clientWidth * dpr));
          canvas.height = Math.max(1, Math.round(canvas.clientHeight * dpr));
        }
        resize();
        window.addEventListener('resize', resize, { passive: true });

        canvas.addEventListener('pointermove', (e) => {
          const r = canvas.getBoundingClientRect();
          const dpr = canvas.width / Math.max(1, r.width);
          px = (e.clientX - r.left) * dpr;
          py = (e.clientY - r.top) * dpr;
          pointerActive = true;
          blobs.push({ x: px, y: py, r: 76 * dpr, life: 1 });
          if (blobs.length > 36) blobs.shift();
        }, { passive: true });
        canvas.addEventListener('pointerleave', () => { pointerActive = false; });

        function render(now) {
          requestAnimationFrame(render);
          if (!visible || !ctx) return;
          const w = canvas.width, h = canvas.height;
          const dpr = w / Math.max(1, canvas.clientWidth);
          ctx.clearRect(0, 0, w, h);
          if (fullReveal) return;

          // Frosted dark glass surface
          ctx.fillStyle = '#0D1018';
          ctx.fillRect(0, 0, w, h);

          // Subtle architectural prompt on frosted layer
          ctx.fillStyle = 'rgba(255,255,255,0.06)';
          ctx.font = `700 ${Math.round(54 * dpr)}px "Space Grotesk", sans-serif`;
          ctx.textAlign = 'center';
          ctx.fillText('WIPE THE GLASS TO REVEAL 3-LEAD TRUTH', w / 2, h / 2 - 12 * dpr);
          ctx.fillStyle = 'rgba(255,59,48,0.75)';
          ctx.font = `600 ${Math.round(13 * dpr)}px "JetBrains Mono", monospace`;
          ctx.fillText('SINGLE-LEAD WRIST WATCHES MISS ~29–36% OF HEART ATTACKS', w / 2, h / 2 + 28 * dpr);
          ctx.textAlign = 'left';

          // Autonomous gliding figure-8 droplet when pointer idle
          const t = now * 0.0012;
          if (!pointerActive) {
            const ax = w * 0.5 + Math.sin(t) * w * 0.28;
            const ay = h * 0.5 + Math.sin(t * 2) * h * 0.22;
            blobs.push({ x: ax, y: ay, r: 82 * dpr, life: 1 });
            if (blobs.length > 26) blobs.shift();
          }

          // Punch liquid metaball trail
          ctx.save();
          ctx.globalCompositeOperation = 'destination-out';
          for (let i = blobs.length - 1; i >= 0; i--) {
            const b = blobs[i];
            b.life -= 0.012;
            if (b.life <= 0) { blobs.splice(i, 1); continue; }
            const rad = b.r * (0.45 + 0.55 * b.life);
            const g = ctx.createRadialGradient(b.x, b.y, rad * 0.2, b.x, b.y, rad);
            g.addColorStop(0, 'rgba(0,0,0,1)');
            g.addColorStop(0.72, 'rgba(0,0,0,0.92)');
            g.addColorStop(1, 'rgba(0,0,0,0)');
            ctx.fillStyle = g;
            ctx.beginPath();
            ctx.arc(b.x, b.y, rad, 0, Math.PI * 2);
            ctx.fill();
          }
          ctx.restore();

          // Vermilion meniscus rim on lead droplet
          if (blobs.length) {
            const lead = blobs[blobs.length - 1];
            ctx.strokeStyle = 'rgba(255,59,48,0.65)';
            ctx.lineWidth = 2 * dpr;
            ctx.beginPath();
            ctx.arc(lead.x, lead.y, lead.r * 0.85, 0, Math.PI * 2);
            ctx.stroke();
          }
        }
        requestAnimationFrame(render);
      }

      /* =========================================================
         7. SECTION 4: ARTERIAL PROTOCOL PATH + SWINGING LANYARD
      ========================================================== */
      function initProtocolAndLanyard() {
        const sec = document.getElementById('protocol');
        const stage = document.getElementById('protocol-winding-stage');
        const svg = document.getElementById('protocol-svg');
        const nodesSvg = document.getElementById('protocol-nodes-svg');
        const basePath = document.getElementById('arterial-base');
        const path = document.getElementById('arterial-path');
        const glowPath = document.getElementById('arterial-glow');
        const dot = document.getElementById('arterial-dot');
        const halo = document.getElementById('arterial-halo');
        const cards = Array.from(document.querySelectorAll('#protocol .proto-card'));
        const pills = Array.from(document.querySelectorAll('#protocol .proto-step-pill'));
        const svgNodes = Array.from(document.querySelectorAll('#protocol .proto-svg-node'));
        const rippleRings = Array.from(document.querySelectorAll('#protocol .proto-ripple-ring'));

        if (sec && stage && svg && path && cards.length) {
          let totalLen = 1;
          let nodeStops = [0.14, 0.39, 0.65, 0.89];
          let prevActiveIdx = -1;

          // Convert waypoints into a wide, sweeping C1-smooth Catmull-Rom Cubic Bezier snake
          function catmullRomToBezier(pts) {
            if (pts.length < 2) return '';
            let d = `M ${pts[0].x.toFixed(1)} ${pts[0].y.toFixed(1)}`;
            for (let i = 0; i < pts.length - 1; i++) {
              const p0 = pts[Math.max(0, i - 1)];
              const p1 = pts[i];
              const p2 = pts[i + 1];
              const p3 = pts[Math.min(pts.length - 1, i + 2)];
              const tension = 0.22;
              const cp1x = p1.x + (p2.x - p0.x) * tension;
              const cp1y = p1.y + (p2.y - p0.y) * tension;
              const cp2x = p2.x - (p3.x - p1.x) * tension;
              const cp2y = p2.y - (p3.y - p1.y) * tension;
              d += ` C ${cp1x.toFixed(1)} ${cp1y.toFixed(1)}, ${cp2x.toFixed(1)} ${cp2y.toFixed(1)}, ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`;
            }
            return d;
          }

          function triggerCardSpark(idx) {
            const card = cards[idx];
            const ring = rippleRings[idx];
            if (card) {
              card.classList.remove('is-sparking');
              void card.offsetWidth;
              card.classList.add('is-sparking');
            }
            if (ring) {
              ring.classList.remove('is-burst');
              void ring.getBoundingClientRect();
              ring.classList.add('is-burst');
            }
          }

          function buildWindingPath() {
            const sr = stage.getBoundingClientRect();
            const w = Math.max(1, sr.width);
            const h = Math.max(1, sr.height);
            const vb = `0 0 ${w.toFixed(1)} ${h.toFixed(1)}`;
            svg.setAttribute('viewBox', vb);
            if (nodesSvg) nodesSvg.setAttribute('viewBox', vb);

            const cx = w * 0.5;
            // Wide, dramatic sweeping S-curve weaving smoothly behind the frosted cards & grazing their inner edges
            const cardAnchors = cards.map((card, idx) => {
              const cr = card.getBoundingClientRect();
              const isLeft = card.dataset.side === 'left' || idx % 2 === 0;
              const cy = (cr.top + cr.bottom) * 0.5 - sr.top;
              // Curve apex dives gracefully behind each card (~26% / ~74% of stage width)
              const curveX = isLeft
                ? (cr.left - sr.left) + cr.width * 0.62
                : (cr.left - sr.left) + cr.width * 0.38;
              // Visual contact node sits right on the inner border where the curve enters/kisses the card
              const edgeX = isLeft ? (cr.right - sr.left) : (cr.left - sr.left);
              return { x: curveX, y: cy, edgeX, cy };
            });

            const firstY = cardAnchors[0].y;
            const lastY = cardAnchors[cardAnchors.length - 1].y;
            const pts = [
              { x: cx + w * 0.14, y: Math.max(0, firstY - 190) },
              ...cardAnchors.map((a) => ({ x: a.x, y: a.y })),
              { x: cx - w * 0.14, y: Math.min(h, lastY + 190) },
            ];

            const d = catmullRomToBezier(pts);
            [basePath, glowPath, path].forEach((el) => {
              if (el) el.setAttribute('d', d);
            });

            totalLen = Math.max(1, path.getTotalLength());
            path.style.strokeDasharray = `${totalLen}`;
            if (glowPath) glowPath.style.strokeDasharray = `${totalLen}`;

            // Find exact curve intersection near each card's inner edge to dock the contact node & shockwave ripple
            nodeStops = cardAnchors.map((anchor, idx) => {
              let bestT = (idx + 0.5) / cardAnchors.length;
              let bestPt = { x: anchor.edgeX, y: anchor.cy };
              let bestDist = Infinity;
              const samples = 260;
              for (let k = 0; k <= samples; k++) {
                const t = k / samples;
                const sp = path.getPointAtLength(totalLen * t);
                const dist = Math.hypot(sp.x - anchor.edgeX, (sp.y - anchor.cy) * 1.15);
                if (dist < bestDist) {
                  bestDist = dist;
                  bestT = t;
                  bestPt = sp;
                }
              }
              if (svgNodes[idx]) {
                svgNodes[idx].setAttribute('cx', bestPt.x.toFixed(1));
                svgNodes[idx].setAttribute('cy', bestPt.y.toFixed(1));
              }
              if (rippleRings[idx]) {
                rippleRings[idx].setAttribute('cx', bestPt.x.toFixed(1));
                rippleRings[idx].setAttribute('cy', bestPt.y.toFixed(1));
              }
              return bestT;
            });
          }

          pills.forEach((btn) => {
            btn.addEventListener('click', () => {
              const idx = parseInt(btn.dataset.protoJump || '0', 10);
              if (cards[idx]) cards[idx].scrollIntoView({ behavior: 'smooth', block: 'center' });
            });
          });

          let targetP = 0;
          let curP = 0;
          let pathVisible = false;
          const pathIo = new IntersectionObserver((entries) => {
            pathVisible = entries[0].isIntersecting;
          }, { threshold: 0.01 });
          pathIo.observe(sec);

          function measureScroll() {
            const r = stage.getBoundingClientRect();
            targetP = clamp((window.innerHeight * 0.52 - r.top) / Math.max(1, r.height), 0, 1);
          }

          function applyPathProgress(p) {
            const dash = totalLen * (1 - p);
            path.style.strokeDashoffset = `${dash}`;
            if (glowPath) glowPath.style.strokeDashoffset = `${dash}`;

            const pt = path.getPointAtLength(totalLen * p);
            if (dot) { dot.setAttribute('cx', pt.x.toFixed(1)); dot.setAttribute('cy', pt.y.toFixed(1)); }
            if (halo) { halo.setAttribute('cx', pt.x.toFixed(1)); halo.setAttribute('cy', pt.y.toFixed(1)); }

            let activeIdx = 0;
            for (let i = 0; i < nodeStops.length; i++) {
              if (p >= nodeStops[i] - 0.08) activeIdx = i;
            }

            if (activeIdx !== prevActiveIdx) {
              prevActiveIdx = activeIdx;
              triggerCardSpark(activeIdx);
            }

            cards.forEach((c, i) => {
              const lit = p >= nodeStops[i] - 0.08;
              c.classList.toggle('is-lit', lit);
              c.classList.toggle('is-active', i === activeIdx);
            });
            pills.forEach((b, i) => b.classList.toggle('is-active', i === activeIdx));
            svgNodes.forEach((n, i) => {
              const lit = p >= nodeStops[i] - 0.03;
              const isMint = i === 3;
              n.setAttribute('fill', lit ? (isMint ? '#10B981' : '#FF3B30') : 'rgba(11,15,23,0.22)');
              n.setAttribute('r', i === activeIdx ? '8.5' : '6');
            });
          }

          function animatePath() {
            requestAnimationFrame(animatePath);
            if (!pathVisible) return;
            curP = lerp(curP, targetP, 0.16);
            applyPathProgress(curP);
          }

          const handleLayout = () => {
            buildWindingPath();
            measureScroll();
            applyPathProgress(curP);
          };

          if (typeof ResizeObserver !== 'undefined') {
            new ResizeObserver(handleLayout).observe(stage);
          }
          window.addEventListener('scroll', measureScroll, { passive: true });
          window.addEventListener('resize', handleLayout, { passive: true });
          handleLayout();
          requestAnimationFrame(animatePath);
        }

        // Swinging Spring-Physics Hardware ID Lanyard
        const pivot = document.getElementById('lanyard-pivot');
        const holo = document.getElementById('lanyard-holo');
        if (!pivot) return;

        let visible = false;
        const io = new IntersectionObserver((entries) => { visible = entries[0].isIntersecting; }, { threshold: 0.01 });
        if (sec) io.observe(sec);

        let angle = 2.5, vel = 0, dragging = false, startX = 0, startAngle = 0;
        pivot.addEventListener('pointerdown', (e) => {
          dragging = true;
          startX = e.clientX;
          startAngle = angle;
          vel = 0;
          if (pivot.setPointerCapture) pivot.setPointerCapture(e.pointerId);
        });
        window.addEventListener('pointermove', (e) => {
          if (!dragging) return;
          const dx = e.clientX - startX;
          const next = clamp(startAngle - dx * 0.14, -26, 26);
          vel = (next - angle) * 14;
          angle = next;
        }, { passive: true });
        window.addEventListener('pointerup', () => { dragging = false; });

        let prev = performance.now();
        function swing(now) {
          requestAnimationFrame(swing);
          const dt = Math.min(0.033, (now - prev) / 1000);
          prev = now;
          if (!visible) return;
          if (!dragging) {
            const idleTarget = Math.sin(now * 0.0014) * 2.2;
            const acc = (idleTarget - angle) * 28;
            vel = (vel + acc * dt) * Math.pow(0.18, dt);
            angle += vel * dt;
          }
          pivot.style.transform = `rotate(${angle.toFixed(2)}deg)`;
          if (holo) holo.style.backgroundPosition = `${(50 + angle * 1.8).toFixed(1)}% 50%`;
        }
        requestAnimationFrame(swing);
      }

      /* =========================================================
         8. SECTION 5: LIVE 3-LEAD ECG & IMU MOTION GATE LAB
      ========================================================== */
      function initEcgLab() {
        const sec = document.getElementById('ecglab');
        const canvas = document.getElementById('ecg-canvas');
        const wrap = document.getElementById('ecg-wrap');
        const card = document.getElementById('ecg-card');
        const apBar = document.getElementById('ecg-ap-bar');
        const apUrl = document.getElementById('ecg-ap-url');
        const apBtn = document.getElementById('btn-ap-theme');
        const statusBar = document.getElementById('ecg-status-bar');
        const sqiDot = document.getElementById('sqi-dot');
        const sqiText = document.getElementById('sqi-text');
        const aiProb = document.getElementById('ai-prob');
        const motionBtn = document.getElementById('btn-sim-motion');
        const motionState = document.getElementById('sim-motion-state');
        const ecgBtns = Array.from(document.querySelectorAll('.ecg-btn'));
        if (!sec || !canvas) return;

        let visible = false;
        const io = new IntersectionObserver((entries) => { visible = entries[0].isIntersecting; }, { threshold: 0.01 });
        io.observe(sec);

        let mode = 'normal'; // 'normal' | 'stemi'
        let paperView = false;
        let forcedMotion = false;
        let shakeEnergy = 0;
        let lastMx = 0, lastMy = 0;

        function updateBadges() {
          const motionTripped = forcedMotion || shakeEnergy > 0.35;
          if (motionTripped) {
            if (sqiDot) sqiDot.className = 'w-2.5 h-2.5 rounded-full bg-amber-400 animate-ping';
            if (sqiText) { sqiText.textContent = 'IMU MOTION GATE: HOLD STILL (std_g > 0.04)'; sqiText.className = 'text-amber-400 font-semibold'; }
            if (aiProb) { aiProb.textContent = 'INFERENCE PAUSED — NOISE REJECTED'; aiProb.className = 'px-2.5 py-0.5 rounded bg-amber-400/20 text-amber-400 font-semibold'; }
          } else if (mode === 'stemi') {
            if (sqiDot) sqiDot.className = 'w-2.5 h-2.5 rounded-full bg-vermilion animate-pulse';
            if (sqiText) { sqiText.textContent = 'SQI GATE: 100% PASS • V2 LOCKED'; sqiText.className = 'text-vermilion font-semibold'; }
            if (aiProb) { aiProb.textContent = '0.96 — ANTERIOR AMI ALERT'; aiProb.className = 'px-2.5 py-0.5 rounded bg-vermilion text-white font-semibold'; }
          } else {
            if (sqiDot) sqiDot.className = 'w-2.5 h-2.5 rounded-full bg-mint';
            if (sqiText) { sqiText.textContent = 'SQI GATE: 100% PASS'; sqiText.className = 'text-mint font-semibold'; }
            if (aiProb) { aiProb.textContent = '0.04 — SAFE BASELINE'; aiProb.className = 'px-2.5 py-0.5 rounded bg-mint/15 text-mint font-semibold'; }
          }
        }

        ecgBtns.forEach((btn) => {
          btn.addEventListener('click', () => {
            mode = btn.dataset.ecg || 'normal';
            ecgBtns.forEach((b) => {
              const active = b.dataset.ecg === mode;
              if (active) {
                b.className = `ecg-btn w-full text-left px-5 py-3.5 rounded-2xl ${mode === 'stemi' ? 'bg-vermilion text-white' : 'bg-mint text-ink'} font-mono text-xs font-semibold flex items-center justify-between transition-all`;
              } else {
                b.className = 'ecg-btn w-full text-left px-5 py-3.5 rounded-2xl border border-white/15 bg-white/[0.03] text-white/85 hover:border-vermilion font-mono text-xs font-semibold flex items-center justify-between transition-all';
              }
            });
            updateBadges();
          });
        });

        if (motionBtn) {
          motionBtn.addEventListener('click', () => {
            forcedMotion = !forcedMotion;
            if (motionState) motionState.textContent = forcedMotion ? 'ACTIVE' : 'OFF';
            motionBtn.classList.toggle('border-amber-400', forcedMotion);
            updateBadges();
          });
        }

        if (apBtn && card) {
          apBtn.addEventListener('click', () => {
            paperView = !paperView;
            card.style.backgroundColor = paperView ? '#F8F7F4' : '#040508';
            if (apBar) apBar.style.backgroundColor = paperView ? '#ECEAE4' : 'rgba(255,255,255,0.03)';
            if (apUrl) apUrl.style.color = paperView ? '#0B0F17' : 'rgba(255,255,255,0.55)';
            if (statusBar) statusBar.style.borderColor = paperView ? 'rgba(11,15,23,0.12)' : 'rgba(255,255,255,0.10)';
            const l1 = document.getElementById('lbl-lead1');
            const l2 = document.getElementById('lbl-lead2');
            const ls = document.getElementById('lbl-shake');
            [l1, l2, ls].forEach((el) => { if (el) el.style.color = paperView ? 'rgba(11,15,23,0.55)' : 'rgba(255,255,255,0.45)'; });
            apBtn.textContent = paperView ? 'DARK TELEMETRY VIEW ↗' : '192.168.4.1 PAPER VIEW ↗';
          });
        }

        if (wrap) {
          wrap.addEventListener('pointermove', (e) => {
            const speed = Math.hypot(e.clientX - lastMx, e.clientY - lastMy);
            lastMx = e.clientX; lastMy = e.clientY;
            if (speed > 26) shakeEnergy = Math.min(1, shakeEnergy + 0.25);
          }, { passive: true });
        }

        const ctx = canvas.getContext('2d');
        function resize() {
          const dpr = Math.min(2, window.devicePixelRatio || 1);
          canvas.width = Math.max(1, Math.round(canvas.clientWidth * dpr));
          canvas.height = Math.max(1, Math.round(canvas.clientHeight * dpr));
        }
        resize();
        window.addEventListener('resize', resize, { passive: true });

        function sampleBeat(p, leadIdx, isStemi) {
          let y = 0;
          if (p > 0.12 && p < 0.22) y = -0.14 * Math.sin(((p - 0.12) / 0.10) * Math.PI);
          else if (p >= 0.28 && p < 0.31) y = 0.18;
          else if (p >= 0.31 && p < 0.36) y = -1.0 * Math.sin(((p - 0.31) / 0.05) * Math.PI);
          else if (p >= 0.36 && p < 0.40) y = (isStemi && leadIdx === 2) ? -0.45 : 0.22;
          else if (p >= 0.40 && p < 0.64) {
            const u = (p - 0.40) / 0.24;
            const tWave = -0.28 * Math.sin(u * Math.PI);
            const st = (isStemi && leadIdx === 2) ? -0.52 * Math.sin(Math.pow(u, 0.7) * Math.PI) : 0;
            y = tWave + st;
          }
          return y;
        }

        let prev = performance.now();
        function render(now) {
          requestAnimationFrame(render);
          const dt = Math.min(0.05, (now - prev) / 1000);
          prev = now;
          if (!visible || !ctx) return;

          if (shakeEnergy > 0) {
            shakeEnergy = Math.max(0, shakeEnergy - dt * 0.65);
            updateBadges();
          }

          const w = canvas.width, h = canvas.height;
          const dpr = Math.min(2, window.devicePixelRatio || 1);
          ctx.clearRect(0, 0, w, h);

          // Grid
          ctx.strokeStyle = paperView ? 'rgba(255,59,48,0.12)' : 'rgba(255,255,255,0.045)';
          ctx.lineWidth = 1;
          const step = 20 * dpr;
          for (let x = 0; x < w; x += step) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
          for (let y = 0; y < h; y += step) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }

          const motion = forcedMotion || shakeEnergy > 0.35;
          const t = now * 0.0006;
          const rows = [h * 0.20, h * 0.52, h * 0.83];

          rows.forEach((cy, idx) => {
            const col = motion
              ? '#F59E0B'
              : (idx === 2 ? '#FF3B30' : (paperView ? '#0B0F17' : '#10B981'));
            ctx.strokeStyle = col;
            ctx.lineWidth = 2.1 * dpr;
            ctx.beginPath();
            for (let x = 0; x <= w; x += 2 * dpr) {
              const p = ((x / w) * 3.8 + t + idx * 0.08) % 1;
              let y = sampleBeat(p, idx, mode === 'stemi') * (36 * dpr);
              if (motion) y += (Math.sin(x * 0.25 + now * 0.05) + Math.cos(x * 0.6 - now * 0.08)) * 14 * dpr;
              const py = cy + y;
              if (x === 0) ctx.moveTo(x, py); else ctx.lineTo(x, py);
            }
            ctx.stroke();
          });
        }
        requestAnimationFrame(render);
      }

      /* =========================================================
         9. SECTION 6: CLINICAL & EDGE-AI BENCHMARKS + DESIGN ACCORDION
      ========================================================== */
      function initBenchmarks() {
        const grid = document.getElementById('bench-grid');
        const tabs = Array.from(document.querySelectorAll('.bench-tab'));
        if (!grid) return;

        const data = {
          clinical: [
            { label: 'PTB-XL FOLD 10 AUROC', val: '98.39%', pct: 98.4, note: 'Strict patient-disjoint clinical holdout', accent: 'bg-mint' },
            { label: 'EXTERNAL PTBDB SENSITIVITY', val: '93.48%', pct: 93.5, note: 'Unseen hospital cohort generalization', accent: 'bg-vermilion' },
            { label: 'EXTERNAL SPECIFICITY', val: '96.97%', pct: 97.0, note: 'Only ~3% false alarm rate', accent: 'bg-ink' },
            { label: 'CALIBRATION ECE', val: '0.0156', pct: 96.0, note: 'Well-calibrated probability output', accent: 'bg-mint' },
          ],
          edge: [
            { label: 'ESP32-S3 INT8 LATENCY', val: '10.33 ms', pct: 94, note: '240 MHz dual-core local inference', accent: 'bg-mint' },
            { label: 'MODEL FOOTPRINT', val: '589 KB', pct: 88, note: 'Quantized 1D ResNet-SE INT8', accent: 'bg-ink' },
            { label: 'TENSOR ARENA RAM', val: '< 96 KB', pct: 91, note: 'Zero PSRAM bottleneck required', accent: 'bg-vermilion' },
            { label: 'UNIT TESTS PASSING', val: '56 / 56', pct: 100, note: 'Automated pytest verification suite', accent: 'bg-mint' },
          ],
          market: [
            { label: 'TARGET RETAIL COST', val: '$45–$65', pct: 92, note: '5–8× more affordable than smartwatches', accent: 'bg-vermilion' },
            { label: 'CLOUD SUBSCRIPTION', val: '$0 / mo', pct: 100, note: '100% offline privacy & zero phone needed', accent: 'bg-mint' },
            { label: 'WRIST RESOLUTION', val: '80.2%', pct: 80.2, note: 'Resolved on Lead I without chest touch', accent: 'bg-ink' },
            { label: 'CLINICIAN EXPORT', val: 'Wi-Fi AP', pct: 95, note: 'Local 192.168.4.1 3-Lead ECG strip', accent: 'bg-ink' },
          ],
        };

        function renderTab(key) {
          const items = data[key] || data.clinical;
          grid.innerHTML = items.map((m) =>
            '<div class="p-6 rounded-2xl bg-white border border-ink/10 shadow-sm flex flex-col justify-between gap-5">' +
              '<div>' +
                '<div class="font-mono text-[10px] tracking-[0.16em] text-ink/50">' + m.label + '</div>' +
                '<div class="font-bold text-4xl display-track tabular-nums text-ink mt-2">' + m.val + '</div>' +
              '</div>' +
              '<div class="space-y-2">' +
                '<div class="h-1.5 w-full rounded-full bg-ink/10 overflow-hidden"><div class="metric-bar h-full rounded-full ' + m.accent + '" data-pct="' + m.pct + '"></div></div>' +
                '<div class="text-xs text-ink/60">' + m.note + '</div>' +
              '</div>' +
            '</div>'
          ).join('');
          requestAnimationFrame(() => {
            grid.querySelectorAll('.metric-bar').forEach((b) => {
              b.style.width = `${b.dataset.pct || 0}%`;
            });
          });
        }

        tabs.forEach((btn) => {
          btn.addEventListener('click', () => {
            const key = btn.dataset.benchTab || 'clinical';
            tabs.forEach((t) => {
              const active = t.dataset.benchTab === key;
              t.className = active
                ? 'bench-tab px-4 py-2 rounded-full bg-ink text-white font-mono text-[11px] font-semibold transition-all'
                : 'bench-tab px-4 py-2 rounded-full bg-white border border-ink/15 text-ink/70 hover:text-ink font-mono text-[11px] font-semibold transition-all';
            });
            renderTab(key);
          });
        });
        renderTab('clinical');
      }

      function initDesignSystemAccordion() {
        const swatches = Array.from(document.querySelectorAll('#ds-deck .ds-swatch'));
        if (!swatches.length) return;
        const activate = (target) => {
          swatches.forEach((s) => s.classList.toggle('is-expanded', s === target));
        };
        swatches.forEach((s) => {
          s.addEventListener('mouseenter', () => activate(s));
          s.addEventListener('click', () => activate(s));
        });
      }

      /* =========================================================
         10. SECTION 7: MONUMENTAL FOOTER REVEAL + SPRING CAPSULES
      ========================================================== */
      function initFooter() {
        const footer = document.getElementById('footer');
        const stage = document.getElementById('footer-stage');
        const svg = document.getElementById('footer-svg');
        const pillEls = Array.from(document.querySelectorAll('.spring-pill'));
        if (!footer || !stage) return;

        let visible = false;
        const io = new IntersectionObserver((entries) => {
          visible = entries[0].isIntersecting;
          if (visible && svg) svg.classList.add('revealed');
        }, { threshold: 0.12 });
        io.observe(footer);

        const mouse = { x: -9999, y: -9999, active: false };
        stage.addEventListener('pointermove', (e) => {
          const r = stage.getBoundingClientRect();
          mouse.x = e.clientX - r.left;
          mouse.y = e.clientY - r.top;
          mouse.active = true;
        }, { passive: true });
        stage.addEventListener('pointerleave', () => { mouse.active = false; });

        const pills = pillEls.map((el, i) => ({
          el,
          bxPct: parseFloat(el.dataset.bx || '50') / 100,
          byPct: parseFloat(el.dataset.by || '50') / 100,
          baseRot: parseFloat(el.dataset.rot || '0'),
          x: 0, y: 0, vx: 0, vy: 0, rot: 0,
          dragging: false,
          grabX: 0, grabY: 0,
          phase: i * 1.15,
        }));

        function layoutPills() {
          const w = stage.clientWidth || window.innerWidth;
          const h = stage.clientHeight || 260;
          pills.forEach((p) => {
            p.homeX = w * p.bxPct;
            p.homeY = h * p.byPct;
            if (!p.inited) {
              p.x = p.homeX;
              p.y = p.homeY;
              p.rot = p.baseRot;
              p.inited = true;
            }
          });
        }
        layoutPills();
        window.addEventListener('resize', layoutPills, { passive: true });

        pills.forEach((p) => {
          p.el.addEventListener('pointerdown', (e) => {
            const r = stage.getBoundingClientRect();
            p.dragging = true;
            p.grabX = (e.clientX - r.left) - p.x;
            p.grabY = (e.clientY - r.top) - p.y;
            p.vx = 0; p.vy = 0;
            if (p.el.setPointerCapture) p.el.setPointerCapture(e.pointerId);
          });
        });

        window.addEventListener('pointermove', (e) => {
          const r = stage.getBoundingClientRect();
          for (const p of pills) {
            if (!p.dragging) continue;
            const nx = (e.clientX - r.left) - p.grabX;
            const ny = (e.clientY - r.top) - p.grabY;
            p.vx = (nx - p.x) * 0.45;
            p.vy = (ny - p.y) * 0.45;
            p.x = clamp(nx, 48, Math.max(80, stage.clientWidth - 48));
            p.y = clamp(ny, 24, Math.max(60, stage.clientHeight - 24));
          }
        }, { passive: true });

        const releasePills = () => { pills.forEach((p) => { p.dragging = false; }); };
        window.addEventListener('pointerup', releasePills);
        window.addEventListener('pointercancel', releasePills);

        let prevT = performance.now();
        function tick(now) {
          requestAnimationFrame(tick);
          if (!visible) { prevT = now; return; }
          const dt = Math.min(0.033, Math.max(0.005, (now - prevT) / 1000));
          prevT = now;
          const t = now * 0.0014;
          const w = stage.clientWidth || window.innerWidth;
          const h = stage.clientHeight || 260;

          for (const p of pills) {
            if (!p.dragging) {
              const floatX = Math.cos(t + p.phase) * 7;
              const floatY = Math.sin(t * 1.15 + p.phase) * 9;
              const tx = p.homeX + floatX;
              const ty = p.homeY + floatY;

              let ax = (tx - p.x) * 24;
              let ay = (ty - p.y) * 24;

              if (mouse.active) {
                const dx = p.x - mouse.x;
                const dy = p.y - mouse.y;
                const dist = Math.hypot(dx, dy);
                if (dist < 135 && dist > 1) {
                  const force = ((135 - dist) / 135) * 950;
                  ax += (dx / dist) * force;
                  ay += (dy / dist) * force;
                }
              }

              p.vx = (p.vx + ax * dt) * Math.pow(0.06, dt);
              p.vy = (p.vy + ay * dt) * Math.pow(0.06, dt);
              p.x = clamp(p.x + p.vx * dt, 44, Math.max(80, w - 44));
              p.y = clamp(p.y + p.vy * dt, 22, Math.max(60, h - 22));
            }
            const targetRot = p.baseRot + clamp(p.vx * 0.03, -18, 18);
            p.rot = lerp(p.rot, targetRot, 1 - Math.exp(-8 * dt));
            p.el.style.transform = `translate3d(${(p.x - p.el.offsetWidth / 2).toFixed(1)}px, ${(p.y - p.el.offsetHeight / 2).toFixed(1)}px, 0) rotate(${p.rot.toFixed(2)}deg)`;
          }
        }
        requestAnimationFrame(tick);
      }

      /* =========================================================
         11. BILINGUAL EN / AR SWITCHER
      ========================================================== */
      function initI18n() {
        const dict = {
          en: {
            nav_tim: 'Time is Muscle',
            nav_case: 'Clinical Case',
            nav_protocol: 'Protocol',
            nav_ecglab: 'ECG Lab',
            nav_benchmarks: 'Benchmarks',
            nav_dossier: 'Dossier',
            b1_tag: 'OFFLINE EDGE-AI • ESP32-S3',
            hero_h1_a: 'Early heart attack screening.',
            hero_h1_b: 'From wrist to chest V2.',
            hero_manifest_p: 'Standalone 3-lead cardiac bracelet running a 589 KB INT8 model offline in 10.33 ms. Zero cloud. Zero phone required.',
            hero_cta_1: 'Explore Protocol ↓',
            hero_cta_2: 'Live 3-Lead ECG Lab →',
            scroll_txt: 'SCROLL TO DISSECT',
            b2_tag: 'STAGE 01 // 30s WRIST SCAN',
            b2_title: '30s Wrist Scan — 80.2% resolved instantly on Lead I.',
            b2_desc: 'Touching the brushed 316L stainless-steel bezel completes Lead I, filtered through a Zero-Phase 0.5–40 Hz Butterworth pipeline & SQI Gate.',
            b3_tag: 'STAGE 02 // 15s CHEST ESCALATION',
            b3_title: '180° Flip to Bare-Skin V2 Contact.',
            b3_desc: 'Only ambiguous gray-zone scans (19.8%) vibrate and prompt bare chest placement, unlocking 3-Lead (I, II, V2) anterior & inferior AMI coverage.',
            tim_top_l: 'TIME IS MUSCLE — WHY EVERY MINUTE OUTSIDE THE HOSPITAL COSTS LIVES',
            tim_top_r: 'AHA / WHO CLINICAL REALITY — SCROLL TO ADVANCE OCCLUSION',
            tim_elapsed: 'ELAPSED CORONARY OCCLUSION',
            tim_viab_lbl: 'MYOCARDIAL VIABILITY SPECTRUM',
            tim_b1_num: '9.5 Million',
            tim_b1_h: 'Deaths every year globally from Ischemic Heart Disease — the #1 killer on Earth.',
            tim_b1_p: 'Acute Myocardial Infarction strikes silently at home, on the road, or miles from a 12-lead ECG cart. Every minute before diagnosis erodes surviving myocardium.',
            tim_b2_num: '20 Minutes',
            tim_b2_h: 'Irreversible heart muscle cell death begins just 20 minutes after occlusion.',
            tim_b2_p: 'Watch the live ECG trace below: as coronary flow stalls, the J-point lifts above the isoelectric line — an unmistakable electrical signature that conventional wearables fail to read.',
            tim_b3_l1: 'PRE-HOSPITAL GOLDEN HOUR DEATHS',
            tim_b3_l2: '1-YEAR MORTALITY / 30-MIN DELAY',
            tim_b3_p: 'Roughly half of all AMI fatalities occur before the patient ever reaches a hospital. Every 30-minute delay in reperfusion adds ~7.5% to 1-year mortality.',
            tim_b4_tag: 'THE SMARTWATCH GAP',
            tim_b4_h: 'Single-Lead Watches Miss ~29–36% of Heart Attacks.',
            tim_b4_p: 'Commercial smartwatches ($400+) only screen for AFib using single-lead wrist ECG (Lead I), leaving inferior and anterior myocardial territories completely blind.',
            cc_tag: '02 / THE CLINICAL CASE',
            cc_title: 'Why 50% of heart attack deaths happen before the hospital.',
            cc_hint: 'Hover to glide the cards out smoothly, or click any folder to lock it open.',
            pr_tag: '03 / ADAPTIVE MULTI-TIER PROTOCOL',
            pr_title: 'Four stages from 24/7 silent guard to 10.33 ms offline decision.',
            f_disc: 'Clinical Disclaimer: ischa is an educational research prototype and early screening decision-support tool. It is not a cleared medical device and does not replace hospital 12-lead ECG diagnosis, troponin testing, or emergency medical care.',
          },
          ar: {
            nav_tim: 'الوقت هو العضلة',
            nav_case: 'الدليل السريري',
            nav_protocol: 'البروتوكول',
            nav_ecglab: 'معمل ECG',
            nav_benchmarks: 'النتائج',
            nav_dossier: 'الملف السريري',
            b1_tag: 'ذكاء حافة أوفلاين • ESP32-S3',
            hero_h1_a: 'فحص مبكر للجلطة القلبية.',
            hero_h1_b: 'من المعصم إلى الصدر V2.',
            hero_manifest_p: 'سوار قلبي مستقل بـ 3 أقطاب يشغّل نموذج 589 KB أوفلاين خلال 10.33 مللي ثانية. بدون سحابة. بدون هاتف.',
            hero_cta_1: 'استكشف البروتوكول ↓',
            hero_cta_2: 'معمل تخطيط القلب الحي →',
            scroll_txt: 'اسحب للتفكيك',
            b2_tag: 'المرحلة 01 // فحص معصم 30 ثانية',
            b2_title: 'فحص المعصم — 80.2% تُحسم فوراً عبر القطب Lead I.',
            b2_desc: 'لمس الإطار المعدني 316L يُكمل دائرة Lead I مع فلترة صفرية الطور 0.5–40 هرتز وبوابة جودة الإشارة SQI.',
            b3_tag: 'المرحلة 02 // تصعيد الصدر 15 ثانية',
            b3_title: 'قلبة 180° لملامسة قطب الصدر V2.',
            b3_desc: 'الحالات الغامضة فقط (19.8%) تهتز لتوجيه المستخدم بوضع السوار على الصدر، مما يفتح تغطية 3 أقطاب (I, II, V2) للجلطات الأمامية والسفلية.',
            tim_top_l: 'الوقت هو العضلة — لماذا كل دقيقة خارج المستشفى تساوي حياة',
            tim_top_r: 'واقع سريري (WHO / AHA) — اسحب لتقديم زمن الانسداد',
            tim_elapsed: 'زمن انسداد الشريان التاجي',
            tim_viab_lbl: 'طيف حيوية عضلة القلب',
            tim_b1_num: '9.5 مليون',
            tim_b1_h: 'وفاة سنوياً عالمياً بسبب أمراض القلب الإقفارية — السبب الأول للوفاة على الأرض.',
            tim_b1_p: 'تحدث الجلطة القلبية الحادة بصمت في المنزل أو الطريق بعيداً عن جهاز تخطيط القلب الـ 12 قطب. كل دقيقة قبل التشخيص تستهلك جزءاً من العضلة.',
            tim_b2_num: '20 دقيقة',
            tim_b2_h: 'يبدأ موت خلايا عضلة القلب غير القابل للعكس بعد 20 دقيقة فقط من الانسداد.',
            tim_b2_p: 'راقب تخطيط القلب بالأسفل: مع توقف التدفق التاجي ترتفع نقطة J فوق الخط الأساسي — إشارة كهربائية واضحة تعجز الساعات التقليدية عن رصدها.',
            tim_b3_l1: 'وفيات الساعة الذهبية قبل المستشفى',
            tim_b3_l2: 'زيادة وفيات السنة لكل تأخير 30 دقيقة',
            tim_b3_p: 'قرابة نصف وفيات الجلطات القلبية تحدث قبل وصول المريض للمستشفى، وكل تأخير 30 دقيقة يرفع خطر الوفاة خلال عام بنسبة ~7.5%.',
            tim_b4_tag: 'فجوة الساعات الذكية',
            tim_b4_h: 'الساعات أحادية القطب تفوت ~29–36% من الجلطات.',
            tim_b4_p: 'الساعات التجارية تفحص الرجفان الأذيني فقط عبر قطب معصم واحد (Lead I)، وتترك مناطق الجلطة الأمامية والسفلية عمياء تماماً.',
            cc_tag: '02 / الدليل السريري',
            cc_title: 'لماذا تحدث 50% من وفيات الجلطة قبل الوصول للمستشفى.',
            cc_hint: 'مرر الماوس لإخراج الأوراق بسلاسة، أو اضغط لتثبيت الفولدر مفتوحاً.',
            pr_tag: '03 / البروتوكول التكيّفي متعدد المراحل',
            pr_title: 'أربع مراحل من المراقبة الصامتة إلى قرار أوفلاين خلال 10.33 مللي ثانية.',
            f_disc: 'إخلاء مسؤولية سريرية: ischa هو نموذج بحثي تعليمي وأداة مساعدة للفحص المبكر، وليس جهازاً طبياً معتمداً ولا يغني عن تخطيط القلب الـ 12 قطب في المستشفى أو تحاليل التروبونين أو الطوارئ.',
          },
        };

        const btn = document.getElementById('lang-toggle');
        const enEl = document.getElementById('lang-en');
        const arEl = document.getElementById('lang-ar');

        function applyLang(lang) {
          currentLang = lang;
          document.documentElement.lang = lang;
          document.documentElement.dir = lang === 'ar' ? 'rtl' : 'ltr';
          if (enEl && arEl) {
            enEl.className = lang === 'en' ? 'text-vermilion font-semibold' : '';
            arEl.className = lang === 'ar' ? 'text-vermilion font-semibold' : '';
          }
          const map = dict[lang] || dict.en;
          document.querySelectorAll('[data-i18n]').forEach((el) => {
            const k = el.getAttribute('data-i18n');
            if (map[k]) el.textContent = map[k];
          });
        }

        if (btn) {
          btn.addEventListener('click', () => applyLang(currentLang === 'en' ? 'ar' : 'en'));
        }
      }

      /* =========================================================
         12. BOOTSTRAP ALL SUBSYSTEMS SAFELY
      ========================================================== */
      function boot() {
        const skipBtn = document.getElementById('skip-intro');
        const replayBtn = document.getElementById('replay-intro');
        if (skipBtn) skipBtn.addEventListener('click', skipIntro);
        if (replayBtn) {
          replayBtn.addEventListener('click', () => {
            window.scrollTo({ top: 0, behavior: 'smooth' });
            playIntro(true);
          });
        }

        const safeRun = (fn) => {
          try { fn(); } catch (err) { console.error('[ischa]', err); }
        };

        safeRun(initNavbar);
        safeRun(initGlimmerHorizon);
        safeRun(initThreeBand);
        safeRun(initTimeIsMuscle);
        safeRun(initFolders);
        safeRun(initLiquidReveal);
        safeRun(initProtocolAndLanyard);
        safeRun(initEcgLab);
        safeRun(initBenchmarks);
        safeRun(initDesignSystemAccordion);
        safeRun(initFooter);
        safeRun(initI18n);
        safeRun(playIntro);
      }

      boot();
    
}
