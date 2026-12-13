// @ts-nocheck
/* eslint-disable */
/**
 * Stealth Matte-Black & Smoked Dark Titanium 3D Hardware Model for ischa CG-01
 * Executive Porsche-Design / Black Titanium Industrial Aesthetic:
 *  - Dark-biased PMREM studio rim-lighting (toneMappingExposure = 0.94, zero pink/white wash)
 *  - Slim ~46mm x 21mm x 7.5mm smoked PVD dark titanium chassis (#151820) with razor-thin
 *    dark brushed graphite chamfer (#2A303C) and edge-to-edge smoked sapphire crystal (#06080D)
 *  - Continuous zero-twist matte obsidian fluoroelastomer strap (#0A0C10) with recessed dark
 *    titanium lugs and flush dark PVD clasp with micro vermilion inlay (#FF3B30)
 *  - Single razor-thin Arterial Vermilion (#FF3B30) hairline on side dry-electrode bar
 *  - Stealth matte-black ESP32-S3 PCB, gunmetal RF shield, fine gold traces, dark LiPo cell
 *  - Smoked-316L (#242933) V2 chest electrode ring, MAX30102 optical lens, and 3 matte-gold pogo pins
 */

export interface ThreeBandHooks {
  setRiseTrigger: (fn: () => void) => void;
  triggerHeroShockwave: () => void;
}

export function initIschaBracelet3D(hooks: ThreeBandHooks): void {
  const canvas = document.getElementById('three-canvas') as HTMLCanvasElement | null;
  const hero = document.getElementById('hero-runway');
  if (!canvas || !hero || typeof (window as any).THREE === 'undefined') return;

  const THREE = (window as any).THREE;
  const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
  const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));
  const smoothstep = (edge0: number, edge1: number, x: number) => {
    const t = clamp((x - edge0) / Math.max(0.0001, edge1 - edge0), 0, 1);
    return t * t * (3 - 2 * t);
  };

  let visible = true;
  const io = new IntersectionObserver(
    (entries) => {
      visible = entries[0].isIntersecting;
    },
    { threshold: 0.01 }
  );
  io.observe(hero);

  /* =========================================================
     1. RENDERER, CAMERA & DARK-BIASED PMREM STUDIO LIGHTING
  ========================================================== */
  const renderer = new THREE.WebGLRenderer({
    canvas,
    alpha: true,
    antialias: true,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.94;
  renderer.outputEncoding = THREE.sRGBEncoding;
  renderer.physicallyCorrectLights = true;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
  camera.position.set(0, 0.08, 8.8);

  // Subtle dark-biased studio lightbox so black titanium stays true obsidian with crisp graphite contour edges
  function createDarkStudioEnv() {
    const pmrem = new THREE.PMREMGenerator(renderer);
    pmrem.compileEquirectangularShader();

    const envScene = new THREE.Scene();
    envScene.background = new THREE.Color(0x030407);

    // Narrow overhead grazing contour strip (cool crisp white, controlled luminance)
    const topStrip = new THREE.Mesh(
      new THREE.PlaneGeometry(14, 1.6),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(1.65, 1.72, 1.88), side: THREE.DoubleSide })
    );
    topStrip.position.set(1.5, 9.5, 2.0);
    topStrip.rotation.x = Math.PI / 2.2;
    envScene.add(topStrip);

    // Top-right grazing key strip for sharp dark-graphite bevel highlights
    const rightStrip = new THREE.Mesh(
      new THREE.PlaneGeometry(4.2, 11),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(1.45, 1.52, 1.68), side: THREE.DoubleSide })
    );
    rightStrip.position.set(9.8, 3.8, 3.2);
    rightStrip.lookAt(0, 0, 0);
    envScene.add(rightStrip);

    // Faint cool-slate left edge fill
    const leftEdge = new THREE.Mesh(
      new THREE.PlaneGeometry(3.2, 10),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(0.45, 0.54, 0.72), side: THREE.DoubleSide })
    );
    leftEdge.position.set(-10.5, 1.8, 2.2);
    leftEdge.lookAt(0, 0, 0);
    envScene.add(leftEdge);

    // Deep dark crimson lower-left under-rim (strictly restrained, zero pink/salmon wash)
    const crimsonUnderRim = new THREE.Mesh(
      new THREE.PlaneGeometry(9.0, 2.0),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(0.62, 0.09, 0.20), side: THREE.DoubleSide })
    );
    crimsonUnderRim.position.set(-4.5, -7.8, -5.2);
    crimsonUnderRim.lookAt(0, 0, 0);
    envScene.add(crimsonUnderRim);

    const envRT = pmrem.fromScene(envScene, 0.045);
    pmrem.dispose();
    return envRT.texture;
  }

  scene.environment = createDarkStudioEnv();

  // Precision Architectural Grazing Rim Lights
  const keyGrazingRim = new THREE.DirectionalLight(0xe8eef8, 1.5);
  keyGrazingRim.position.set(5.8, 7.2, 4.2);
  scene.add(keyGrazingRim);

  const arterialUnderRim = new THREE.DirectionalLight(0x9e1b3b, 0.42);
  arterialUnderRim.position.set(-5.8, -4.5, -5.2);
  scene.add(arterialUnderRim);

  const backContourLight = new THREE.DirectionalLight(0xb8c8e0, 0.55);
  backContourLight.position.set(3.5, 3.2, -6.5);
  scene.add(backContourLight);

  const minimalFill = new THREE.HemisphereLight(0xc2d0e6, 0x050609, 0.22);
  scene.add(minimalFill);

  const pulseLight = new THREE.PointLight(0x9e1b3b, 0, 5);
  pulseLight.position.set(0, -0.35, 2.5);
  scene.add(pulseLight);

  /* =========================================================
     2. PROCEDURAL DARK-LUXURY PBR TEXTURES
  ========================================================== */
  function createBrushedMetalMap() {
    const size = 512;
    const c = document.createElement('canvas');
    c.width = size;
    c.height = size;
    const ctx = c.getContext('2d')!;
    ctx.fillStyle = '#808080';
    ctx.fillRect(0, 0, size, size);
    for (let y = 0; y < size; y++) {
      const base = 122 + Math.sin(y * 0.4) * 5 + (Math.random() - 0.5) * 20;
      const v = clamp(Math.round(base), 86, 172);
      ctx.fillStyle = `rgb(${v},${v},${v})`;
      ctx.fillRect(0, y, size, 1);
    }
    for (let i = 0; i < 650; i++) {
      const x = Math.random() * size;
      const y = Math.random() * size;
      const len = 30 + Math.random() * 120;
      const v = Math.random() > 0.5 ? 158 : 102;
      ctx.fillStyle = `rgba(${v},${v},${v},0.32)`;
      ctx.fillRect(x, y, len, 1);
    }
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(2, 3);
    tex.anisotropy = 4;
    return tex;
  }

  function createElastomerBumpMap() {
    const size = 256;
    const c = document.createElement('canvas');
    c.width = size;
    c.height = size;
    const ctx = c.getContext('2d')!;
    const img = ctx.createImageData(size, size);
    const data = img.data;
    for (let i = 0; i < data.length; i += 4) {
      const v = 120 + Math.floor(Math.random() * 18);
      data[i] = v;
      data[i + 1] = v;
      data[i + 2] = v;
      data[i + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(14, 6);
    return tex;
  }

  // Matte-Black Stealth PCB with Fine Gold Copper Traces & Silkscreen
  function createStealthPcbTexture() {
    const c = document.createElement('canvas');
    c.width = 512;
    c.height = 1024;
    const ctx = c.getContext('2d')!;

    ctx.fillStyle = '#080A0F';
    ctx.fillRect(0, 0, 512, 1024);

    // Subtle dark carbon weave
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.025)';
    ctx.lineWidth = 1;
    for (let i = 0; i < 512; i += 16) {
      ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i, 1024); ctx.stroke();
    }
    for (let j = 0; j < 1024; j += 16) {
      ctx.beginPath(); ctx.moveTo(0, j); ctx.lineTo(512, j); ctx.stroke();
    }

    // Fine Matte-Gold Differential Copper Traces
    ctx.strokeStyle = 'rgba(200, 164, 86, 0.62)';
    ctx.lineWidth = 2.5;
    const traces = [
      [[86, 120], [86, 330], [136, 380], [136, 620]],
      [[98, 120], [98, 325], [148, 375], [148, 620]],
      [[424, 150], [424, 410], [364, 470], [364, 820]],
      [[412, 150], [412, 405], [352, 465], [352, 820]],
      [[178, 625], [178, 750], [218, 790], [218, 920]],
      [[332, 625], [332, 750], [292, 790], [292, 920]],
    ];
    traces.forEach((pts) => {
      ctx.beginPath();
      pts.forEach(([x, y], idx) => (idx === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
      ctx.stroke();
    });

    const drawVia = (x: number, y: number, r = 5.5) => {
      ctx.fillStyle = '#C8A456';
      ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#050609';
      ctx.beginPath(); ctx.arc(x, y, r * 0.46, 0, Math.PI * 2); ctx.fill();
    };
    for (let y = 64; y <= 960; y += 46) {
      drawVia(34, y, 4.8);
      drawVia(478, y, 4.8);
    }
    for (let x = 92; x <= 420; x += 40) {
      drawVia(x, 602, 5);
      drawVia(x, 962, 4.8);
    }

    // Gold Test Pads
    ctx.fillStyle = '#C8A456';
    for (let i = 0; i < 6; i++) {
      ctx.beginPath();
      ctx.arc(105 + i * 60, 924, 9.5, 0, Math.PI * 2);
      ctx.fill();
    }

    // Restrained Precision Silkscreen
    ctx.strokeStyle = 'rgba(255,255,255,0.22)';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(56, 72, 400, 886);

    ctx.fillStyle = 'rgba(255,255,255,0.62)';
    ctx.font = '600 17px "JetBrains Mono", monospace';
    ctx.fillText('ISCHA CG-01 // MATTE REV 2.4', 76, 108);
    ctx.fillStyle = 'rgba(200,164,86,0.78)';
    ctx.font = '600 14px "JetBrains Mono", monospace';
    ctx.fillText('U1: ESP32-S3-N16R8', 76, 565);
    ctx.fillText('U2: ECG-AFE 24-BIT', 76, 650);

    const tex = new THREE.CanvasTexture(c);
    tex.encoding = THREE.sRGBEncoding;
    tex.anisotropy = 4;
    return tex;
  }

  // Dark Gunmetal Laser-Etched ESP32-S3 RF Shield
  function createGunmetalShieldTexture() {
    const c = document.createElement('canvas');
    c.width = 512;
    c.height = 512;
    const ctx = c.getContext('2d')!;
    ctx.fillStyle = '#1C2029';
    ctx.fillRect(0, 0, 512, 512);
    for (let y = 0; y < 512; y += 2) {
      const v = 26 + Math.floor(Math.random() * 10);
      ctx.fillStyle = `rgb(${v},${v + 3},${v + 8})`;
      ctx.fillRect(0, y, 512, 2);
    }
    ctx.strokeStyle = 'rgba(255,255,255,0.16)';
    ctx.lineWidth = 3;
    ctx.strokeRect(24, 24, 464, 464);

    ctx.fillStyle = 'rgba(232,238,248,0.74)';
    ctx.font = '700 36px "Inter", sans-serif';
    ctx.fillText('ESP32-S3', 56, 165);
    ctx.font = '600 20px "JetBrains Mono", monospace';
    ctx.fillStyle = 'rgba(200,164,86,0.85)';
    ctx.fillText('N16R8 • INT8 NPU', 56, 212);
    ctx.fillStyle = 'rgba(255,255,255,0.40)';
    ctx.font = '500 17px "JetBrains Mono", monospace';
    ctx.fillText('240MHz DUAL-CORE', 56, 275);
    ctx.fillText('BLE 5.0 • OFFLINE', 56, 306);

    ctx.fillStyle = '#FF3B30';
    ctx.beginPath();
    ctx.arc(430, 82, 11, 0, Math.PI * 2);
    ctx.fill();

    const tex = new THREE.CanvasTexture(c);
    tex.encoding = THREE.sRGBEncoding;
    tex.anisotropy = 4;
    return tex;
  }

  // Dark Matte Obsidian LiPo Cell Texture
  function createDarkBatteryTexture() {
    const c = document.createElement('canvas');
    c.width = 512;
    c.height = 512;
    const ctx = c.getContext('2d')!;
    const grad = ctx.createLinearGradient(0, 0, 512, 512);
    grad.addColorStop(0, '#0E1016');
    grad.addColorStop(0.5, '#171B24');
    grad.addColorStop(1, '#0A0C10');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 512, 512);

    // Subtle dark amber Kapton edge seal
    ctx.fillStyle = '#8F6216';
    ctx.fillRect(0, 0, 512, 42);

    ctx.fillStyle = 'rgba(255,255,255,0.62)';
    ctx.font = '600 28px "Inter", sans-serif';
    ctx.fillText('ISCHA CELL', 44, 145);
    ctx.font = '500 20px "JetBrains Mono", monospace';
    ctx.fillStyle = 'rgba(255,255,255,0.40)';
    ctx.fillText('3.85V  240mAh  0.92Wh', 44, 204);
    ctx.fillText('Li-Polymer • 7-DAY', 44, 240);

    const tex = new THREE.CanvasTexture(c);
    tex.encoding = THREE.sRGBEncoding;
    tex.anisotropy = 4;
    return tex;
  }

  // Dark Smoked Caseback Radial Laser-Etch Texture
  function createCasebackTexture() {
    const size = 512;
    const c = document.createElement('canvas');
    c.width = size;
    c.height = size;
    const ctx = c.getContext('2d')!;
    ctx.fillStyle = '#080A0F';
    ctx.fillRect(0, 0, size, size);

    const cx = size / 2;
    const cy = size / 2;
    ctx.strokeStyle = 'rgba(255,255,255,0.06)';
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(cx, cy, 224, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.arc(cx, cy, 178, 0, Math.PI * 2); ctx.stroke();

    const text = 'ISCHA CG-01  •  DARK TITANIUM  •  LEAD I + V2  •  IP68 5ATM  •  ';
    ctx.save();
    ctx.translate(cx, cy);
    ctx.fillStyle = 'rgba(180, 192, 212, 0.36)';
    ctx.font = '600 16px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const radius = 200;
    const step = (Math.PI * 2) / text.length;
    for (let i = 0; i < text.length; i++) {
      ctx.save();
      ctx.rotate(i * step - Math.PI / 2);
      ctx.fillText(text[i], 0, -radius);
      ctx.restore();
    }
    ctx.restore();

    const tex = new THREE.CanvasTexture(c);
    tex.encoding = THREE.sRGBEncoding;
    tex.anisotropy = 4;
    return tex;
  }

  const brushedMap = createBrushedMetalMap();
  const elastomerBump = createElastomerBumpMap();
  const pcbTex = createStealthPcbTexture();
  const rfShieldTex = createGunmetalShieldTexture();
  const batteryTex = createDarkBatteryTexture();
  const casebackTex = createCasebackTexture();

  /* =========================================================
     3. STRICT STEALTH MATTE-BLACK & SMOKED TITANIUM MATERIALS
  ========================================================== */
  // Outer Bezel & Chassis — Smoked PVD Dark Titanium
  const smokedTitaniumMat = new THREE.MeshPhysicalMaterial({
    color: 0x151820,
    metalness: 0.88,
    roughness: 0.28,
    bumpMap: brushedMap,
    bumpScale: 0.004,
    clearcoat: 0.14,
    clearcoatRoughness: 0.22,
    envMapIntensity: 0.65,
  });

  // Razor-thin Dark Brushed Graphite Chamfer Highlight (#2A303C)
  const graphiteChamferMat = new THREE.MeshPhysicalMaterial({
    color: 0x2a303c,
    metalness: 0.92,
    roughness: 0.16,
    bumpMap: brushedMap,
    bumpScale: 0.0025,
    clearcoat: 0.28,
    clearcoatRoughness: 0.14,
    envMapIntensity: 0.85,
  });

  // Deep Stealth Matte Obsidian Black Fluoroelastomer Strap
  const strapMat = new THREE.MeshStandardMaterial({
    color: 0x0a0c10,
    metalness: 0.05,
    roughness: 0.74,
    bumpMap: elastomerBump,
    bumpScale: 0.004,
    envMapIntensity: 0.18,
  });

  // Rear Smoked-316L Concentric V2 Chest Electrode (#242933)
  const smokedV2SteelMat = new THREE.MeshPhysicalMaterial({
    color: 0x242933,
    metalness: 0.90,
    roughness: 0.22,
    bumpMap: brushedMap,
    bumpScale: 0.0045,
    clearcoat: 0.18,
    clearcoatRoughness: 0.18,
    envMapIntensity: 0.72,
  });

  // Obsidian Ceramic Caseback
  const ceramicBackMat = new THREE.MeshPhysicalMaterial({
    color: 0x080a0f,
    metalness: 0.18,
    roughness: 0.16,
    clearcoat: 0.85,
    clearcoatRoughness: 0.10,
    envMapIntensity: 0.55,
  });

  // Matte-Gold Pogo Pins & PCB Details
  const matteGoldMat = new THREE.MeshPhysicalMaterial({
    color: 0xc8a456,
    metalness: 0.90,
    roughness: 0.28,
    envMapIntensity: 0.75,
  });

  const darkCopperFlexMat = new THREE.MeshStandardMaterial({
    color: 0x8f5522,
    metalness: 0.72,
    roughness: 0.34,
    envMapIntensity: 0.55,
  });

  // Restrained Arterial Vermilion Accent (#FF3B30)
  const vermilionMat = new THREE.MeshStandardMaterial({
    color: 0xff3b30,
    emissive: 0xff2a1f,
    emissiveIntensity: 0.55,
    metalness: 0.20,
    roughness: 0.26,
  });

  const mintGlowMat = new THREE.MeshStandardMaterial({
    color: 0x10b981,
    emissive: 0x10b981,
    emissiveIntensity: 1.35,
    roughness: 0.20,
  });

  const siliconDieMat = new THREE.MeshPhysicalMaterial({
    color: 0x101c33,
    metalness: 0.80,
    roughness: 0.12,
    clearcoat: 0.9,
    envMapIntensity: 0.8,
  });

  const pitchBlackMat = new THREE.MeshStandardMaterial({
    color: 0x040508,
    metalness: 0.12,
    roughness: 0.62,
  });

  /* =========================================================
     4. PITCH-BLACK 512x1024 LIVE OLED CLINICAL DISPLAY
  ========================================================== */
  const oledCanvas = document.createElement('canvas');
  oledCanvas.width = 512;
  oledCanvas.height = 1024;
  const octx = oledCanvas.getContext('2d')!;
  const oledTex = new THREE.CanvasTexture(oledCanvas);
  oledTex.encoding = THREE.sRGBEncoding;
  oledTex.anisotropy = 4;

  let oledPhase = 0;
  let pulseBoost = 0;
  let activeMode = 'wrist';

  function drawRoundedRectPath(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + w - r, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r);
    ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
  }

  function drawOled(t: number) {
    const W = 512;
    const H = 1024;

    // Pitch-black OLED background (#030407) seamlessly flush with smoked glass
    octx.fillStyle = '#030407';
    octx.fillRect(0, 0, W, H);

    // Subtle millimeter ECG grid in waveform zone
    octx.strokeStyle = 'rgba(255,255,255,0.038)';
    octx.lineWidth = 1;
    for (let y = 470; y <= 760; y += 32) {
      octx.beginPath(); octx.moveTo(36, y); octx.lineTo(W - 36, y); octx.stroke();
    }
    for (let x = 36; x <= W - 36; x += 32) {
      octx.beginPath(); octx.moveTo(x, 470); octx.lineTo(x, 760); octx.stroke();
    }

    // Top brand: ischa + single #FF3B30 dot
    octx.fillStyle = '#FFFFFF';
    octx.font = '600 48px "Inter", sans-serif';
    octx.fillText('ischa', 42, 108);
    octx.fillStyle = '#FF3B30';
    octx.beginPath();
    octx.arc(178, 76, 8.5, 0, Math.PI * 2);
    octx.fill();

    // Minimal battery bar
    octx.strokeStyle = 'rgba(255,255,255,0.28)';
    octx.lineWidth = 2;
    drawRoundedRectPath(octx, 412, 74, 52, 24, 5);
    octx.stroke();
    octx.fillStyle = '#10B981';
    drawRoundedRectPath(octx, 417, 79, 36, 14, 2.5);
    octx.fill();

    // Clinical SQI / Lead Status Pill
    const isV2 = activeMode === 'v2';
    const isAlert = pulseBoost > 0.22;
    const accent = isAlert || isV2 ? '#FF3B30' : '#10B981';
    octx.fillStyle = isAlert || isV2 ? 'rgba(255,59,48,0.14)' : 'rgba(16,185,129,0.14)';
    drawRoundedRectPath(octx, 42, 142, 428, 52, 12);
    octx.fill();
    octx.strokeStyle = isAlert || isV2 ? 'rgba(255,59,48,0.40)' : 'rgba(16,185,129,0.38)';
    octx.lineWidth = 1.5;
    octx.stroke();

    octx.fillStyle = accent;
    octx.beginPath();
    octx.arc(70, 168, 5.5, 0, Math.PI * 2);
    octx.fill();

    octx.fillStyle = accent;
    octx.font = '600 22px "JetBrains Mono", monospace';
    const badgeLabel = isAlert
      ? 'ST-ELEVATION • ESCALATE V2'
      : isV2
        ? 'LEAD V2 • CHEST CONTACT'
        : 'LEAD I • SQI 100% PASS';
    octx.fillText(badgeLabel, 90, 175);

    // Crisp White BPM Readout
    const bpm = Math.round(72 + Math.sin(t * 0.9) * 2 + pulseBoost * 18);
    octx.fillStyle = '#FFFFFF';
    octx.font = '700 156px "Inter", sans-serif';
    octx.fillText(String(bpm), 38, 368);

    octx.fillStyle = 'rgba(255,255,255,0.45)';
    octx.font = '600 26px "JetBrains Mono", monospace';
    octx.fillText('BPM', 248, 322);

    const stMv = (0.04 + pulseBoost * 0.24).toFixed(2);
    octx.fillStyle = isAlert ? '#FF3B30' : 'rgba(255,255,255,0.68)';
    octx.font = '600 23px "JetBrains Mono", monospace';
    octx.fillText(`ST +${stMv}mV`, 248, 364);

    // Luminous Clinical Mint (#10B981) Live ECG Waveform
    const traceColor = isAlert ? '#FF3B30' : '#10B981';
    const drawWave = (lineW: number, alpha: number) => {
      octx.save();
      octx.strokeStyle = traceColor;
      octx.globalAlpha = alpha;
      octx.lineWidth = lineW;
      octx.lineCap = 'round';
      octx.lineJoin = 'round';
      octx.beginPath();
      for (let x = 0; x <= 440; x += 3) {
        const p = ((x / 440) * 2.0 + t * 0.85) % 1;
        let y = 0;
        if (p > 0.14 && p < 0.24) {
          y = -18 * Math.sin(((p - 0.14) / 0.1) * Math.PI);
        } else if (p >= 0.31 && p < 0.34) {
          y = 24;
        } else if (p >= 0.34 && p < 0.39) {
          y = -132 * Math.sin(((p - 0.34) / 0.05) * Math.PI);
        } else if (p >= 0.39 && p < 0.43) {
          y = 34;
        } else if (p >= 0.43 && p < 0.54) {
          y = -pulseBoost * 46 * Math.sin(((p - 0.43) / 0.11) * Math.PI);
        } else if (p >= 0.54 && p < 0.72) {
          y = -(30 + pulseBoost * 24) * Math.sin(((p - 0.54) / 0.18) * Math.PI);
        }
        const px = 36 + x;
        const py = 626 + y;
        if (x === 0) octx.moveTo(px, py);
        else octx.lineTo(px, py);
      }
      octx.stroke();
      octx.restore();
    };
    drawWave(11, 0.22);
    drawWave(5.2, 1.0);

    // Subtle divider + bottom clinical telemetry
    octx.strokeStyle = 'rgba(255,255,255,0.09)';
    octx.lineWidth = 1.5;
    octx.beginPath();
    octx.moveTo(42, 816);
    octx.lineTo(W - 42, 816);
    octx.stroke();

    octx.fillStyle = 'rgba(255,255,255,0.48)';
    octx.font = '500 21px "JetBrains Mono", monospace';
    octx.fillText('ESP32-S3 • OFFLINE', 42, 872);

    octx.fillStyle = '#FF3B30';
    octx.font = '700 23px "JetBrains Mono", monospace';
    octx.fillText('10.33 ms INT8', 42, 914);

    oledTex.needsUpdate = true;
  }
  drawOled(0);

  /* =========================================================
     5. SLEEK CAD GEOMETRY HELPERS
  ========================================================== */
  function roundedRectShape(w: number, h: number, r: number) {
    const s = new THREE.Shape();
    const x = -w / 2;
    const y = -h / 2;
    s.moveTo(x + r, y);
    s.lineTo(x + w - r, y);
    s.quadraticCurveTo(x + w, y, x + w, y + r);
    s.lineTo(x + w, y + h - r);
    s.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    s.lineTo(x + r, y + h);
    s.quadraticCurveTo(x, y + h, x, y + h - r);
    s.lineTo(x, y + r);
    s.quadraticCurveTo(x, y, x + r, y);
    return s;
  }

  function roundedRectPath(w: number, h: number, r: number) {
    const p = new THREE.Path();
    const x = -w / 2;
    const y = -h / 2;
    p.moveTo(x + r, y);
    p.lineTo(x + w - r, y);
    p.quadraticCurveTo(x + w, y, x + w, y + r);
    p.lineTo(x + w, y + h - r);
    p.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    p.lineTo(x + r, y + h);
    p.quadraticCurveTo(x, y + h, x, y + h - r);
    p.lineTo(x, y + r);
    p.quadraticCurveTo(x, y, x + r, y);
    return p;
  }

  function normalizePlanarUVs(geo: any) {
    geo.computeBoundingBox();
    const bb = geo.boundingBox;
    const sizeX = Math.max(0.0001, bb.max.x - bb.min.x);
    const sizeY = Math.max(0.0001, bb.max.y - bb.min.y);
    const pos = geo.attributes.position;
    const uv = geo.attributes.uv;
    for (let i = 0; i < pos.count; i++) {
      uv.setXY(i, (pos.getX(i) - bb.min.x) / sizeX, (pos.getY(i) - bb.min.y) / sizeY);
    }
    uv.needsUpdate = true;
    return geo;
  }

  function createRoundedPlaneGeo(w: number, h: number, r: number) {
    const shape = roundedRectShape(w, h, r);
    const geo = new THREE.ShapeGeometry(shape, 20);
    const pos = geo.attributes.position;
    const uvs = new Float32Array(pos.count * 2);
    for (let i = 0; i < pos.count; i++) {
      uvs[i * 2] = (pos.getX(i) + w / 2) / w;
      uvs[i * 2 + 1] = (pos.getY(i) + h / 2) / h;
    }
    geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    return geo;
  }

  // Sleek, Continuous Zero-Twist Elliptical Matte-Black Fluoroelastomer Strap
  function buildSleekContinuousStrapGeo() {
    const segs = 160;
    const profileSegs = 32;
    const rx = 1.62;
    const ry = 1.18;
    const positions: number[] = [];
    const uvs: number[] = [];
    const indices: number[] = [];

    for (let i = 0; i <= segs; i++) {
      const uFrac = i / segs;
      const u = uFrac * Math.PI * 2;
      const cosU = Math.cos(u);
      const sinU = Math.sin(u);
      const cx = Math.sign(cosU) * Math.pow(Math.abs(cosU), 0.94) * rx;
      const cy = Math.sign(sinU) * Math.pow(Math.abs(sinU), 0.96) * ry;

      const tx = -Math.sin(u) * rx;
      const ty = Math.cos(u) * ry;
      const tLen = Math.hypot(tx, ty) || 1;
      const nx = ty / tLen;
      const ny = -tx / tLen;

      // Executive slim taper: 0.49 at dark titanium lugs -> 0.39 at flush underside PVD clasp
      const topness = 0.5 + 0.5 * sinU;
      const halfW = 0.39 + 0.105 * Math.pow(topness, 1.3);
      const halfT = 0.068 + 0.020 * Math.pow(topness, 1.3);

      const ribZone = clamp(1 - Math.abs(sinU - 0.12) * 1.4, 0, 1);
      const ribWave = Math.sin(u * 40) * 0.0055 * ribZone;

      for (let j = 0; j <= profileSegs; j++) {
        const vFrac = j / profileSegs;
        const v = vFrac * Math.PI * 2;
        const cv = Math.cos(v);
        const sv = Math.sin(v);

        let px = Math.sign(cv) * Math.pow(Math.abs(cv), 0.50) * halfT;
        const pz = Math.sign(sv) * Math.pow(Math.abs(sv), 0.40) * halfW;

        // Subtle twin precision contour channels on outer strap
        if (cv > 0.4) {
          const grooveA = Math.exp(-Math.pow((sv - 0.55) * 9.0, 2));
          const grooveB = Math.exp(-Math.pow((sv + 0.55) * 9.0, 2));
          px -= (grooveA + grooveB) * 0.011 * clamp((cv - 0.4) / 0.6, 0, 1);
        }
        // Subtle underside skin-ventilation micro-ribs
        if (cv < -0.4 && Math.abs(sv) < 0.72) {
          px += ribWave * clamp((-cv - 0.4) / 0.6, 0, 1);
        }

        positions.push(cx + nx * px, cy + ny * px, pz);
        uvs.push(uFrac * 6, vFrac * 2);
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
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    return geo;
  }

  /* =========================================================
     6. ASSEMBLE SLEEK STEALTH ISCHA CG-01 (~46mm x 21mm x 7.5mm)
  ========================================================== */
  const rootGroup = new THREE.Group();
  scene.add(rootGroup);

  const bandBody = new THREE.Group();
  rootGroup.add(bandBody);

  const podBaseZ = 1.18;

  // --- A. CONTINUOUS MATTE-BLACK STRAP + RECESSED DARK LUGS + FLUSH DARK PVD CLASP ---
  const strapGroup = new THREE.Group();
  const strapMesh = new THREE.Mesh(buildSleekContinuousStrapGeo(), strapMat);
  strapMesh.rotation.y = Math.PI / 2;
  strapMesh.rotation.x = Math.PI / 2;
  strapGroup.add(strapMesh);

  // Recessed Dark Titanium Lug Collars + Dark Graphite Spring-Bar Pins
  [-1, 1].forEach((dir) => {
    const lugCollarGeo = new THREE.ExtrudeGeometry(roundedRectShape(0.94, 0.19, 0.05), {
      depth: 0.11,
      bevelEnabled: true,
      bevelThickness: 0.016,
      bevelSize: 0.016,
      bevelSegments: 4,
      curveSegments: 12,
    });
    lugCollarGeo.center();
    const lugCollar = new THREE.Mesh(lugCollarGeo, smokedTitaniumMat);
    lugCollar.position.set(0, dir * 1.14, podBaseZ - 0.12);
    lugCollar.rotation.x = dir * 0.50;
    strapGroup.add(lugCollar);

    const pin = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 1.00, 14), graphiteChamferMat);
    pin.rotation.z = Math.PI / 2;
    pin.position.set(0, dir * 1.14, podBaseZ - 0.13);
    strapGroup.add(pin);
  });

  // Flush Dark PVD Metallic Clasp at -Z with Micro Vermilion Inlay Line
  const claspGroup = new THREE.Group();
  claspGroup.position.set(0, 0, -1.19);

  const claspShellGeo = new THREE.ExtrudeGeometry(roundedRectShape(0.84, 0.36, 0.075), {
    depth: 0.125,
    bevelEnabled: true,
    bevelThickness: 0.018,
    bevelSize: 0.018,
    bevelSegments: 5,
    curveSegments: 16,
  });
  claspShellGeo.center();
  const claspShell = new THREE.Mesh(claspShellGeo, smokedTitaniumMat);
  claspGroup.add(claspShell);

  // Dual subtle dark graphite quick-release side pushers
  [-1, 1].forEach((side) => {
    const pusherGeo = new THREE.ExtrudeGeometry(roundedRectShape(0.06, 0.13, 0.025), {
      depth: 0.05,
      bevelEnabled: true,
      bevelThickness: 0.008,
      bevelSize: 0.008,
      bevelSegments: 3,
    });
    pusherGeo.center();
    const pusher = new THREE.Mesh(pusherGeo, graphiteChamferMat);
    pusher.position.set(side * 0.44, 0, -0.005);
    claspGroup.add(pusher);
  });

  // Signature micro vermilion inlay line on rear dark PVD clasp
  const claspInlay = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.022, 0.014), vermilionMat);
  claspInlay.position.set(0, 0, -0.078);
  claspGroup.add(claspInlay);

  // Low-profile matte-black keeper loop
  const keeperShape = roundedRectShape(0.86, 0.19, 0.045);
  keeperShape.holes.push(roundedRectPath(0.76, 0.10, 0.025));
  const keeperGeo = new THREE.ExtrudeGeometry(keeperShape, {
    depth: 0.14,
    bevelEnabled: true,
    bevelThickness: 0.010,
    bevelSize: 0.010,
    bevelSegments: 3,
  });
  keeperGeo.center();
  const keeper = new THREE.Mesh(keeperGeo, smokedTitaniumMat);
  keeper.position.set(0, 0.54, -1.11);
  keeper.rotation.x = Math.PI / 2 - 0.25;
  strapGroup.add(keeper);

  strapGroup.add(claspGroup);
  bandBody.add(strapGroup);

  // --- B. SLIM SMOKED DARK TITANIUM UNIBODY CHASSIS (~7.5mm profile) ---
  const chassisGroup = new THREE.Group();
  chassisGroup.position.set(0, 0, podBaseZ);

  const chassisShape = roundedRectShape(1.04, 2.24, 0.23);
  chassisShape.holes.push(roundedRectPath(0.92, 2.08, 0.18));
  const chassisGeo = new THREE.ExtrudeGeometry(chassisShape, {
    depth: 0.15,
    bevelEnabled: true,
    bevelThickness: 0.024,
    bevelSize: 0.022,
    bevelSegments: 6,
    curveSegments: 24,
  });
  chassisGeo.center();
  const chassis = new THREE.Mesh(chassisGeo, smokedTitaniumMat);
  chassisGroup.add(chassis);

  const midFloor = new THREE.Mesh(createRoundedPlaneGeo(0.94, 2.10, 0.18), pitchBlackMat);
  midFloor.position.z = -0.025;
  chassisGroup.add(midFloor);

  // Razor-thin Dark Brushed Graphite Chamfer Highlight (#2A303C) along outer bevel
  const chamferShape = roundedRectShape(1.084, 2.284, 0.245);
  chamferShape.holes.push(roundedRectPath(1.048, 2.248, 0.232));
  const chamferGeo = new THREE.ExtrudeGeometry(chamferShape, {
    depth: 0.012,
    bevelEnabled: true,
    bevelThickness: 0.005,
    bevelSize: 0.005,
    bevelSegments: 3,
    curveSegments: 24,
  });
  chamferGeo.center();
  const outerChamfer = new THREE.Mesh(chamferGeo, graphiteChamferMat);
  outerChamfer.position.z = 0.055;
  chassisGroup.add(outerChamfer);

  // Sleek Dark Titanium Side Dry-Electrode Bar + Single Razor-Thin Vermilion Hairline
  const sideBarGeo = new THREE.ExtrudeGeometry(roundedRectShape(0.055, 0.56, 0.025), {
    depth: 0.088,
    bevelEnabled: true,
    bevelThickness: 0.014,
    bevelSize: 0.014,
    bevelSegments: 4,
    curveSegments: 12,
  });
  sideBarGeo.center();
  const sideBtn = new THREE.Mesh(sideBarGeo, smokedTitaniumMat);
  sideBtn.position.set(0.555, 0.22, 0.0);
  chassisGroup.add(sideBtn);

  // Single razor-thin Arterial Vermilion (#FF3B30) hairline detail on side dry-electrode bar
  const btnHairline = new THREE.Mesh(new THREE.BoxGeometry(0.012, 0.44, 0.016), vermilionMat);
  btnHairline.position.set(0.594, 0.22, 0.0);
  chassisGroup.add(btnHairline);

  // Opposite-side micro acoustic equalization port
  const micPort = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.018, 0.04, 14), pitchBlackMat);
  micPort.rotation.z = Math.PI / 2;
  micPort.position.set(-0.542, -0.34, 0.0);
  chassisGroup.add(micPort);

  bandBody.add(chassisGroup);

  // --- C. ULTRA-THIN SMOKED TITANIUM BEZEL (~55% LESS BULK) + FLUSH SMOKED SAPPHIRE + OLED ---
  const frontGroup = new THREE.Group();
  frontGroup.position.set(0, 0, podBaseZ + 0.095);

  // Ultra-thin razor-sharp dark titanium bezel frame (0.048 wall thickness)
  const bezelShape = roundedRectShape(1.055, 2.255, 0.235);
  bezelShape.holes.push(roundedRectPath(0.958, 2.155, 0.195));
  const bezelGeo = new THREE.ExtrudeGeometry(bezelShape, {
    depth: 0.036,
    bevelEnabled: true,
    bevelThickness: 0.014,
    bevelSize: 0.012,
    bevelSegments: 6,
    curveSegments: 26,
  });
  bezelGeo.center();
  const bezel = new THREE.Mesh(bezelGeo, smokedTitaniumMat);
  frontGroup.add(bezel);

  // Razor-thin Dark Graphite Outer Bevel Rim (#2A303C)
  const bezelChamferShape = roundedRectShape(1.068, 2.268, 0.240);
  bezelChamferShape.holes.push(roundedRectPath(1.044, 2.244, 0.232));
  const bezelChamferGeo = new THREE.ExtrudeGeometry(bezelChamferShape, {
    depth: 0.010,
    bevelEnabled: true,
    bevelThickness: 0.004,
    bevelSize: 0.004,
    bevelSegments: 2,
    curveSegments: 24,
  });
  bezelChamferGeo.center();
  const bezelChamfer = new THREE.Mesh(bezelChamferGeo, graphiteChamferMat);
  bezelChamfer.position.z = 0.022;
  frontGroup.add(bezelChamfer);

  // Pitch-black OLED well + flush edge-to-edge OLED screen
  const oledBack = new THREE.Mesh(createRoundedPlaneGeo(0.965, 2.16, 0.195), pitchBlackMat);
  oledBack.position.z = 0.008;
  frontGroup.add(oledBack);

  const screenMesh = new THREE.Mesh(
    createRoundedPlaneGeo(0.946, 2.14, 0.188),
    new THREE.MeshBasicMaterial({ map: oledTex })
  );
  screenMesh.position.z = 0.018;
  frontGroup.add(screenMesh);

  // Flush Dark Smoked Sapphire Glass (#06080D, controlled specular — zero milky white glare)
  const glassShape = roundedRectShape(0.968, 2.164, 0.196);
  const glassGeo = new THREE.ExtrudeGeometry(glassShape, {
    depth: 0.008,
    bevelEnabled: true,
    bevelThickness: 0.012,
    bevelSize: 0.010,
    bevelSegments: 5,
    curveSegments: 24,
  });
  glassGeo.center();
  const glassMesh = new THREE.Mesh(
    glassGeo,
    new THREE.MeshPhysicalMaterial({
      color: 0x06080d,
      transparent: true,
      opacity: 0.24,
      roughness: 0.06,
      metalness: 0.04,
      clearcoat: 1.0,
      clearcoatRoughness: 0.08,
      reflectivity: 0.85,
      envMapIntensity: 0.72,
      depthWrite: false,
    })
  );
  glassMesh.position.z = 0.030;
  frontGroup.add(glassMesh);

  bandBody.add(frontGroup);

  // --- D. STEALTH EXPLODABLE INTERIOR (MATTE-BLACK PCB + GUNMETAL RF SHIELD + DARK LIPO) ---
  const pcbGroup = new THREE.Group();
  pcbGroup.position.set(0, 0, podBaseZ);

  const pcbGeo = new THREE.ExtrudeGeometry(roundedRectShape(0.88, 1.98, 0.16), {
    depth: 0.040,
    bevelEnabled: true,
    bevelThickness: 0.006,
    bevelSize: 0.006,
    bevelSegments: 2,
    curveSegments: 16,
  });
  pcbGeo.center();
  normalizePlanarUVs(pcbGeo);
  const pcbBoard = new THREE.Mesh(
    pcbGeo,
    new THREE.MeshStandardMaterial({
      map: pcbTex,
      metalness: 0.28,
      roughness: 0.52,
    })
  );
  pcbGroup.add(pcbBoard);

  // Dark Gunmetal ESP32-S3 RF Shield Can
  const rfShieldGeo = new THREE.ExtrudeGeometry(roundedRectShape(0.60, 0.64, 0.036), {
    depth: 0.068,
    bevelEnabled: true,
    bevelThickness: 0.009,
    bevelSize: 0.009,
    bevelSegments: 3,
  });
  rfShieldGeo.center();
  normalizePlanarUVs(rfShieldGeo);
  const rfShield = new THREE.Mesh(
    rfShieldGeo,
    new THREE.MeshStandardMaterial({
      map: rfShieldTex,
      metalness: 0.84,
      roughness: 0.28,
      envMapIntensity: 0.65,
    })
  );
  rfShield.position.set(0, 0.36, 0.056);
  pcbGroup.add(rfShield);

  // Ceramic BLE Antenna
  const bleAnt = new THREE.Mesh(
    new THREE.BoxGeometry(0.25, 0.075, 0.042),
    new THREE.MeshStandardMaterial({ color: 0x323744, metalness: 0.2, roughness: 0.45 })
  );
  bleAnt.position.set(0, 0.81, 0.042);
  pcbGroup.add(bleAnt);

  // ECG AFE QFN-32 IC + Fine Gold Pads
  const afeIc = new THREE.Mesh(
    new THREE.BoxGeometry(0.28, 0.28, 0.038),
    new THREE.MeshStandardMaterial({ color: 0x0b0d12, metalness: 0.2, roughness: 0.5 })
  );
  afeIc.position.set(-0.14, -0.26, 0.042);
  pcbGroup.add(afeIc);

  for (let i = -2; i <= 2; i++) {
    const padX = new THREE.Mesh(new THREE.BoxGeometry(0.020, 0.33, 0.016), matteGoldMat);
    padX.position.set(-0.14 + i * 0.052, -0.26, 0.028);
    pcbGroup.add(padX);
    const padY = new THREE.Mesh(new THREE.BoxGeometry(0.33, 0.020, 0.016), matteGoldMat);
    padY.position.set(-0.14, -0.26 + i * 0.052, 0.028);
    pcbGroup.add(padY);
  }

  // Quartz Crystal & SMD Components
  const xtal = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.088, 0.034), graphiteChamferMat);
  xtal.position.set(0.21, -0.22, 0.040);
  pcbGroup.add(xtal);

  const smdBodyMat = new THREE.MeshStandardMaterial({ color: 0x4a3826, metalness: 0.18, roughness: 0.45 });
  for (let i = 0; i < 6; i++) {
    const sx = -0.30 + i * 0.12;
    const sy = -0.64;
    const body = new THREE.Mesh(new THREE.BoxGeometry(0.050, 0.028, 0.022), smdBodyMat);
    body.position.set(sx, sy, 0.034);
    pcbGroup.add(body);
    const cap = new THREE.Mesh(new THREE.BoxGeometry(0.066, 0.026, 0.020), matteGoldMat);
    cap.position.set(sx, sy, 0.032);
    pcbGroup.add(cap);
  }

  // Dark Copper FPC Flex Ribbon
  const fpcCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0.72, 0.03),
    new THREE.Vector3(0, 0.87, 0.08),
    new THREE.Vector3(0, 0.93, 0.14),
  ]);
  const fpcRibbon = new THREE.Mesh(new THREE.TubeGeometry(fpcCurve, 12, 0.020, 6, false), darkCopperFlexMat);
  fpcRibbon.scale.set(5.5, 1.0, 0.22);
  pcbGroup.add(fpcRibbon);

  // 4 Dark Titanium M1.2 Micro-Screws
  [
    [-0.34, 0.84],
    [0.34, 0.84],
    [-0.34, -0.84],
    [0.34, -0.84],
  ].forEach(([sx, sy]) => {
    const screw = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 0.028, 12), graphiteChamferMat);
    screw.rotation.x = Math.PI / 2;
    screw.position.set(sx, sy, 0.035);
    pcbGroup.add(screw);
  });

  bandBody.add(pcbGroup);

  // Dark Matte LiPo Cell + Dark LRA Haptic Motor
  const batteryGroup = new THREE.Group();
  batteryGroup.position.set(0, 0, podBaseZ - 0.03);

  const batteryGeo = new THREE.ExtrudeGeometry(roundedRectShape(0.72, 1.12, 0.07), {
    depth: 0.068,
    bevelEnabled: true,
    bevelThickness: 0.012,
    bevelSize: 0.012,
    bevelSegments: 3,
  });
  batteryGeo.center();
  normalizePlanarUVs(batteryGeo);
  const batteryPack = new THREE.Mesh(
    batteryGeo,
    new THREE.MeshStandardMaterial({
      map: batteryTex,
      metalness: 0.45,
      roughness: 0.42,
      envMapIntensity: 0.45,
    })
  );
  batteryPack.position.set(0, 0.24, 0);
  batteryGroup.add(batteryPack);

  const lraMotor = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.22, 0.056, 28), smokedTitaniumMat);
  lraMotor.rotation.x = Math.PI / 2;
  lraMotor.position.set(0, -0.62, 0);
  batteryGroup.add(lraMotor);
  const lraRing = new THREE.Mesh(new THREE.TorusGeometry(0.16, 0.012, 10, 28), darkCopperFlexMat);
  lraRing.position.set(0, -0.62, 0.028);
  batteryGroup.add(lraRing);

  bandBody.add(batteryGroup);

  // --- E. STEALTH REAR V2 PLATE (#242933 SMOKED-316L + MAX30102 + 3 MATTE-GOLD POGO PINS) ---
  const rearGroup = new THREE.Group();
  rearGroup.position.set(0, 0, podBaseZ - 0.10);

  const casebackGeo = new THREE.ExtrudeGeometry(roundedRectShape(1.00, 2.18, 0.22), {
    depth: 0.036,
    bevelEnabled: true,
    bevelThickness: 0.018,
    bevelSize: 0.016,
    bevelSegments: 5,
    curveSegments: 24,
  });
  casebackGeo.center();
  const caseback = new THREE.Mesh(casebackGeo, ceramicBackMat);
  rearGroup.add(caseback);

  const etchedDisc = new THREE.Mesh(
    new THREE.CircleGeometry(0.46, 48),
    new THREE.MeshBasicMaterial({ map: casebackTex, transparent: true, opacity: 0.88 })
  );
  etchedDisc.rotation.y = Math.PI;
  etchedDisc.position.set(0, 0.14, -0.038);
  rearGroup.add(etchedDisc);

  // Dark Brushed Smoked-316L Concentric V2 Chest Electrode Ring (#242933)
  const v2Profile = [
    new THREE.Vector2(0.435, 0.0),
    new THREE.Vector2(0.425, 0.048),
    new THREE.Vector2(0.392, 0.072),
    new THREE.Vector2(0.328, 0.068),
    new THREE.Vector2(0.300, 0.042),
    new THREE.Vector2(0.292, 0.0),
  ];
  const v2RingGeo = new THREE.LatheGeometry(v2Profile, 64);
  v2RingGeo.rotateX(-Math.PI / 2);
  v2RingGeo.computeVertexNormals();
  const v2Ring = new THREE.Mesh(v2RingGeo, smokedV2SteelMat);
  v2Ring.position.set(0, 0.14, -0.034);
  rearGroup.add(v2Ring);

  // Subtle Dark Graphite Outer Reference Arcs
  [-1, 1].forEach((dir) => {
    const arcGeo = new THREE.TorusGeometry(0.515, 0.020, 12, 28, Math.PI * 0.40);
    const arc = new THREE.Mesh(arcGeo, graphiteChamferMat);
    arc.position.set(0, 0.14, -0.038);
    arc.rotation.z = dir === 1 ? Math.PI * 0.30 : -Math.PI * 0.70;
    rearGroup.add(arc);
  });

  // Dark Recessed MAX30102 Optical PPG Window + Crisp Subtle Mint & Vermilion Micro-LED Emitters
  const ppgWell = new THREE.Mesh(new THREE.CylinderGeometry(0.282, 0.282, 0.024, 36), pitchBlackMat);
  ppgWell.rotation.x = Math.PI / 2;
  ppgWell.position.set(0, 0.14, -0.044);
  rearGroup.add(ppgWell);

  const ppgBaffle = new THREE.Mesh(new THREE.BoxGeometry(0.38, 0.018, 0.018), smokedTitaniumMat);
  ppgBaffle.position.set(0, 0.14, -0.056);
  rearGroup.add(ppgBaffle);

  const ppgLedMint = new THREE.Mesh(new THREE.BoxGeometry(0.075, 0.048, 0.016), mintGlowMat);
  ppgLedMint.position.set(-0.072, 0.21, -0.058);
  rearGroup.add(ppgLedMint);

  const ppgLedRed = new THREE.Mesh(new THREE.BoxGeometry(0.075, 0.048, 0.016), vermilionMat);
  ppgLedRed.position.set(0.072, 0.21, -0.058);
  rearGroup.add(ppgLedRed);

  const ppgPhotoDie = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.075, 0.014), siliconDieMat);
  ppgPhotoDie.position.set(0, 0.055, -0.058);
  rearGroup.add(ppgPhotoDie);

  // Flush Dark Smoked Sapphire Optical Dome
  const ppgDome = new THREE.Mesh(
    new THREE.SphereGeometry(0.54, 36, 18, 0, Math.PI * 2, 0, 0.54),
    new THREE.MeshPhysicalMaterial({
      color: 0x06080d,
      transparent: true,
      opacity: 0.28,
      roughness: 0.05,
      metalness: 0.04,
      clearcoat: 1.0,
      clearcoatRoughness: 0.08,
      reflectivity: 0.85,
      envMapIntensity: 0.72,
      depthWrite: false,
    })
  );
  ppgDome.rotation.x = -Math.PI / 2;
  ppgDome.position.set(0, 0.14, 0.422);
  rearGroup.add(ppgDome);

  // 3 Small Recessed Matte-Gold Pogo Pins
  const dockRecessGeo = new THREE.ExtrudeGeometry(roundedRectShape(0.48, 0.16, 0.075), {
    depth: 0.020,
    bevelEnabled: false,
    curveSegments: 14,
  });
  dockRecessGeo.center();
  const dockRecess = new THREE.Mesh(dockRecessGeo, pitchBlackMat);
  dockRecess.position.set(0, -0.76, -0.036);
  rearGroup.add(dockRecess);

  for (let i = -1; i <= 1; i++) {
    const px = i * 0.135;
    const collar = new THREE.Mesh(new THREE.CylinderGeometry(0.036, 0.036, 0.022, 16), smokedTitaniumMat);
    collar.rotation.x = Math.PI / 2;
    collar.position.set(px, -0.76, -0.040);
    rearGroup.add(collar);

    const pogo = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.036, 16), matteGoldMat);
    pogo.rotation.x = Math.PI / 2;
    pogo.position.set(px, -0.76, -0.046);
    rearGroup.add(pogo);
  }

  bandBody.add(rearGroup);

  /* =========================================================
     7. POST-INTRO 3D ENTRANCE + 4-BEAT SCROLL CHOREOGRAPHY
  ========================================================== */
  let introActive = false;
  let introElapsed = 0;
  hooks.setRiseTrigger(() => {
    introActive = true;
    introElapsed = 0;
  });

  let dragging = false;
  let lastX = 0;
  let lastY = 0;
  let userRotY = 0;
  let userRotX = 0;
  let velRotY = 0;
  let velRotX = 0;

  canvas.style.cursor = 'grab';
  canvas.addEventListener('pointerdown', (e) => {
    dragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
    velRotY = 0;
    velRotX = 0;
    canvas.style.cursor = 'grabbing';
  });
  window.addEventListener(
    'pointermove',
    (e) => {
      if (!dragging) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      velRotY = dx * 0.0085;
      velRotX = dy * 0.006;
      userRotY += velRotY;
      userRotX = clamp(userRotX + velRotX, -0.85, 0.85);
    },
    { passive: true }
  );
  window.addEventListener('pointerup', () => {
    dragging = false;
    canvas.style.cursor = 'grab';
  });

  const dockBtns = Array.from(document.querySelectorAll('#hero-dock [data-mode]')) as HTMLElement[];
  function setMode(next: string) {
    activeMode = next;
    userRotY = 0;
    userRotX = 0;
    velRotY = 0;
    velRotX = 0;
    dockBtns.forEach((b) => {
      b.classList.toggle('is-active', b.dataset.mode === next);
    });
    drawOled(oledPhase);
  }
  dockBtns.forEach((b) => b.addEventListener('click', () => setMode(b.dataset.mode || 'wrist')));

  const pulseBtn = document.getElementById('btn-hero-pulse');
  if (pulseBtn) {
    pulseBtn.addEventListener('click', () => {
      pulseBoost = 1;
      hooks.triggerHeroShockwave();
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
  const orbitalRing = document.querySelector('#hero-depth-stage .hero-orbital-ring') as HTMLElement | null;
  const heroLine1 = document.getElementById('hero-line-1');
  const heroLine2 = document.getElementById('hero-line-2');
  const ptr = { x: 0, y: 0, tx: 0, ty: 0 };
  window.addEventListener(
    'pointermove',
    (e) => {
      ptr.tx = (e.clientX / Math.max(1, window.innerWidth)) * 2 - 1;
      ptr.ty = (e.clientY / Math.max(1, window.innerHeight)) * 2 - 1;
    },
    { passive: true }
  );

  function resize() {
    const w = canvas!.clientWidth || window.innerWidth;
    const h = canvas!.clientHeight || window.innerHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / Math.max(1, h);
    camera.updateProjectionMatrix();
  }
  resize();
  window.addEventListener('resize', resize, { passive: true });

  const easeOutCubic = (t: number) => 1 - Math.pow(1 - clamp(t, 0, 1), 3);
  const easeInOutCubic = (t: number) => {
    const x = clamp(t, 0, 1);
    return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
  };

  let prev = performance.now();
  let oledAcc = 0;
  let curX = 0;
  let curY = -4.6;
  let curScale = 0.77;
  let curRotY = 0;
  let curRotX = -1.28;
  let curRotZ = 0;
  let explode = 0;

  function animate(now: number) {
    requestAnimationFrame(animate);
    const dt = Math.min(0.05, (now - prev) / 1000);
    prev = now;
    if (!visible) return;

    if (introActive && introElapsed < 3.0) {
      introElapsed += dt;
    }
    pulseBoost = Math.max(0, pulseBoost - dt * 1.25);

    if (!dragging && (Math.abs(velRotY) > 0.0001 || Math.abs(velRotX) > 0.0001)) {
      userRotY += velRotY;
      userRotX = clamp(userRotX + velRotX, -0.85, 0.85);
      const dragDamp = Math.exp(-6.5 * dt);
      velRotY *= dragDamp;
      velRotX *= dragDamp;
    }

    oledAcc += dt;
    if (oledAcc > 0.05) {
      oledAcc = 0;
      oledPhase += 0.05;
      drawOled(oledPhase);
    }

    const rect = hero!.getBoundingClientRect();
    const maxScroll = Math.max(1, hero!.offsetHeight - window.innerHeight);
    const sp = clamp(-rect.top / maxScroll, 0, 1);

    let beat = 0;
    if (sp > 0.76) beat = 3;
    else if (sp > 0.48) beat = 2;
    else if (sp > 0.22) beat = 1;

    beatPanels.forEach((p, idx) => p.classList.toggle('active', idx === beat));

    // Preserve existing WRIST TO / CHEST V2 parallax & scroll split untouched
    ptr.x = lerp(ptr.x, ptr.tx, 1 - Math.exp(-5 * dt));
    ptr.y = lerp(ptr.y, ptr.ty, 1 - Math.exp(-5 * dt));
    const titleOut = smoothstep(0.01, 0.24, sp);
    if (depthStage) {
      depthStage.style.opacity = (1 - titleOut).toFixed(3);
    }
    if (orbitalRing) {
      const ringScale = 1 + titleOut * 0.34;
      const ringRot = now * 0.006 + sp * 180;
      orbitalRing.style.transform = `translate(-50%, -50%) scale(${ringScale.toFixed(3)}) rotate(${ringRot.toFixed(1)}deg)`;
    }
    if (heroLine1 && heroLine2) {
      const splitX = titleOut * 230;
      const scaleT = 1 + titleOut * 0.14;
      const blurPx = titleOut * 9;
      const l1x = -ptr.x * 34 - splitX;
      const l2x = ptr.x * 34 + splitX;
      const ly = -ptr.y * 14 - titleOut * 42;
      heroLine1.style.transform = `translate3d(${l1x.toFixed(1)}px, ${ly.toFixed(1)}px, 0) scale(${scaleT.toFixed(3)})`;
      heroLine2.style.transform = `translate3d(${l2x.toFixed(1)}px, ${(ly * 1.18).toFixed(1)}px, 0) scale(${scaleT.toFixed(3)})`;
      heroLine1.style.filter = blurPx > 0.2 ? `blur(${blurPx.toFixed(1)}px)` : '';
      heroLine2.style.filter = blurPx > 0.2 ? `blur(${blurPx.toFixed(1)}px)` : '';
    }

    const isMobile = window.innerWidth < 1024;
    const rtlSign = document.documentElement.dir === 'rtl' ? -1 : 1;

    // Existing Beat 0 resting hero pose
    const b0Scale = isMobile ? 0.60 : 0.77;
    const b0RotY = -0.26 * rtlSign + ptr.x * 0.08;
    const b0RotX = 0.14 + ptr.y * 0.05;
    const b0RotZ = -Math.PI / 4;

    let tx = 0;
    let ty = 0;
    let ts = b0Scale;
    let tRotY = b0RotY;
    let tRotX = b0RotX;
    let tRotZ = b0RotZ;
    let tExplode = 0;
    let lightSweepX = 5.8;
    let lightSweepY = 7.2;

    const inPostIntro = introActive && introElapsed < 2.6 && sp < 0.02;

    if (inPostIntro) {
      // 1. Automatic Post-Intro Band Entrance (0.0s -> 2.6s)
      if (introElapsed < 1.35) {
        // Bottom-Edge Peek & Ascent (0.0s -> 1.35s)
        const pA = easeOutCubic(introElapsed / 1.35);
        tx = 0;
        ty = lerp(-4.6, 0.05, pA);
        ts = b0Scale;
        tRotX = lerp(-1.28, 0.04, pA);
        tRotY = 0;
        tRotZ = 0;
        lightSweepX = lerp(-4.5, 5.2, pA);
        lightSweepY = lerp(2.5, 7.6, pA);
      } else if (introElapsed < 1.85) {
        // Center Poise & Specular Key-Light Sweep (1.35s -> 1.85s)
        const pHold = (introElapsed - 1.35) / 0.50;
        tx = 0;
        ty = 0.05;
        ts = b0Scale;
        tRotX = 0.04;
        tRotY = 0;
        tRotZ = 0;
        lightSweepX = lerp(-5.5, 6.2, pHold);
        lightSweepY = lerp(4.8, 7.8, Math.sin(pHold * Math.PI));
      } else {
        // Ease into Existing Beat 0 Pose (1.85s -> 2.6s)
        const pEase = easeInOutCubic((introElapsed - 1.85) / 0.75);
        tx = 0;
        ty = lerp(0.05, 0, pEase);
        ts = b0Scale;
        tRotX = lerp(0.04, b0RotX, pEase);
        tRotY = lerp(0, b0RotY, pEase);
        tRotZ = lerp(0, b0RotZ, pEase);
        lightSweepX = 5.8;
        lightSweepY = 7.2;
      }

      curX = tx;
      curY = ty;
      curScale = ts;
      curRotY = tRotY;
      curRotX = tRotX;
      curRotZ = tRotZ;
    } else {
      // 2. Scroll-Driven 3D Band Choreography (sp: 0.00 -> 1.00)
      const t01 = smoothstep(0.18, 0.44, sp);  // Beat 0 -> Beat 1 Diagonal Macro Close-Up
      const t12a = smoothstep(0.48, 0.60, sp); // Beat 1 -> Midpoint Flip Pass through center
      const t12b = smoothstep(0.60, 0.74, sp); // Midpoint -> Beat 2 Rear V2 Reveal
      const t23 = smoothstep(0.76, 0.92, sp);  // Beat 2 -> Beat 3 Centered Upright 360° Showcase

      // Beat 1: Dramatic Diagonal Macro Close-Up (~1.42x of Beat 0)
      const x1 = isMobile ? 0 : 1.32 * rtlSign;
      const y1 = isMobile ? -0.10 : -0.18;
      const s1 = isMobile ? b0Scale * 1.24 : b0Scale * 1.42;
      const rx1 = 0.34;
      const ry1 = -0.66 * rtlSign;
      const rz1 = -0.28 * rtlSign;

      // Midpoint 180° Flip Pass (gliding gracefully through center)
      const xm = 0;
      const ym = -0.04;
      const sm = b0Scale * 1.16;
      const rxm = 0.06;
      const rym = (Math.PI * 0.5) * rtlSign;
      const rzm = 0.04 * rtlSign;

      // Beat 2: Rear V2 & Clasp Reveal (~1.15x of Beat 0, positioned cleanly opposite Beat 2 copy)
      const x2 = isMobile ? 0 : -1.35 * rtlSign;
      const y2 = isMobile ? 0.08 : -0.02;
      const s2 = isMobile ? b0Scale * 1.08 : b0Scale * 1.15;
      const rx2 = -0.20;
      const ry2 = (Math.PI - 0.36) * rtlSign;
      const rz2 = 0.32 * rtlSign;

      // Beat 3: Centered Upright 360° Showcase
      const x3 = 0;
      const y3 = 0.24;
      const s3 = isMobile ? 0.60 : 0.76;
      const rx3 = 0.06;
      const ry3 = 0;
      const rz3 = 0;

      tx = lerp(lerp(lerp(lerp(0, x1, t01), xm, t12a), x2, t12b), x3, t23);
      ty = lerp(lerp(lerp(lerp(0, y1, t01), ym, t12a), y2, t12b), y3, t23) + Math.sin(now * 0.0016) * 0.05;
      ts = lerp(lerp(lerp(lerp(b0Scale, s1, t01), sm, t12a), s2, t12b), s3, t23);
      tRotX = lerp(lerp(lerp(lerp(b0RotX, rx1, t01), rxm, t12a), rx2, t12b), rx3, t23);
      tRotY = lerp(lerp(lerp(lerp(b0RotY, ry1, t01), rym, t12a), ry2, t12b), ry3, t23);
      tRotZ = lerp(lerp(lerp(lerp(b0RotZ, rz1, t01), rzm, t12a), rz2, t12b), rz3, t23);

      // Gentle directional key-light sweep across the brushed 316L bezel during Beat 1 macro
      const macroSweep = smoothstep(0.22, 0.48, sp);
      lightSweepX = lerp(5.8, -4.6, Math.sin(macroSweep * Math.PI));
      lightSweepY = lerp(7.2, 4.4, Math.sin(macroSweep * Math.PI));

      // Keep all existing dock & button overrides (Wrist, V2 Flip, X-Ray) working seamlessly
      if (beat === 0 || beat === 3) {
        if (activeMode === 'v2') {
          tRotY = Math.PI - 0.32;
          tRotX = -0.12;
          tRotZ = 0.14;
        } else if (activeMode === 'xray') {
          tRotY = -0.76;
          tRotX = 0.24;
          tRotZ = -0.18;
          tExplode = 1;
        }
      }

      const k = 1 - Math.exp(-6.5 * dt);
      curX = lerp(curX, tx, k);
      curY = lerp(curY, ty, k);
      curScale = lerp(curScale, ts, k);
      curRotY = lerp(curRotY, tRotY + userRotY, k);
      curRotX = lerp(curRotX, tRotX + userRotX, k);
      curRotZ = lerp(curRotZ, tRotZ, k);
    }

    const kLight = 1 - Math.exp(-6.5 * dt);
    explode = lerp(explode, tExplode, kLight);
    keyGrazingRim.position.x = lerp(keyGrazingRim.position.x, lightSweepX, kLight);
    keyGrazingRim.position.y = lerp(keyGrazingRim.position.y, lightSweepY, kLight);

    rootGroup.position.set(curX, curY, 0);
    rootGroup.scale.setScalar(curScale);
    rootGroup.rotation.set(curRotX, curRotY, curRotZ);

    // 4-Layer Stealth Exploded Interior Offsets
    frontGroup.position.z = podBaseZ + 0.095 + explode * 0.96;
    pcbGroup.position.z = podBaseZ + explode * 0.44;
    batteryGroup.position.z = podBaseZ - 0.03 - explode * 0.14;
    rearGroup.position.z = podBaseZ - 0.10 - explode * 0.68;

    midFloor.visible = explode < 0.12;
    strapMat.transparent = explode > 0.04;
    strapMat.opacity = 1 - explode * 0.68;

    mintGlowMat.emissiveIntensity = 1.05 + 0.75 * Math.abs(Math.sin(now * 0.0042)) + pulseBoost * 1.2;
    vermilionMat.emissiveIntensity = 0.50 + pulseBoost * 0.95;
    pulseLight.intensity = pulseBoost * 1.4;

    renderer.render(scene, camera);
  }
  requestAnimationFrame(animate);
}
