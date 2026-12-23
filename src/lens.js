// ---- PBRT lens parsing -----------------------------------------------------
function lensLabel(text, index) {
  const first = text.split('\n').map(l => l.trim()).find(l => l.startsWith('#')) || `lens ${index}`;
  const title = first.replace(/^#\s*/, '').replace(/"/g, '').trim();
  const scaled = text.match(/Scaled to ([\d.]+) mm/i);
  return `${index + 1}. ${title}${scaled ? ` (scaled to ${scaled[1]} mm)` : ''}`;
}

// ---- Lens prescription in ".fx" form ---------------------------------------
// One surface per row: radius  thickness  material  [index  vno]  semi-aperture  [ry]
// "air" rows and the "IRIS" (aperture stop) row have no index / Abbe number. Material names
// are ignored; the Abbe number is kept (written as the 5th column of the PBRT format, see dispersedIndex). A thickness written "a/b/c" (zoom positions) uses the first
// value. "#!scale k" scales every length. Other "#" lines and "//" tails are comments; the
// first comment line becomes the title. Returns the lens in the PBRT format parsePBRTLens reads.
function fxToPBRT(text, fallbackTitle = 'uploaded lens') {
  let title = '';
  let scale = 1;
  const rows = [];
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.split('//')[0].split('#')[0].trim();
    if (!line) continue;
    if (line.startsWith('#')) {
      const directive = line.match(/^#!\s*scale\s+([-+\d.eE]+)/i);
      if (directive) scale = Number(directive[1]);
      else if (!title && !/^#\s*(EFL|FOV)\b/i.test(line)) title = line.replace(/^#\s*/, '');
      continue;
    }
    const tok = line.split(/\s+/);
    if (tok.length < 4) continue;
    const radius = parseFloat(tok[0]);
    const thickness = parseFloat(tok[1]);     // "a/b/c" zoom positions: the first
    const matl = tok[2].toLowerCase();
    const nums = tok.slice(3).map(Number);
    if (!Number.isFinite(radius) || !Number.isFinite(thickness) || nums.some(Number.isNaN)) {
      throw new Error(`cannot read row "${line}"`);
    }
    let n, sa, vno = 0;
    if (matl === 'air' || matl === 'iris') {
      n = 1;
      sa = nums[0];
    } else if (nums.length >= 3) {
      [n, vno, sa] = nums;         // index, vno, semi-aperture, [ry]
    } else {
      throw new Error(`row "${line}" needs index, vno and semi-aperture`);
    }
    if (!(sa > 0)) throw new Error(`row "${line}" has no semi-aperture`);
    rows.push({ iris: matl === 'iris', radius, thickness, n, vno: vno > 0 ? vno : 0, sa });
  }
  if (!rows.length) throw new Error('no surface rows found');
  if (!rows.some(r => r.iris)) throw new Error('no IRIS row (aperture stop)');
  if (!(scale > 0)) throw new Error('bad #!scale');
  const fmt = v => +v.toPrecision(8);
  const lines = rows.map(r => r.iris
    ? `0 ${fmt(r.thickness * scale)} 0 ${fmt(2 * r.sa * scale)}`
    : `${fmt(r.radius * scale)} ${fmt(r.thickness * scale)} ${fmt(r.n)} ${fmt(2 * r.sa * scale)}${r.vno ? ` ${fmt(r.vno)}` : ''}`);
  const name = (title || fallbackTitle).replace(/[#<>&"]/g, '');
  const header = `# ${name}${scale !== 1 ? ` (scale ${scale})` : ''}`;
  return [header, '# radius thickness N aperture [Abbe number]', ...lines].join('\n') + '\n';
}

// Focal length of a lens that sees `fovDeg` across the sensor height (a full-frame 70 degrees: 17.1 mm)
const fovFocalLength = fovDeg => SENSOR_HEIGHT / 2 / Math.tan(fovDeg * Math.PI / 360);

// targetFocal > 0 scales the whole lens (radii, thicknesses, apertures) to that focal length; the optics are
// the same, so ghosts keep their shapes and the f-number, only the field of view changes
function parsePBRTLens(datText, targetFocal = 0) {
  const LENS = [];                 // [radius, thicknessToNext, n, semiAperture, Abbe number (0: none)]
  let IRIS_IDX = -1;

  for (const rawLine of datText.split('\n')) {
    const line = rawLine.split('#')[0].trim();
    if (!line) continue;
    // "air" is accepted as a refractive index of 1
    const vals = line.split(/\s+/).map(tok => (tok.toLowerCase() === 'air' ? 1 : Number(tok)));
    if (vals.length < 4 || vals.some(Number.isNaN)) continue;

    const [radius, thickness, rawIOR, apertureDiam, vno = 0] = vals;   // optional 5th column: Abbe number
    const semiAperture = apertureDiam * 0.5;
    if (radius === 0 && rawIOR === 0) {
      IRIS_IDX = LENS.length;
      LENS.push([1e4, thickness, 1.0, semiAperture, 0]);
    } else {
      LENS.push([radius === 0 ? 1e6 : radius, thickness, rawIOR === 0 ? 1.0 : rawIOR, semiAperture, rawIOR > 1.0001 && vno > 0 ? vno : 0]);
    }
  }
  if (IRIS_IDX < 0) throw new Error('lens has no aperture stop (row with radius 0 and n 0)');

  // Paraxial marginal ray (y = 1, u = 0) -> back focal distance and focal length
  let y = 1.0, u = 0.0, n1 = 1.0;
  for (let k = 0; k < LENS.length; k++) {
    const [R, thickness, n2] = LENS[k];
    if (k !== IRIS_IDX) {
      const power = Math.abs(R) < 1e5 ? (n2 - n1) / R : 0;
      u = (n1 * u - y * power) / n2;
    }
    if (k < LENS.length - 1) y += thickness * u;
    n1 = n2;
  }
  let BFD = -y / u;
  let FOCAL_LENGTH = -1.0 / u;
  if (targetFocal > 0) {
    const s = targetFocal / FOCAL_LENGTH;
    for (const surf of LENS) {
      if (Math.abs(surf[0]) < 1e5) surf[0] *= s;   // flat surfaces and the stop keep their placeholder radius
      surf[1] *= s;
      surf[3] *= s;
    }
    BFD *= s;
    FOCAL_LENGTH = targetFocal;
  }
  LENS[LENS.length - 1][1] = BFD;  // sensor sits at the paraxial focus (object at infinity)

  return { LENS, IRIS_IDX, FOCAL_LENGTH, BFD };
}

// z offset of a spherical surface of radius R at height h from its vertex (hemisphere if h >= |R|)
function sphereSag(R, h) {
  if (Math.abs(R) > 1e5) return 0;
  return R - Math.sign(R) * Math.sqrt(Math.max(0, R * R - h * h));
}

// Index at wavelength wl for a material of index n (air stays 1). Without an Abbe number: a Cauchy-like model with
// a fixed dispersion (n at 550 nm; equivalent to V = 49.5 for every glass). With one (V > 0): n(l) = A + B / l^2 with
// B from nF - nC = (nd - 1) / V and A from n = nd at the d line. Both are linear in 1 / l^2, so the colour images of a
// ghost stay evenly spaced in the order of the wavelengths.
function dispersedIndex(n, wl, V = 0) {
  if (!(n > 1.0001)) return 1;
  if (!(V > 0)) return n + (n - 1) * 0.035 * ((550 / wl) ** 2 - 1);
  const B = ((n - 1) / V) / (1 / (ABBE_F_NM * ABBE_F_NM) - 1 / (ABBE_C_NM * ABBE_C_NM));
  return n + B * (1 / (wl * wl) - 1 / (ABBE_D_NM * ABBE_D_NM));
}

// ---- Model: geometry, dispersion, ghost enumeration ------------------------
function buildLensModel(datText, index, targetFocal = 0, nch = 3, useAbbe = false) {
  const { LENS, IRIS_IDX, FOCAL_LENGTH } = parsePBRTLens(datText, targetFocal);
  const NUM_SURFACES = LENS.length;
  if (NUM_SURFACES > MAX_SURFACES_EXT) throw new Error(`lens has ${NUM_SURFACES} surfaces (max ${MAX_SURFACES_EXT})`);

  const Z_POS = [0];
  for (let k = 0; k < NUM_SURFACES; k++) Z_POS.push(Z_POS[k] + LENS[k][1]);

  // Dispersion-adjusted index per [channel][surface]; ABBE: the Abbe number of each surface's glass (0: the default model)
  const CH = CHANNEL_SETS[nch];
  const ABBE = LENS.map(s => (useAbbe ? s[4] : 0));
  const IOR = CH.wl.map(wl => LENS.map((s, k) => dispersedIndex(s[2], wl, ABBE[k])));

  // Per-surface quarter-wave design wavelength
  const coatLambda0 = LENS.map((_, k) => COAT_LAMBDA0_NM + COAT_SPREAD_NM * Math.sin(2.39996 * (k + 1)));

  // Every two-reflection ghost (i < j), skipping the stop
  const ghosts = [];
  for (let i = 0; i < NUM_SURFACES; i++) {
    if (i === IRIS_IDX) continue;
    for (let j = i + 1; j < NUM_SURFACES; j++) {
      if (j === IRIS_IDX) continue;
      ghosts.push([i, j]);
    }
  }

  // Packed step list per ghost: bits 0..7 surface, bit 8 reversed, bit 9 reflect
  const GHOST_STEPS = ghosts.map(([i, j]) => {
    const seq = [];
    for (let k = 0; k <= j; k++) seq.push(k | (k === j ? 2 << 8 : 0));
    for (let k = j - 1; k >= i; k--) seq.push(k | (k === i ? 3 << 8 : 1 << 8));
    for (let k = i + 1; k < NUM_SURFACES; k++) seq.push(k);
    if (seq.length + 1 > STEP_STRIDE_EXT) throw new Error(`ghost needs ${seq.length} steps (max ${STEP_STRIDE_EXT - 1})`);
    return seq;
  });
  // Lenses beyond the usual limits get the compute kernels with bigger tables (slower: see optics.js)
  const EXT = NUM_SURFACES > MAX_SURFACES || GHOST_STEPS.some(seq => seq.length + 1 > STEP_STRIDE);

  return {
    index, EXT, STEP_STRIDE: EXT ? STEP_STRIDE_EXT : STEP_STRIDE, LENS, NUM_SURFACES, IRIS_IDX, FOCAL_LENGTH,
    PUPIL_RADIUS: LENS[0][3],
    // sag of the front surface at its aperture: rays that hit it near the rim start up to PUPIL_SAG * tan(theta) outside
    // the pupil disc on the plane z = 0 (the launch plane of every trace)
    PUPIL_SAG: sphereSag(LENS[0][0], LENS[0][3]),
    Z_POS, Z_SENSOR: Z_POS[NUM_SURFACES],
    IOR, ABBE, coatLambda0, ghosts, NUM_GHOSTS: ghosts.length, GHOST_STEPS,
    NCH: nch, CH, GCH: CH.mid, SUN_J_FLOATS: 4 * nch,   // channels; the middle (green) one carries the box search and the footprint
    coatMode: 1, coatDesign: null, coatName: '', coatLUT: null, zones: null, coefs: null, maskBase: 0, fitMs: 0,
  };
}