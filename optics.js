// ===========================================================================
// optics.js — lens parsing, ghost enumeration, CPU ray tracer and the
// polynomial/mask fitting used by the "Polynomial" method.
// Everything here is lens-independent state-free: buildLensModel() returns a
// self-contained model object so lenses can be swapped at runtime.
// ===========================================================================

// ---- Configuration shared by the CPU fit and the WGSL code ----------------
const WAVELENGTHS_NM = [620, 530, 470];        // R, G, B
// Spectral channels of a model. 3: R, G, B. 5: one more between R and G and one between G and B. The index of
// refraction is linear in 1 / lambda^2 (dispersedIndex), so a ghost's colour images are displaced by amounts
// linear in 1 / lambda^2: 530 nm is already the middle one of 620 and 470 nm, and 570 and 497 nm are the quarter
// points, so the five images are evenly spaced when dispersed. rgb[c] = what channel c adds to (R, G, B) per unit
// energy: the piecewise linear R, G, B hat functions over that displacement axis, integrated over the five
// samples and normalised so that each colour component sums to 1 (an undispersed ghost keeps its colour).
// The channel energies are all traced separately, so the colour weights are applied where they are accumulated.
const CHANNEL_SETS = {
  3: { wl: [620, 530, 470], rgb: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], mid: 1 },
  5: { wl: [620, 570, 530, 497, 470], rgb: [[2 / 3, 0, 0], [1 / 3, 1 / 4, 0], [0, 1 / 2, 0], [0, 1 / 4, 1 / 3], [0, 0, 2 / 3]], mid: 2 },
};
const MAX_CHANNELS = 5;
const SENSOR_WIDTH = 36;                       // mm
// Off-axis angle slices ("zones") of the light direction. Every model carries its own zone layout
// (M.NUM_ZONES, M.D_THETA, M.MAX_ZONE_ANGLE = D_THETA * (NUM_ZONES - 1)): with automatic zones the fit runs on
// a fixed angular step until no ghost can reach the sensor any more, otherwise the user gives both numbers.
const DEFAULT_NUM_ZONES = 17;
const DEFAULT_MAX_ZONE_DEG = 50;
const AUTO_ZONE_STEP = DEFAULT_MAX_ZONE_DEG * Math.PI / 180 / (DEFAULT_NUM_ZONES - 1);   // automatic zones: 3.125 deg
const AUTO_ZONE_CAP = 28 * AUTO_ZONE_STEP;     // automatic zones stop here at the latest (87.5 deg; light at 90 deg grazes the lens)
const MAX_ZONES = 48;                          // manual zone count limit (GPU buffer size)
const MAX_ZONE_DEG = 88;

const STEP_STRIDE = 64;     // u32 per ghost in the step buffer (= workgroup size)
const MAX_SURFACES = 32;    // lens table lives in 64 vec4 of workgroup memory

// Polynomial fit layout (per zone, channel and degree):
//   5 outputs (sensor x/y, aperture x/y, tau) x 21 terms, then tauMax.
const FIT_DEGREES = 5;
const POLY_TERMS = 21;      // total degree <= 5
const POLY_OUTPUTS = 5;
const FIT_STRIDE = 112;     // 105 coefficients + tauMax + padding

// Pupil bounding-box search (per ghost and zone). A coarse scan finds the valid region;
// if it finds (almost) nothing the pupil is rescanned finely (large pupils such as the
// Itoh zoom otherwise lose ghosts), then the box is refined around what was found.
const SCAN_N = 33;
const SCAN_FINE_N = 65;
const REFINE_N = 25;
const REFINE_ITERS = 2;

// A ghost's pupil region moves smoothly with the light angle, so a zone is first searched around the box of its
// neighbour (shifted by the previous step), which finds regions much smaller than the 1-mm cells of the blind scan.
const SEED_N = 25;               // cells per axis of a seeded scan
const SEED_CELL_FRAC = 0.35;     // ...but at most this fraction of the neighbour box (thin slivers)
// Where a ghost's region ends (or starts) between two zones, the zone beyond it has no valid rays at all. Instead of
// letting the ghost vanish at the last real zone, that zone is synthesised from the last real ones: the fit extrapolated
// linearly in angle and an outline mask in which every node closes at the angle where its ray really leaves the ghost
// (found by bisection on the exact trace), so the ghost shrinks away as it does in the real lens.
const END_BISECT_STEPS = 6;
const END_MIN_FRACTION = 1 / 32;
const SYN_MASK_MAX_RAISE = 100;

const FIT_N = 16;           // Chebyshev nodes per axis for the least-squares fit
const MASK_N = 24;          // per-zone lookup grid of rho (ghost outline)
const MASK_RHO_CAP = 2.5;   // value stored where the trace fails or escapes
const FIT_RHO_MAX = 1.3;    // fit only rays that are valid or near-valid

// Region of interest on the sensor. Rays that land far outside the image are irrelevant
// but have huge excursions (up to 100+ mm for grazing rays) that dominate a least-squares
// fit and wreck the accuracy where it matters. Such rays are treated as invalid: they
// shrink the bounding box, are masked, and are excluded from the fit. The ROI must cover
// the displayed image (half diagonal), so it is passed in by the application.
const MIN_ROI_MM = 24;
const ROI_PER_IMAGE_RADIUS = 1.25;
const FIT_ROI_MARGIN = 1.15;    // fit slightly beyond the ROI so the polynomial is accurate at its edge
const FIT_IRIS_MARGIN = 1.25;   // likewise for the (fully open) iris radius

// Ghost brightness score (used for culling). Evaluated per ghost and zone from a
// MASK_N x MASK_N grid of traces: flux per sensor area of every grid cell, then the
// flux-weighted upper tail of that distribution = how bright the ghost's brighter parts get.
const VIS_RADIUS_MM = 20;       // only the part within this distance of the optical axis counts
const VIS_MIN_AREA_MM2 = 1e-3;  // ~1 pixel; bounds the density of near-singular caustic cells
const SCORE_ENERGY_TAIL = 0.02; // score = flux density exceeded by the brightest 2% of the flux

// Coatings
const COAT_FLAT = 0.15;         // legacy: flat multiplier on Fresnel reflectance
const COAT_MIN_INDEX = 1.38;    // MgF2, supplement: n1 = max(sqrt(n0*n2), 1.38)
const COAT_LAMBDA0_NM = 550;    // quarter-wave design wavelength
const COAT_SPREAD_NM = 40;      // per-surface variation so ghosts get different tints

// Multilayer coatings (transfer matrix method). Coating modes of a model (M.coatMode):
//   0 flat factor on the Fresnel reflectance, 1 single quarter-wave layer (analytic), 2 multilayer stack.
// A stack is a list of layers [refractive index at 550 nm, optical thickness in quarter waves of the
// surface's design wavelength], listed from the air side towards the glass. It goes on every surface
// that has air on one side; cemented (glass-glass) surfaces stay uncoated. The reflectance of every
// surface is baked into a lookup table over cos(incidence) that both the CPU and the GPU tracer read.
const COAT_MULTI = 2;
const COAT_LUT_N = 128;         // samples over cos(incidence) = 0..1
const coatLutFloats = nch => Math.ceil(nch / 4) * 4;   // per sample: one value per channel, padded to whole vec4
const COAT_BAND_NM = 50;        // a colour channel averages the reflectance over +-50 nm around its wavelength
const COAT_BAND_SAMPLES = 5;
const COAT_MAX_LAYERS = 12;
// Designs: `layers` are the starting thicknesses; with `tune` the thicknesses are re-optimised for the glass
// of each surface (as real coatings are designed per element), starting from `layers` and every `alt` set.
// Materials: MgF2 1.38, Al2O3 1.65, SiO2 1.46, ZrO2 2.05, TiO2 2.35 (index at 550 nm).
const COAT_DESIGNS = {
  mgf2:  { name: 'Single layer MgF2 (exact)', layers: [[1.38, 1]], tune: false },
  two:   { name: '2 layers (MgF2 / ZrO2)', layers: [[1.38, 1], [2.05, 1.92]], tune: true },
  three: { name: '3 layers (MgF2 / ZrO2 / Al2O3)', layers: [[1.38, 1], [2.05, 1.92], [1.65, 1.94]], tune: true,
    alt: [[[1.38, 1], [2.05, 2], [1.65, 1]]] },
  five:  { name: '5 layers (MgF2 / ZrO2 / SiO2 / TiO2 / Al2O3)', layers: [[1.38, 1], [2.05, 2.08], [1.46, 0.34], [2.35, 0.13], [1.65, 2.2]], tune: true,
    alt: [[[1.38, 1], [2.05, 2], [1.46, 0.3], [2.35, 0.13], [1.65, 1]]] },
};
const COAT_TUNE_WL = [430, 480, 530, 580, 630, 680];
const COAT_TUNE_COS = [1, Math.cos(30 * Math.PI / 180)];

// Prevent ripples on rasterized ghosts
const SPLAT_RIM = 1.5;     // splat soft-rim width, in point spacings (along the blur's minor axis)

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
// and Abbe numbers are ignored. A thickness written "a/b/c" (zoom positions) uses the first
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
    let n, sa;
    if (matl === 'air' || matl === 'iris') {
      n = 1;
      sa = nums[0];
    } else if (nums.length >= 3) {
      [n, , sa] = nums;            // index, vno (ignored), semi-aperture, [ry]
    } else {
      throw new Error(`row "${line}" needs index, vno and semi-aperture`);
    }
    if (!(sa > 0)) throw new Error(`row "${line}" has no semi-aperture`);
    rows.push({ iris: matl === 'iris', radius, thickness, n, sa });
  }
  if (!rows.length) throw new Error('no surface rows found');
  if (!rows.some(r => r.iris)) throw new Error('no IRIS row (aperture stop)');
  if (!(scale > 0)) throw new Error('bad #!scale');
  const fmt = v => +v.toPrecision(8);
  const lines = rows.map(r => r.iris
    ? `0 ${fmt(r.thickness * scale)} 0 ${fmt(2 * r.sa * scale)}`
    : `${fmt(r.radius * scale)} ${fmt(r.thickness * scale)} ${fmt(r.n)} ${fmt(2 * r.sa * scale)}`);
  const name = (title || fallbackTitle).replace(/[#<>&"]/g, '');
  const header = `# ${name}${scale !== 1 ? ` (scale ${scale})` : ''}`;
  return [header, '# radius thickness N aperture', ...lines].join('\n') + '\n';
}

// Focal length of a lens that sees `fovDeg` across the sensor width (a full-frame 70 degrees: 25.7 mm)
const fovFocalLength = fovDeg => SENSOR_WIDTH / 2 / Math.tan(fovDeg * Math.PI / 360);

// targetFocal > 0 scales the whole lens (radii, thicknesses, apertures) to that focal length; the optics are
// the same, so ghosts keep their shapes and the f-number, only the field of view changes
function parsePBRTLens(datText, targetFocal = 0) {
  const LENS = [];                 // [radius, thicknessToNext, n, semiAperture]
  let IRIS_IDX = -1;

  for (const rawLine of datText.split('\n')) {
    const line = rawLine.split('#')[0].trim();
    if (!line) continue;
    // "air" is accepted as a refractive index of 1
    const vals = line.split(/\s+/).map(tok => (tok.toLowerCase() === 'air' ? 1 : Number(tok)));
    if (vals.length < 4 || vals.some(Number.isNaN)) continue;

    const [radius, thickness, rawIOR, apertureDiam] = vals;
    const semiAperture = apertureDiam * 0.5;
    if (radius === 0 && rawIOR === 0) {
      IRIS_IDX = LENS.length;
      LENS.push([1e4, thickness, 1.0, semiAperture]);
    } else {
      LENS.push([radius === 0 ? 1e6 : radius, thickness, rawIOR === 0 ? 1.0 : rawIOR, semiAperture]);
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

// Index at wavelength wl for a material of index n at 550 nm (simple Cauchy-like model; air stays 1)
function dispersedIndex(n, wl) {
  return n > 1.0001 ? n + (n - 1) * 0.035 * ((550 / wl) ** 2 - 1) : 1;
}

// ---- Model: geometry, dispersion, ghost enumeration ------------------------
function buildLensModel(datText, index, targetFocal = 0, nch = 3) {
  const { LENS, IRIS_IDX, FOCAL_LENGTH } = parsePBRTLens(datText, targetFocal);
  const NUM_SURFACES = LENS.length;
  if (NUM_SURFACES > MAX_SURFACES) throw new Error(`lens has ${NUM_SURFACES} surfaces (max ${MAX_SURFACES})`);

  const Z_POS = [0];
  for (let k = 0; k < NUM_SURFACES; k++) Z_POS.push(Z_POS[k] + LENS[k][1]);

  // Dispersion-adjusted index per [channel][surface] (simple Cauchy-like model)
  const CH = CHANNEL_SETS[nch];
  const IOR = CH.wl.map(wl => LENS.map(s => dispersedIndex(s[2], wl)));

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
    if (seq.length + 1 > STEP_STRIDE) throw new Error(`ghost needs ${seq.length} steps (max ${STEP_STRIDE - 1})`);
    return seq;
  });

  return {
    index, LENS, NUM_SURFACES, IRIS_IDX, FOCAL_LENGTH,
    PUPIL_RADIUS: LENS[0][3],
    // sag of the front surface at its aperture: rays that hit it near the rim start up to PUPIL_SAG * tan(theta) outside
    // the pupil disc on the plane z = 0 (the launch plane of every trace)
    PUPIL_SAG: sphereSag(LENS[0][0], LENS[0][3]),
    Z_POS, Z_SENSOR: Z_POS[NUM_SURFACES],
    IOR, coatLambda0, ghosts, NUM_GHOSTS: ghosts.length, GHOST_STEPS,
    NCH: nch, CH, GCH: CH.mid, SUN_J_FLOATS: 4 * nch,   // channels; the middle (green) one carries the box search and the footprint
    coatMode: 1, coatDesign: null, coatName: '', coatLUT: null, zones: null, coefs: null, maskBase: 0, fitMs: 0,
  };
}

// ---- Coating ----------------------------------------------------------------
// Thin-film single-layer reflectance (Hullin 2011 supplement, FresnelAR), written
// with cosines so normal incidence does not hit 0/0. n0: incident medium,
// n1: coating, n2: other medium, d1: coating thickness (nm).
function coatedReflectance(cos0, lambdaNm, d1, n0, n1, n2) {
  const sin0 = Math.sqrt(Math.max(0, 1 - cos0 * cos0));
  const s1 = sin0 * n0 / n1, s2 = sin0 * n0 / n2;
  if (s1 >= 0.9999 || s2 >= 0.9999) return 1;           // total internal reflection
  const cos1 = Math.sqrt(1 - s1 * s1), cos2 = Math.sqrt(1 - s2 * s2);

  const rs01 = (n0 * cos0 - n1 * cos1) / (n0 * cos0 + n1 * cos1);
  const rp01 = (n1 * cos0 - n0 * cos1) / (n1 * cos0 + n0 * cos1);
  const ts01 = 2 * n0 * cos0 / (n0 * cos0 + n1 * cos1);
  const tp01 = 2 * n0 * cos0 / (n1 * cos0 + n0 * cos1);
  const rs12 = (n1 * cos1 - n2 * cos2) / (n1 * cos1 + n2 * cos2);
  const rp12 = (n2 * cos1 - n1 * cos2) / (n2 * cos1 + n1 * cos2);

  const ris = ts01 * ts01 * rs12, rip = tp01 * tp01 * rp12;
  const dy = d1 * n1, dx = (s1 / cos1) * dy;
  const delay = Math.hypot(dx, dy);
  const relPhase = 4 * Math.PI / lambdaNm * (delay - dx * sin0);
  const c = Math.cos(relPhase);
  const outS = rs01 * rs01 + ris * ris + 2 * rs01 * ris * c;
  const outP = rp01 * rp01 + rip * rip + 2 * rp01 * rip * c;
  return Math.min(1, Math.max(0, 0.5 * (outS + outP)));
}

// ---- Multilayer coating: transfer matrix method + lookup table ---------------
// cos(theta) and admittance (s: n cos, p: n / cos) in a medium of index n for the in-plane wavenumber
// kx = n0 sin(theta0). cos is real when the wave propagates and +i*b when it is evanescent (total
// internal reflection); complex numbers are (re, im) pairs. Writes [cosRe, cosIm, etaRe, etaIm] to out.
function tmmMedium(n, kx, pPol, out) {
  const a = 1 - (kx / n) * (kx / n);
  let cr = 0, ci = 0;
  if (a >= 0) cr = Math.max(Math.sqrt(a), 1e-9); else ci = Math.sqrt(-a);
  out[0] = cr; out[1] = ci;
  if (pPol) {
    const m = cr * cr + ci * ci;
    out[2] = n * cr / m; out[3] = -n * ci / m;
  } else {
    out[2] = n * cr; out[3] = n * ci;
  }
}

// Power reflectance of a lossless layer stack for one polarisation. cos0: cosine of the incidence
// angle in the incident medium n0, ns: exit medium, nl[i] / dl[i]: index and thickness (nm) of layer i
// counted from the incident side. Characteristic matrices: [B; C] = M_1 ... M_N [1; eta_s],
// M = [[cos d, i sin d / eta], [i eta sin d, cos d]], d = 2 pi n d cos(theta) / lambda, r = (eta_0 B - C) / (eta_0 B + C).
function tmmReflectance(cos0, lambdaNm, n0, ns, nl, dl, pPol) {
  const sin0 = Math.sqrt(Math.max(0, 1 - cos0 * cos0));
  const kx = n0 * sin0;
  const m = [0, 0, 0, 0];
  tmmMedium(n0, kx, pPol, m);
  const eta0 = Math.max(m[2], 1e-9);
  tmmMedium(ns, kx, pPol, m);
  let Br = 1, Bi = 0, Cr = m[2], Ci = m[3];
  const k0 = 2 * Math.PI / lambdaNm;
  for (let j = nl.length - 1; j >= 0; j--) {
    tmmMedium(nl[j], kx, pPol, m);
    const x = k0 * nl[j] * dl[j] * m[0], y = k0 * nl[j] * dl[j] * m[1];
    const ch = Math.cosh(y), sh = Math.sinh(y);
    const cdr = Math.cos(x) * ch, cdi = -Math.sin(x) * sh;       // cos(delta)
    const sdr = Math.sin(x) * ch, sdi = Math.cos(x) * sh;        // sin(delta)
    const er = m[2], ei = m[3], e2 = er * er + ei * ei;
    // i sin(d) / eta
    const qr = (sdr * er + sdi * ei) / e2, qi = (sdi * er - sdr * ei) / e2;
    const Pr = -qi, Pi = qr;
    // i eta sin(d)
    const wr = er * sdr - ei * sdi, wi = er * sdi + ei * sdr;
    const Qr = -wi, Qi = wr;
    const nBr = cdr * Br - cdi * Bi + Pr * Cr - Pi * Ci;
    const nBi = cdr * Bi + cdi * Br + Pr * Ci + Pi * Cr;
    const nCr = Qr * Br - Qi * Bi + cdr * Cr - cdi * Ci;
    const nCi = Qr * Bi + Qi * Br + cdr * Ci + cdi * Cr;
    Br = nBr; Bi = nBi; Cr = nCr; Ci = nCi;
  }
  const numR = eta0 * Br - Cr, numI = eta0 * Bi - Ci;
  const denR = eta0 * Br + Cr, denI = eta0 * Bi + Ci;
  return (numR * numR + numI * numI) / (denR * denR + denI * denI);
}

// Layers "n:quarterWaves, n:quarterWaves, ..." (air side first) -> [[n, qw], ...]; throws on bad input
function parseCoatingLayers(text) {
  const toks = String(text).split(/[,;\s]+/).filter(Boolean);
  if (!toks.length) throw new Error('no layers');
  if (toks.length > COAT_MAX_LAYERS) throw new Error(`at most ${COAT_MAX_LAYERS} layers`);
  return toks.map(t => {
    const [n, qw] = t.split(':').map(Number);
    if (!(n >= 1.1 && n <= 4) || !(qw >= 0.05 && qw <= 12)) throw new Error(`bad layer "${t}" (index 1.1-4 : quarter waves 0.05-12)`);
    return [n, qw];
  });
}

// Re-optimises the layer thicknesses of a design for a glass of index nGlass behind air (mean reflectance
// over the visible band at 0 and 30 degrees, plus a penalty on the worst case), Nelder-Mead from each
// starting set. Quarter waves at 550 nm: the per-surface design wavelength only scales them afterwards.
function tuneCoatingDesign(design, nGlass) {
  const mats = design.layers.map(l => l[0]);
  const cost = q => {
    if (q.some(x => !(x >= 0.03 && x <= 5))) return 1e3;
    let sum = 0, worst = 0;
    for (const wl of COAT_TUNE_WL) {
      const nl = mats.map(n => dispersedIndex(n, wl));
      const d = mats.map((n, i) => q[i] * 550 / (4 * n));
      const ns = dispersedIndex(nGlass, wl);
      for (const c of COAT_TUNE_COS) {
        const R = 0.5 * (tmmReflectance(c, wl, 1, ns, nl, d, false) + tmmReflectance(c, wl, 1, ns, nl, d, true));
        sum += R; worst = Math.max(worst, R);
      }
    }
    return sum / (COAT_TUNE_WL.length * COAT_TUNE_COS.length) + 0.1 * worst;
  };
  let best = null;
  for (const start of [design.layers, ...(design.alt || [])]) {
    const r = nelderMead(cost, start.map(l => l[1]), 0.25, 160);
    if (!best || r.value < best.value) best = r;
  }
  return best.x;
}

// Minimal Nelder-Mead minimiser: x0 start, step initial simplex size. Returns { x, value }.
function nelderMead(fn, x0, step, maxIter) {
  const n = x0.length;
  let P = [x0.slice()];
  for (let i = 0; i < n; i++) { const p = x0.slice(); p[i] += step; P.push(p); }
  let V = P.map(fn);
  const lerp = (a, b, t) => a.map((x, j) => x + t * (b[j] - x));
  for (let it = 0; it < maxIter; it++) {
    const order = V.map((_, i) => i).sort((a, b) => V[a] - V[b]);
    P = order.map(i => P[i]); V = order.map(i => V[i]);
    if (V[n] - V[0] < 1e-9) break;
    const c = P[0].map((_, j) => P.slice(0, n).reduce((s, p) => s + p[j], 0) / n);
    const refl = lerp(P[n], c, 2), vr = fn(refl);
    if (vr < V[0]) {
      const exp = lerp(P[n], c, 3), ve = fn(exp);
      if (ve < vr) { P[n] = exp; V[n] = ve; } else { P[n] = refl; V[n] = vr; }
    } else if (vr < V[n - 1]) {
      P[n] = refl; V[n] = vr;
    } else {
      const con = lerp(P[n], c, 0.5), vc = fn(con);
      if (vc < V[n]) { P[n] = con; V[n] = vc; }
      else for (let i = 1; i <= n; i++) { P[i] = lerp(P[0], P[i], 0.5); V[i] = fn(P[i]); }
    }
  }
  const b = V.indexOf(Math.min(...V));
  return { x: P[b], value: V[b] };
}

// Reflectance table of every surface for both incidence sides. Curve (k, side) is COAT_LUT_N + 1 entries of
// coatLutFloats(NCH) floats (whole vec4): a header with the critical cosine cc of every channel, then COAT_LUT_N
// samples with the reflectance of every channel (mean of s and p,
// averaged over the channel's spectral band). side 0: the light arrives from the side of surface k - 1
// (n1 = n before), side 1: from the other side. Coated: surfaces with air on exactly one side; the stack
// is deposited on the glass (the first layer faces the air).
// Channel ch is sampled at w = i / (N - 1), w^2 = (c^2 - cc^2) / (1 - cc^2), c = cos(incidence) and cc the
// cosine of the critical angle (0 when there is none; the smallest over the band). Below cc the light is
// totally reflected (R = 1); above it R is a smooth function of w, so the table resolves the sharp edge of
// total internal reflection that a table uniform in c would smear.
function buildCoatingLUT(M) {
  const N = COAT_LUT_N, F = coatLutFloats(M.NCH), S = COAT_BAND_SAMPLES;
  const lut = new Float32Array(M.NUM_SURFACES * 2 * (N + 1) * F);
  const tuned = new Map();      // glass index -> layers tuned for it
  M.coatLayersUsed = [];        // per surface (diagnostics / export): the layers [n, quarter waves] from the air side, or null
  for (let k = 0; k < M.NUM_SURFACES; k++) {
    if (k === M.IRIS_IDX) continue;
    const nA = k ? M.LENS[k - 1][2] : 1, nB = M.LENS[k][2];
    const airA = nA <= 1.0001, airB = nB <= 1.0001;
    let layers = [];
    if (airA !== airB && M.coatDesign) {
      const glass = airA ? nB : nA;
      const key = glass.toFixed(4);
      if (!tuned.has(key)) {
        const d = M.coatDesign;
        const qw = d.tune ? tuneCoatingDesign(d, glass) : d.layers.map(l => l[1]);
        tuned.set(key, d.layers.map((l, i) => [l[0], qw[i]]));
      }
      layers = tuned.get(key);                                   // air side first
      if (!airA) layers = layers.slice().reverse();              // order from A to B
    }
    M.coatLayersUsed[k] = layers.length ? (airA ? layers : layers.slice().reverse()).map(l => l.slice()) : null;
    for (let side = 0; side < 2; side++) {
      const stack = side ? layers.slice().reverse() : layers;
      const n0 = side ? nB : nA, ns = side ? nA : nB;
      const d = stack.map(([n, qw]) => qw * M.coatLambda0[k] / (4 * n));
      const o0 = (k * 2 + side) * (N + 1) * F;
      for (let ch = 0; ch < M.NCH; ch++) {
        const wls = [], nl = [], n0w = [], nsw = [];
        let cc = 1;
        for (let s = 0; s < S; s++) {
          const wl = M.CH.wl[ch] + COAT_BAND_NM * (2 * s / (S - 1) - 1);
          wls.push(wl);
          nl.push(stack.map(([n]) => dispersedIndex(n, wl)));
          n0w.push(dispersedIndex(n0, wl)); nsw.push(dispersedIndex(ns, wl));
          cc = Math.min(cc, n0w[s] > nsw[s] ? Math.sqrt(1 - (nsw[s] / n0w[s]) ** 2) : 0);
        }
        lut[o0 + ch] = cc;
        for (let i = 0; i < N; i++) {
          const w = i / (N - 1);
          const c = Math.max(Math.sqrt(cc * cc + w * w * (1 - cc * cc)), 1e-6);
          let R = 0;
          for (let s = 0; s < S; s++) {
            R += 0.5 * (tmmReflectance(c, wls[s], n0w[s], nsw[s], nl[s], d, false) + tmmReflectance(c, wls[s], n0w[s], nsw[s], nl[s], d, true));
          }
          lut[o0 + (1 + i) * F + ch] = R / S;
        }
      }
    }
  }
  return lut;
}

// Selects the coating model of M (before fitting): mode 0 flat factor, 1 single layer, 2 multilayer
// (design: { name, layers, tune, alt } as in COAT_DESIGNS, or a custom stack with tune = false)
function setModelCoating(M, mode, design = null) {
  M.coatMode = mode;
  M.coatDesign = mode === COAT_MULTI ? design : null;
  M.coatName = mode === COAT_MULTI ? design.name : '';
  M.coatLUT = mode === COAT_MULTI ? buildCoatingLUT(M) : null;
}

// Reflectance of surface k (incidence side `side`) at cos(incidence) c, colour channel ch
function coatLUTReflectance(lut, F, k, side, c, ch) {
  const o0 = (k * 2 + side) * (COAT_LUT_N + 1) * F;
  const cc = lut[o0 + ch];
  if (c <= cc) return 1;                                              // total internal reflection
  const w = Math.sqrt(Math.max(c * c - cc * cc, 0) / (1 - cc * cc));
  const x = Math.min(w, 1) * (COAT_LUT_N - 1);
  const i = Math.min(Math.floor(x), COAT_LUT_N - 2), f = x - i;
  const o = o0 + (1 + i) * F + ch;
  return lut[o] + (lut[o + F] - lut[o]) * f;
}

// ---- CPU ray tracer (fitting only; mirrors trace() in the compute shader) ---
// Returns [sensorX, sensorY, apertureX, apertureY, rho, tau] or null on failure.
function traceCPU(M, seq, ch, px, py, dx, dy, dz) {
  const { LENS, IOR, IRIS_IDX, Z_POS, Z_SENSOR, coatMode } = M;
  let ox = px, oy = py, oz = 0;
  let tau = 1, rho = 0, ax = 0, ay = 0;

  for (const packed of seq) {
    const k = packed & 255;
    const mode = packed >> 8;

    if (k === IRIS_IDX) {
      const t = (Z_POS[k] - oz) / dz;
      ox += t * dx; oy += t * dy; oz += t * dz;
      ax = ox; ay = oy;
      continue;
    }

    const R = LENS[k][0];
    const cz = Z_POS[k] + R;
    const ocz = oz - cz;
    const B = ox * dx + oy * dy + ocz * dz;
    const C = ox * ox + oy * oy + ocz * ocz - R * R;
    const disc = B * B - C;
    if (disc < 0) return null;

    const t = -B - Math.sign(R) * Math.sign(dz) * Math.sqrt(disc);
    ox += t * dx; oy += t * dy; oz += t * dz;

    let nx = ox, ny = oy, nz = oz - cz;
    const nLen = Math.hypot(nx, ny, nz);
    nx /= nLen; ny /= nLen; nz /= nLen;
    if (nx * dx + ny * dy + nz * dz > 0) { nx = -nx; ny = -ny; nz = -nz; }

    rho = Math.max(rho, (ox * ox + oy * oy) / (LENS[k][3] ** 2));

    const nBefore = k ? IOR[ch][k - 1] : 1;
    const nAfter = IOR[ch][k];
    const n1 = (mode & 1) ? nAfter : nBefore;
    const n2 = (mode & 1) ? nBefore : nAfter;

    const eta = n1 / n2;
    const cosI = -(nx * dx + ny * dy + nz * dz);
    const sin2T = eta * eta * (1 - cosI * cosI);
    let Rf = 1, cosT = 0;
    if (sin2T < 1) {
      cosT = Math.sqrt(1 - sin2T);
      const rs = (n1 * cosI - n2 * cosT) / (n1 * cosI + n2 * cosT);
      const rp = (n1 * cosT - n2 * cosI) / (n1 * cosT + n2 * cosI);
      Rf = 0.5 * (rs * rs + rp * rp) * COAT_FLAT;
    }

    if (mode & 2) {
      if (coatMode === 1) {
        const nBeforeG = k ? IOR[M.GCH][k - 1] : 1;
        const nCoat = Math.max(Math.sqrt(nBeforeG * IOR[M.GCH][k]), COAT_MIN_INDEX);
        const d1 = M.coatLambda0[k] / (4 * nCoat);
        Rf = coatedReflectance(cosI, M.CH.wl[ch], d1, n1, nCoat, n2);
      } else if (coatMode === COAT_MULTI) {
        Rf = coatLUTReflectance(M.coatLUT, coatLutFloats(M.NCH), k, mode & 1, cosI, ch);
      }
      tau *= Rf;
      dx += 2 * cosI * nx; dy += 2 * cosI * ny; dz += 2 * cosI * nz;
    } else {
      if (sin2T >= 1) return null;
      if (coatMode === 0) tau *= 1 - Rf;
      const factor = eta * cosI - cosT;
      dx = eta * dx + factor * nx; dy = eta * dy + factor * ny; dz = eta * dz + factor * nz;
    }
  }

  const tSensor = (Z_SENSOR - oz) / dz;
  return [ox + tSensor * dx, oy + tSensor * dy, ax, ay, rho, tau];
}

// ---- Chebyshev basis + linear solver ---------------------------------------
function chebT(x) {
  const t = [1, x];
  for (let i = 2; i < 6; i++) t.push(2 * x * t[i - 1] - t[i - 2]);
  return t;
}

// Terms ordered by total degree, so the first (d+1)(d+2)/2 terms are the degree-d basis.
function chebBasis2D(a, b) {
  const p = chebT(a), q = chebT(b), terms = [];
  for (let deg = 0; deg < 6; deg++) for (let j = 0; j <= deg; j++) terms.push(p[deg - j] * q[j]);
  return terms;
}

// Gaussian elimination with partial pivoting (in place; solution ends up in Y).
function solveLinearSystem(A, Y, n, m) {
  for (let i = 0; i < n; i++) {
    let pivot = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(A[r][i]) > Math.abs(A[pivot][i])) pivot = r;
    [A[i], A[pivot]] = [A[pivot], A[i]];
    [Y[i], Y[pivot]] = [Y[pivot], Y[i]];
    for (let r = i + 1; r < n; r++) {
      const factor = A[r][i] / A[i][i];
      if (!factor) continue;
      for (let c = i; c < n; c++) A[r][c] -= factor * A[i][c];
      for (let c = 0; c < m; c++) Y[r][c] -= factor * Y[i][c];
    }
  }
  for (let i = n - 1; i >= 0; i--) {
    for (let c = 0; c < m; c++) {
      let sum = Y[i][c];
      for (let k = i + 1; k < n; k++) sum -= A[i][k] * Y[k][c];
      Y[i][c] = sum / A[i][i];
    }
  }
  return Y;
}

// ---- Polynomial + mask fit ---------------------------------------------------
// Per ghost and zone (light angle) we store:
//  * the pupil bounding box [u0,u1]x[v0,v1] and validity,
//  * a MASK_N x MASK_N grid of max(rho, |sensor|/ROI) -> exact ghost outline (<= 1 inside),
//  * for every channel and every degree 1..5 its own least-squares polynomial for
//    sensor xy, aperture xy and log(tau) (separate fits: truncating a degree-5 fit is
//    only optimal with complete sampling, which masked samples break),
//  * the brightness score used for culling.
// All polynomials and masks are parametrised by the *normalised* box coordinate in [-1,1]^2.
// Between two zones the shader evaluates both at the same normalised coordinate while the
// box itself is interpolated, so a polynomial is never used outside its own fit domain.
const CHEB_NODES = Array.from({ length: FIT_N }, (_, i) => Math.cos(Math.PI * (i + 0.5) / FIT_N));

// Launch region on the plane z = 0 of the rays that can enter the front surface: its aperture disc, stretched along u by the
// sag of the surface times tan(theta) (a ray that hits the surface at height z started at u_hit - z tan(theta)).
function pupilRegion(M, dx, dz) {
  const R = M.PUPIL_RADIUS;
  const shift = M.PUPIL_SAG * (dx / dz);
  return [Math.min(-R, -R - shift), Math.max(R, R - shift), -R, R];
}

// Bounding box (on the launch plane) of all rays that reach the sensor region of interest.
// win = [u0, u1, v0, v1] restricts the search to a window (seeded scan; null if nothing is found there).
function scanPupilBox(M, seq, dx, dz, isValid, win = null, maxCell = 0) {
  const [pu0, pu1, pv0, pv1] = pupilRegion(M, dx, dz);
  const R = M.PUPIL_RADIUS;
  let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity, n = 0;

  const scan = (xa, xb, ya, yb, step) => {
    const nx = Math.max(1, Math.min(96, Math.ceil((xb - xa) / step - 1e-9)));
    const ny = Math.max(1, Math.min(96, Math.ceil((yb - ya) / step - 1e-9)));
    const sx = (xb - xa) / nx, sy = (yb - ya) / ny;
    for (let a = 0; a < nx; a++) {
      for (let b = 0; b < ny; b++) {
        const u = xa + (a + 0.5) * sx, v = ya + (b + 0.5) * sy;
        if (!isValid(traceCPU(M, seq, M.GCH, u, v, dx, 0, dz))) continue;
        n++;
        u0 = Math.min(u0, u); u1 = Math.max(u1, u);
        v0 = Math.min(v0, v); v1 = Math.max(v1, v);
      }
    }
  };

  let step;
  if (win) {
    const xa = Math.max(pu0, win[0]), xb = Math.min(pu1, win[1]), ya = Math.max(pv0, win[2]), yb = Math.min(pv1, win[3]);
    if (xb <= xa || yb <= ya) return null;
    step = Math.max(xb - xa, yb - ya) / SEED_N;
    if (maxCell > 0) step = Math.min(step, maxCell);
    scan(xa, xb, ya, yb, step);
  } else {
    step = 2 * R / SCAN_N;
    scan(pu0, pu1, pv0, pv1, step);
    if (n < 3) {
      step = 2 * R / SCAN_FINE_N;
      scan(pu0, pu1, pv0, pv1, step);
    }
  }
  if (n < 3) return null;

  for (let it = 0; it < REFINE_ITERS; it++) {
    const xa = Math.max(pu0, u0 - 1.5 * step), xb = Math.min(pu1, u1 + 1.5 * step);
    const ya = Math.max(pv0, v0 - 1.5 * step), yb = Math.min(pv1, v1 + 1.5 * step);
    step = Math.max(xb - xa, yb - ya) / REFINE_N;
    scan(xa, xb, ya, yb, step);
  }

  // Pad (the red and blue boxes differ slightly from the green one) and clamp to the launch region
  const pad = 1.5 * step;
  return [Math.max(pu0, u0 - pad), Math.min(pu1, u1 + pad), Math.max(pv0, v0 - pad), Math.min(pv1, v1 + pad)];
}

// Search window for the box of a zone from the box `prev` of a neighbouring zone `gap` zones away (and, when known, the
// box `prev2` one zone beyond it, which gives the shift per zone). wide = unsure about the shift.
function seedWindow(prev, prev2, gap, R, wide) {
  const cu = (prev[0] + prev[1]) / 2, cv = (prev[2] + prev[3]) / 2;
  const hu = (prev[1] - prev[0]) / 2, hv = (prev[3] - prev[2]) / 2;
  let pu = cu, pv = cv, shift = 0;
  if (prev2) {
    const du = cu - (prev2[0] + prev2[1]) / 2, dv = cv - (prev2[2] + prev2[3]) / 2;
    shift = Math.hypot(du, dv) * gap;
    if (!wide) { pu += du * gap; pv += dv * gap; }
  }
  const m = wide || !prev2 ? 2 * shift + 0.15 * R : 0.7 * shift + 0.04 * R;
  return [pu - 1.4 * hu - m, pu + 1.4 * hu + m, pv - 1.4 * hv - m, pv + 1.4 * hv + m];
}

// flux-weighted upper-tail flux density from the traced mask grid (see SCORE_ENERGY_TAIL)
function brightnessScore(nodes, box) {
  const du = (box[1] - box[0]) / (MASK_N - 1), dv = (box[3] - box[2]) / (MASK_N - 1);
  const cells = [];
  let total = 0;
  for (let j = 0; j + 1 < MASK_N; j++) {
    for (let i = 0; i + 1 < MASK_N; i++) {
      const a = nodes[j * MASK_N + i], b = nodes[j * MASK_N + i + 1];
      const c = nodes[(j + 1) * MASK_N + i + 1], d = nodes[(j + 1) * MASK_N + i];
      if (!a || !b || !c || !d) continue;
      const flux = 0.25 * (a.tau + b.tau + c.tau + d.tau) * du * dv;
      const area = 0.5 * Math.abs((c.x - a.x) * (d.y - b.y) - (d.x - b.x) * (c.y - b.y));
      cells.push([flux / Math.max(area, VIS_MIN_AREA_MM2), flux]);
      total += flux;
    }
  }
  if (!cells.length || total <= 0) return [0, 0];
  cells.sort((p, q) => q[0] - p[0]);
  let acc = 0;
  for (const [density, flux] of cells) {
    acc += flux;
    if (acc >= SCORE_ENERGY_TAIL * total) return [density, total];
  }
  return [cells[cells.length - 1][0], total];
}

// Sun-disk blur ("defocus") Jacobian of a ghost: how its image moves when the light
// direction changes, at a fixed point of the iris. A ghost moves almost rigidly with the
// light, so a sun of angular radius r blurs it by the disk {J u r, |u| <= 1}. Returned in the
// zone frame (light in the xz plane) as [ds/dtheta (2), ds/d(tangential angle) (2)], mm/rad.
// The tangential column uses rotational symmetry: s(Rp, RL) = R s(p, L).
// (per zone: M.SUN_J_FLOATS = 4 per channel)
function sunJacobian(M, seq, c, px, py, theta) {
  const hp = 1e-3 * M.PUPIL_RADIUS, ht = 2e-4;
  const f = (x, y, th) => traceCPU(M, seq, c, x, y, Math.sin(th), 0, Math.cos(th));
  const r0 = f(px, py, theta);
  const rx1 = f(px + hp, py, theta), rx0 = f(px - hp, py, theta);
  const ry1 = f(px, py + hp, theta), ry0 = f(px, py - hp, theta);
  const rt1 = f(px, py, theta + ht), rt0 = f(px, py, theta - ht);
  if (!r0 || !rx1 || !rx0 || !ry1 || !ry0 || !rt1 || !rt0) return null;
  const d = (a, b, h, k) => (a[k] - b[k]) / (2 * h);
  // [sensor x, sensor y, aperture x, aperture y] derivatives w.r.t. pupil x, pupil y, theta
  const Dx = [0, 1, 2, 3].map(k => d(rx1, rx0, hp, k));
  const Dy = [0, 1, 2, 3].map(k => d(ry1, ry0, hp, k));
  const Dt = [0, 1, 2, 3].map(k => d(rt1, rt0, ht, k));
  // tangential (phi) derivative at a fixed pupil point: R90 out - D_p (R90 p)
  const Dphi = [-r0[1], r0[0], -r0[3], r0[2]].map((v, k) => v - (Dx[k] * -py + Dy[k] * px));
  // hold the aperture point fixed: ds|a = ds|p - S_p A_p^-1 da|p
  const det = Dx[2] * Dy[3] - Dy[2] * Dx[3];
  if (Math.abs(det) < 1e-12) return null;
  const atFixedA = D => {
    const ia = (Dy[3] * D[2] - Dy[2] * D[3]) / det, ib = (-Dx[3] * D[2] + Dx[2] * D[3]) / det;
    return [D[0] - Dx[0] * ia - Dy[0] * ib, D[1] - Dx[1] * ia - Dy[1] * ib];
  };
  const jt = atFixedA(Dt);
  const sinT = Math.sin(theta);
  const jp = sinT < 1e-3 ? [-jt[1], jt[0]] : atFixedA(Dphi).map(v => v / sinT);
  return [jt[0], jt[1], jp[0], jp[1]];
}

// The Jacobian above is exact at one pupil point, but it is the derivative of a fold-prone map:
// where the ghost's aperture-to-pupil mapping is nearly singular (a caustic of the pupil
// mapping) the value at a single point can be hundreds of times the typical one, and a ghost
// blurred by it smears across the sensor. The fitted blur applies one J to the whole ghost, so
// take the component-wise median over a spread of the valid pupil points instead.
const SUN_J_SAMPLES = 16;
function robustSunJacobian(M, seq, c, cands, theta) {
  if (!cands.length) return null;
  const pick = [];
  const step = Math.max(1, Math.floor(cands.length / SUN_J_SAMPLES));
  for (let i = Math.floor(step / 2); i < cands.length && pick.length < SUN_J_SAMPLES; i += step) pick.push(cands[i]);
  const Js = pick.map(([px, py]) => sunJacobian(M, seq, c, px, py, theta)).filter(Boolean);
  if (!Js.length) return null;
  return [0, 1, 2, 3].map(k => {
    const v = Js.map(J => J[k]).sort((a, b) => a - b);
    return v.length & 1 ? v[v.length >> 1] : 0.5 * (v[(v.length >> 1) - 1] + v[v.length >> 1]);
  });
}

// Fit of one ghost in one zone, inside the pupil box tr.box found by findZoneBoxes.
function fitZone(M, g, m, tr) {
  const seq = M.GHOST_STEPS[g];
  const irisMax = M.LENS[M.IRIS_IDX][3];
  const irisR2 = irisMax * irisMax;
  const roi = M.roi, roi2 = roi * roi;
  const theta = m * M.D_THETA, dx = Math.sin(theta), dz = Math.cos(theta);
  const zoneIdx = g * M.NUM_ZONES + m;
  const fitRoi2 = roi2 * FIT_ROI_MARGIN ** 2;
  const fitIris2 = irisR2 * FIT_IRIS_MARGIN ** 2;
  const [u0, u1, v0, v1] = tr.box;

  // 2. Mask grid (failed rays count as "far outside") and brightness score
  const maskOffset = M.maskBase + zoneIdx * MASK_N * MASK_N;
  const nodes = new Array(MASK_N * MASK_N).fill(null);
  const visR2 = VIS_RADIUS_MM * VIS_RADIUS_MM;
  let rMin = 1e9;
  for (let j = 0; j < MASK_N; j++) {
    for (let i = 0; i < MASK_N; i++) {
      const r = traceCPU(M, seq, M.GCH, u0 + (u1 - u0) * i / (MASK_N - 1), v0 + (v1 - v0) * j / (MASK_N - 1), dx, 0, dz);
      let value = MASK_RHO_CAP;
      if (r) {
        const s2 = r[0] * r[0] + r[1] * r[1];
        value = Math.min(Math.max(r[4], Math.sqrt(s2) / roi), MASK_RHO_CAP);
        if (r[4] <= 1 && r[2] * r[2] + r[3] * r[3] <= irisR2) {
          rMin = Math.min(rMin, Math.sqrt(s2));
          if (s2 <= visR2 && r[5] > 0) nodes[j * MASK_N + i] = { x: r[0], y: r[1], tau: r[5] };
        }
      }
      M.coefs[maskOffset + j * MASK_N + i] = value;
    }
  }
  const [score, flux] = brightnessScore(nodes, tr.box);

  // 3. Least-squares fits. Failed rays are skipped; escaped-but-near rays
  //    (rho in (1, FIT_RHO_MAX]) are kept so the fit stays accurate at the edge.
  let greenSamples = 0;
  for (let c = 0; c < M.NCH; c++) {
    const jCands = [];   // valid samples inside the iris, where the blur Jacobian is sampled
    const A = Array.from({ length: POLY_TERMS }, () => new Float64Array(POLY_TERMS));
    const Y = Array.from({ length: POLY_TERMS }, () => new Float64Array(POLY_OUTPUTS));
    let count = 0, tauMax = 0;

    for (let a = 0; a < FIT_N; a++) {
      for (let b = 0; b < FIT_N; b++) {
        const qu = CHEB_NODES[a], qv = CHEB_NODES[b];
        const px = (u0 + u1) * 0.5 + (u1 - u0) * 0.5 * qu;
        const py = (v0 + v1) * 0.5 + (v1 - v0) * 0.5 * qv;
        const r = traceCPU(M, seq, c, px, py, dx, 0, dz);
        if (!r || r[4] > FIT_RHO_MAX || r[5] <= 0) continue;
        if (r[0] * r[0] + r[1] * r[1] > fitRoi2) continue;
        if (r[2] * r[2] + r[3] * r[3] > fitIris2) continue;

        const row = chebBasis2D(qu, qv);
        const vals = [r[0], r[1], r[2], r[3], Math.log(Math.max(r[5], 1e-12))];
        for (let i = 0; i < POLY_TERMS; i++) {
          for (let j = 0; j < POLY_TERMS; j++) A[i][j] += row[i] * row[j];
          for (let o = 0; o < POLY_OUTPUTS; o++) Y[i][o] += row[i] * vals[o];
        }
        count++;
        if (r[4] <= 1) {
          if (Math.hypot(r[2], r[3]) <= irisMax) jCands.push([px, py]);
          tauMax = Math.max(tauMax, r[5]);
          rMin = Math.min(rMin, Math.hypot(r[0], r[1]));
        }
      }
    }
    if (c === M.GCH) greenSamples = count;
    const J = robustSunJacobian(M, seq, c, jCands, theta);
    M.coefs.set(J || [0, 0, 0, 0], M.sunJBase + zoneIdx * M.SUN_J_FLOATS + c * 4);

    const ridge = 1e-6 * Math.max(count, 1);
    for (let d = 1; d <= FIT_DEGREES; d++) {
      const nd = (d + 1) * (d + 2) / 2;
      const Ad = Array.from({ length: nd }, (_, i) => Float64Array.from(A[i].subarray(0, nd)));
      const Yd = Array.from({ length: nd }, (_, i) => Float64Array.from(Y[i]));
      for (let i = 0; i < nd; i++) Ad[i][i] += ridge;
      solveLinearSystem(Ad, Yd, nd, POLY_OUTPUTS);

      const base = ((zoneIdx * M.NCH + c) * FIT_DEGREES + (d - 1)) * FIT_STRIDE;
      for (let o = 0; o < POLY_OUTPUTS; o++) {
        for (let t = 0; t < nd; t++) M.coefs[base + o * POLY_TERMS + t] = Yd[t][o];
      }
      M.coefs[base + 105] = Math.log(Math.max(tauMax, 1e-12) * 1.25);   // upper clamp of log(tau)
    }
  }
  if (greenSamples < 8) return false;

  // [u0, u1, v0, v1] then [valid, minSensorRadius, brightness score, on-sensor flux]
  M.zones.set([u0, u1, v0, v1, 1, rMin === 1e9 ? 0 : rMin, score, flux], zoneIdx * 8);
  return true;
}

// Pupil boxes of every ghost and zone. Returns tracks[g][m] = { box } (a zone with valid rays), { syn, src, dir } (a zone
// to be synthesised from zone src, see makeSyntheticZone) or null, and the number of zones. Zones are searched in
// ascending order (blind for a ghost not seen yet, otherwise around the neighbour's box), then descending to fill holes.
async function findZoneBoxes(M, nZcap, auto, dTheta, onProgress) {
  const NG = M.NUM_GHOSTS, R = M.PUPIL_RADIUS;
  const irisMax = M.LENS[M.IRIS_IDX][3], irisR2 = irisMax * irisMax;
  const roi2 = M.roi * M.roi;
  const strict = r => r && r[4] <= 1 && r[2] * r[2] + r[3] * r[3] <= irisR2 && r[0] * r[0] + r[1] * r[1] <= roi2;
  const tracks = Array.from({ length: NG }, () => new Array(nZcap).fill(null));

  let lastYield = performance.now();
  const yieldIfDue = async () => {
    if (performance.now() - lastYield > 40) {
      await new Promise(r => setTimeout(r));
      lastYield = performance.now();
    }
  };
  const scanAt = (g, m, win, cell) => {
    const th = m * dTheta;
    return scanPupilBox(M, M.GHOST_STEPS[g], Math.sin(th), Math.cos(th), strict, win, cell);
  };
  // Search zone m of ghost g around the box of zone m - dir * gap
  const seeded = (g, m, dir, gap) => {
    const n = m - dir * gap, n2 = n - dir;
    const prev = tracks[g][n];
    if (!prev || prev.syn) return null;
    const p2t = n2 >= 0 && n2 < nZcap ? tracks[g][n2] : null;
    const p2 = p2t && !p2t.syn ? p2t.box : null;
    const cell = SEED_CELL_FRAC * Math.min(prev.box[1] - prev.box[0], prev.box[3] - prev.box[2]);
    for (const wide of [false, true]) {
      const box = scanAt(g, m, seedWindow(prev.box, p2, gap, R, wide), cell);
      if (box) return box;
    }
    return null;
  };

  let nZ = nZcap;
  const seen = new Uint8Array(NG);
  let anyPrev = true;
  for (let m = 0; m < nZcap; m++) {
    let any = false;
    for (let g = 0; g < NG; g++) {
      let box = null;
      if (m > 0) box = seeded(g, m, 1, 1) || (m > 1 ? seeded(g, m, 1, 2) : null);
      if (!box && !seen[g]) box = scanAt(g, m, null, 0);
      if (box) {
        tracks[g][m] = { box };
        seen[g] = 1;
        any = true;
      }
      await yieldIfDue();
    }
    onProgress(m + 1, nZcap, 'zone');
    // Automatic zones end after two zones without any ghost reaching the sensor (these only hold fade-outs)
    if (auto && !any && !anyPrev && m >= 2) {
      nZ = m + 1;
      break;
    }
    anyPrev = any;
  }
  for (let m = nZ - 2; m >= 0; m--) {
    for (let g = 0; g < NG; g++) {
      if (tracks[g][m]) continue;
      const box = seeded(g, m, -1, 1) || (m < nZ - 2 ? seeded(g, m, -1, 2) : null);
      if (box) tracks[g][m] = { box };
      await yieldIfDue();
    }
  }
  // Every end and start of a ghost's range of zones gets a synthetic zone beyond it
  for (let g = 0; g < NG; g++) {
    for (let m = 0; m < nZ; m++) {
      const cur = tracks[g][m];
      if (!cur || cur.syn) continue;
      for (const dir of [1, -1]) {
        const n = m + dir;
        if (n >= 0 && n < nZ && !tracks[g][n]) tracks[g][n] = { syn: true, src: m, dir };
      }
    }
  }
  return { tracks, nZ };
}

// Zone n of ghost g synthesised from its neighbour tr.src (see END_BISECT_STEPS): the fit is extrapolated from the two
// zones on that side and the outline mask closes where the rays really leave the ghost. Returns false if the source
// zone has no fit.
function makeSyntheticZone(M, g, n, tr, tracks) {
  const NZ = M.NUM_ZONES, src = tr.src, prv = src - tr.dir;
  const iS = g * NZ + src, iN = g * NZ + n, iP = g * NZ + prv;
  if (!M.zones[iS * 8 + 4]) return false;
  const havePrev = prv >= 0 && prv < NZ && M.zones[iP * 8 + 4] > 0 && !tracks[prv].syn;
  const zS = M.zones.subarray(iS * 8, iS * 8 + 8), zP = M.zones.subarray(iP * 8, iP * 8 + 8);

  // pupil box: linear extrapolation unless the neighbour differs too much to trust
  const box = [0, 1, 2, 3].map(k => zS[k]);
  let extrapolate = false;
  if (havePrev) {
    const wS = zS[1] - zS[0], hS = zS[3] - zS[2], wP = zP[1] - zP[0], hP = zP[3] - zP[2];
    extrapolate = wP > 0.5 * wS && wP < 2 * wS && hP > 0.5 * hS && hP < 2 * hS;
    if (extrapolate) for (let k = 0; k < 4; k++) box[k] = 2 * zS[k] - zP[k];
    if (box[1] - box[0] < 0.5 * (zS[1] - zS[0]) || box[3] - box[2] < 0.5 * (zS[3] - zS[2])) {
      extrapolate = false;
      for (let k = 0; k < 4; k++) box[k] = zS[k];
    }
  }
  M.zones.set([...box, 1, zS[5], 0, 0], iN * 8);

  // polynomial fits: terms extrapolated, log(tau) clamp copied
  const per = M.NCH * FIT_DEGREES;
  for (let b = 0; b < per; b++) {
    const bS = (iS * per + b) * FIT_STRIDE, bN = (iN * per + b) * FIT_STRIDE, bP = (iP * per + b) * FIT_STRIDE;
    for (let k = 0; k < FIT_STRIDE; k++) {
      M.coefs[bN + k] = extrapolate && k < POLY_OUTPUTS * POLY_TERMS ? 2 * M.coefs[bS + k] - M.coefs[bP + k] : M.coefs[bS + k];
    }
  }
  // sun blur Jacobians copied
  const jS = M.sunJBase + iS * M.SUN_J_FLOATS, jN = M.sunJBase + iN * M.SUN_J_FLOATS;
  for (let k = 0; k < M.SUN_J_FLOATS; k++) M.coefs[jN + k] = M.coefs[jS + k];
  // Outline mask: every node that is inside the ghost at zone `src` is closed at the fraction of the step where its ray
  // really leaves the ghost (bisection on the exact trace, the pupil box following the extrapolation above); the mask of
  // the new zone is set so that the interpolated mask reaches 1 exactly there. Nodes outside stay outside.
  const mS = M.maskBase + iS * MASK_N * MASK_N, mN = M.maskBase + iN * MASK_N * MASK_N;
  const seq = M.GHOST_STEPS[g], roi = M.roi;
  const th0 = src * M.D_THETA;
  const rhoAt = (i, j, f) => {
    const th = th0 + tr.dir * f * M.D_THETA, dx = Math.sin(th), dz = Math.cos(th);
    const u = zS[0] + f * (box[0] - zS[0]), u1 = zS[1] + f * (box[1] - zS[1]);
    const v = zS[2] + f * (box[2] - zS[2]), v1 = zS[3] + f * (box[3] - zS[3]);
    const r = traceCPU(M, seq, M.GCH, u + (u1 - u) * i / (MASK_N - 1), v + (v1 - v) * j / (MASK_N - 1), dx, 0, dz);
    return r ? Math.max(r[4], Math.hypot(r[0], r[1]) / roi) : MASK_RHO_CAP;
  };
  for (let j = 0; j < MASK_N; j++) {
    for (let i = 0; i < MASK_N; i++) {
      const rho0 = M.coefs[mS + j * MASK_N + i];
      let value;
      if (rho0 >= 1) {
        value = rho0 + 1;
      } else {
        let lo = 0, hi = 1;
        if (rhoAt(i, j, 1) <= 1) lo = 1;
        else for (let it = 0; it < END_BISECT_STEPS; it++) {
          const mid = (lo + hi) / 2;
          if (rhoAt(i, j, mid) <= 1) lo = mid; else hi = mid;
        }
        const fq = Math.max(lo, END_MIN_FRACTION);
        value = Math.min(rho0 + SYN_MASK_MAX_RAISE, rho0 + (1 - rho0) / fq + 1e-3);
      }
      M.coefs[mN + j * MASK_N + i] = value;
    }
  }
  return true;
}

// opts.roi: sensor radius (mm) that must be covered, normally the half diagonal of the displayed image
// opts.zones: { auto, maxDeg, count } (automatic zone range, or a maximum angle and a number of zones)
async function fitGhostPolynomials(M, onProgress, opts = {}) {
  const t0 = performance.now();
  M.roi = Math.max(MIN_ROI_MM, (opts.roi || 0) * ROI_PER_IMAGE_RADIUS);
  const zs = opts.zones || {};
  const auto = zs.auto !== false;
  let dTheta, nZcap;
  if (auto) {
    dTheta = AUTO_ZONE_STEP;
    nZcap = Math.round(AUTO_ZONE_CAP / dTheta) + 1;
  } else {
    nZcap = Math.max(2, Math.min(MAX_ZONES, Math.round(zs.count || DEFAULT_NUM_ZONES)));
    const maxDeg = Math.max(1, Math.min(MAX_ZONE_DEG, +zs.maxDeg || DEFAULT_MAX_ZONE_DEG));
    dTheta = maxDeg * Math.PI / 180 / (nZcap - 1);
  }
  M.zoneAuto = auto;
  M.D_THETA = dTheta;
  M.NUM_ZONES = nZcap;    // provisional: the search below needs no zone-indexed storage

  const { tracks, nZ } = await findZoneBoxes(M, nZcap, auto, dTheta, onProgress);
  M.NUM_ZONES = nZ;
  M.MAX_ZONE_ANGLE = dTheta * (nZ - 1);

  const nGZ = M.NUM_GHOSTS * nZ;
  const fitFloats = nGZ * M.NCH * FIT_DEGREES * FIT_STRIDE;
  M.zones = new Float32Array(nGZ * 8);
  M.maskBase = fitFloats;
  M.sunJBase = fitFloats + nGZ * MASK_N * MASK_N;
  M.coefs = new Float32Array(M.sunJBase + nGZ * M.SUN_J_FLOATS);

  for (let g = 0; g < M.NUM_GHOSTS; g++) {
    onProgress(g + 1, M.NUM_GHOSTS, 'ghost');
    await new Promise(r => setTimeout(r));       // keep the UI responsive
    for (let m = 0; m < nZ; m++) {
      const tr = tracks[g][m];
      if (tr && !tr.syn) fitZone(M, g, m, tr);
    }
    for (let m = 0; m < nZ; m++) {
      const tr = tracks[g][m];
      if (tr && tr.syn) makeSyntheticZone(M, g, m, tr, tracks[g]);
    }
  }
  M.ranking = rankGhosts(M);
  if (opts.keepTracks) M.zoneTracks = tracks;   // diagnostics
  M.fitMs = performance.now() - t0;
}

// ---- Ghost brightness ranking and culling -------------------------------------
// Score of a ghost = the highest brightness score over all light angles (fully open iris).
// Ghosts that never reach the sensor ROI get no score and are dropped.
function rankGhosts(M) {
  const ranking = [];
  for (let g = 0; g < M.NUM_GHOSTS; g++) {
    let best = 0;
    for (let m = 0; m < M.NUM_ZONES; m++) {
      const z = (g * M.NUM_ZONES + m) * 8;
      if (M.zones[z + 4]) best = Math.max(best, M.zones[z + 6]);
    }
    if (best > 0) ranking.push({ g, score: best });
  }
  ranking.sort((a, b) => b.score - a.score);
  return ranking;
}

// Render model holding only the brightest `keepFraction` of the ghosts, brightest first.
// The returned object shares everything lens-related with the full model M, but has its own
// (re-indexed) ghost tables, so only those ghosts are uploaded to the GPU.
function subsetGhosts(M, keepFraction) {
  const ranking = M.ranking;
  const count = ranking.length ? Math.min(ranking.length, Math.max(1, Math.ceil(keepFraction * ranking.length - 1e-9))) : 0;
  const kept = ranking.slice(0, count);

  const NZ = M.NUM_ZONES;
  const fitPerGhost = NZ * M.NCH * FIT_DEGREES * FIT_STRIDE;
  const maskPerGhost = NZ * MASK_N * MASK_N;
  const jPerGhost = NZ * M.SUN_J_FLOATS;
  const zones = new Float32Array(count * NZ * 8);
  const coefs = new Float32Array(count * (fitPerGhost + maskPerGhost + jPerGhost));
  const maskBase = count * fitPerGhost;
  const sunJBase = maskBase + count * maskPerGhost;
  kept.forEach(({ g }, k) => {
    zones.set(M.zones.subarray(g * NZ * 8, (g + 1) * NZ * 8), k * NZ * 8);
    coefs.set(M.coefs.subarray(g * fitPerGhost, (g + 1) * fitPerGhost), k * fitPerGhost);
    coefs.set(M.coefs.subarray(M.maskBase + g * maskPerGhost, M.maskBase + (g + 1) * maskPerGhost), maskBase + k * maskPerGhost);
    coefs.set(M.coefs.subarray(M.sunJBase + g * jPerGhost, M.sunJBase + (g + 1) * jPerGhost), sunJBase + k * jPerGhost);
  });
  return Object.assign({}, M, {
    ghosts: kept.map(({ g }) => M.ghosts[g]),
    GHOST_STEPS: kept.map(({ g }) => M.GHOST_STEPS[g]),
    ghostScore: kept.map(k => k.score),
    NUM_GHOSTS: count, zones, coefs, maskBase, sunJBase,
    TOTAL_GHOSTS: M.NUM_GHOSTS, FIT_GHOSTS: ranking.length,
  });
}

// ---- Footprint of a ghost on the sensor (sample budget of the splatter) ------------
const FOOT_GRID = 13;

// Linear size (mm) of the image of one zone's ghost (green channel, polynomial degree deg: sqrt of the area
// swept by the pupil map, folds counted with their multiplicity) and of the sun's image per radian of sun
// radius. Evaluated lazily per zone and cached on the model. Returns [sizeMm, sunMmPerRad].
function zoneFootprint(M, zone, deg) {
  let cache = M._foot;
  if (!cache || cache.deg !== deg) cache = M._foot = { deg, size: new Float32Array(M.zones.length / 8).fill(-1), sun: new Float32Array(M.zones.length / 8) };
  if (cache.size[zone] >= 0) return [cache.size[zone], cache.sun[zone]];

  const N = FOOT_GRID, dq = 2 / (N - 1), c = M.coefs;
  const base = ((zone * M.NCH + M.GCH) * FIT_DEGREES + (deg - 1)) * FIT_STRIDE;
  let sum = 0;
  if (M.zones[zone * 8 + 4]) {
    for (let j = 0; j < N; j++) {
      for (let i = 0; i < N; i++) {
        const qx = -1 + i * dq, qy = -1 + j * dq;
        if (maskAtCPU(M, zone, qx, qy) > 1) continue;
        // Chebyshev T_i(q) and T_i'(q)
        const T = [1, qx], U = [0, 1], V = [1, qy], W = [0, 1];
        for (let k = 2; k <= deg; k++) {
          T.push(2 * qx * T[k - 1] - T[k - 2]); U.push(2 * T[k - 1] + 2 * qx * U[k - 1] - U[k - 2]);
          V.push(2 * qy * V[k - 1] - V[k - 2]); W.push(2 * V[k - 1] + 2 * qy * W[k - 1] - W[k - 2]);
        }
        let xx = 0, xy = 0, yx = 0, yy = 0, n = 0;
        for (let D = 0; D <= deg; D++) {
          for (let b = 0; b <= D; b++, n++) {
            const a = D - b, c0 = c[base + n], c1 = c[base + POLY_TERMS + n];
            xx += c0 * U[a] * V[b]; xy += c0 * T[a] * W[b]; yx += c1 * U[a] * V[b]; yy += c1 * T[a] * W[b];
          }
        }
        sum += Math.abs(xx * yy - xy * yx);
      }
    }
  }
  const j = M.sunJBase + zone * M.SUN_J_FLOATS + 4 * M.GCH;   // green blur Jacobian, mm per unit sun offset
  cache.size[zone] = Math.sqrt(sum * dq * dq);
  cache.sun[zone] = Math.sqrt(Math.abs(c[j] * c[j + 3] - c[j + 1] * c[j + 2]));
  return [cache.size[zone], cache.sun[zone]];
}

// Bilinear outline mask of a zone at q (same lookup as evalMask in shaders.js)
function maskAtCPU(M, zone, qx, qy) {
  const u = Math.min(Math.max(qx * 0.5 + 0.5, 0), 1) * (MASK_N - 1), v = Math.min(Math.max(qy * 0.5 + 0.5, 0), 1) * (MASK_N - 1);
  const i0 = Math.min(Math.floor(u), MASK_N - 2), j0 = Math.min(Math.floor(v), MASK_N - 2);
  const fx = u - i0, fy = v - j0;
  const b = M.maskBase + zone * MASK_N * MASK_N + j0 * MASK_N + i0, c = M.coefs;
  return (c[b] * (1 - fx) + c[b + 1] * fx) * (1 - fy) + (c[b + MASK_N] * (1 - fx) + c[b + MASK_N + 1] * fx) * fy;
}

// Expected number of pixels (pitch pxPerMm) a ghost covers for the light direction L, and its flux (the sum of
// its image, fully open iris): the image of its pupil plus the blur of the sun disk (radius sunRad rad) around
// it, interpolated between the two zones of L. Returns [pixels, flux].
function ghostFootprint(M, g, L, sunRad, deg, pxPerMm) {
  const NZ = M.NUM_ZONES;
  const theta = Math.acos(Math.max(-1, Math.min(1, L[2])));
  const zone = Math.min(NZ - 2, Math.max(0, Math.floor(theta / M.D_THETA)));
  const f = Math.min(1, Math.max(0, theta / M.D_THETA - zone));
  const z0 = g * NZ + zone;
  const [s0, b0] = zoneFootprint(M, z0, deg), [s1, b1] = zoneFootprint(M, z0 + 1, deg);
  const size = s0 + (s1 - s0) * f, blur = b0 + (b1 - b0) * f;
  const len = (size + 2 * blur * sunRad) * pxPerMm;
  return [len * len, M.zones[z0 * 8 + 7] + (M.zones[(z0 + 1) * 8 + 7] - M.zones[z0 * 8 + 7]) * f];
}

// ---- Ghost culling for the current light direction -----------------------------
// Ghosts that cannot reach the image for the current light direction (no valid pupil
// region, footprint entirely outside the sensor, or - with minScore > 0 - too dim to be
// visible) are dropped. The test spans all zone pairs the jittered light can touch.
function activeGhosts(M, L, jitterRad, sensorRadiusMm, iso, minScore = 0) {
  const theta = Math.acos(Math.max(-1, Math.min(1, L[2])));
  const out = [];
  const NZ = M.NUM_ZONES, D_THETA = M.D_THETA;
  if (theta - jitterRad >= (NZ - 1) * D_THETA) return new Uint32Array(0);

  const lo = Math.min(NZ - 2, Math.max(0, Math.floor((theta - jitterRad) / D_THETA)));
  const hi = Math.min(NZ - 2, Math.floor((theta + jitterRad) / D_THETA));
  const first = iso >= 0 ? iso : 0, last = iso >= 0 ? iso : M.NUM_GHOSTS - 1;

  for (let g = first; g <= last && g < M.NUM_GHOSTS; g++) {
    for (let m = lo; m <= hi; m++) {
      const z0 = (g * NZ + m) * 8, z1 = z0 + 8;
      if (!M.zones[z0 + 4] || !M.zones[z1 + 4]) continue;
      const rMin = 0.9 * Math.min(M.zones[z0 + 5], M.zones[z1 + 5]) - 1;
      if (rMin > sensorRadiusMm) continue;
      if (iso < 0 && Math.max(M.zones[z0 + 6], M.zones[z1 + 6]) < minScore) continue;
      out.push(g);
      break;
    }
  }
  return new Uint32Array(out);
}