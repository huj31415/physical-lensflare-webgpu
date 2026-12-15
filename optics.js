// ===========================================================================
// optics.js — lens parsing, ghost enumeration, CPU ray tracer and the
// polynomial/mask fitting used by the "Polynomial" method.
// Everything here is lens-independent state-free: buildLensModel() returns a
// self-contained model object so lenses can be swapped at runtime.
// ===========================================================================

// ---- Configuration shared by the CPU fit and the WGSL code ----------------
const WAVELENGTHS_NM = [650, 550, 450];        // R, G, B
const SENSOR_WIDTH = 36;                       // mm
const NUM_ZONES = 17;                          // off-axis angle slices
const MAX_ZONE_ANGLE = 50 * Math.PI / 180;     // covers the sun sliders' range
const D_THETA = MAX_ZONE_ANGLE / (NUM_ZONES - 1);

const STEP_STRIDE = 64;     // u32 per ghost in the step buffer (= workgroup size)
const MAX_SURFACES = 32;    // lens table lives in 64 vec4 of workgroup memory

// Polynomial fit layout (per zone, channel and degree):
//   5 outputs (sensor x/y, aperture x/y, tau) x 21 terms, then tauMax.
const FIT_DEGREES = 5;
const POLY_TERMS = 21;      // total degree <= 5
const POLY_OUTPUTS = 5;
const FIT_STRIDE = 112;     // 105 coefficients + tauMax + padding

const SCAN_N = 29;          // coarse scan resolution for the pupil bounding box
const FIT_N = 16;           // Chebyshev nodes per axis for the least-squares fit
const MASK_N = 24;          // per-zone lookup grid of rho (ghost outline)
const MASK_RHO_CAP = 4;     // value stored where the trace fails or escapes
const FIT_RHO_MAX = 1.3;    // fit only rays that are valid or near-valid

// Coatings
const COAT_FLAT = 0.15;         // legacy: flat multiplier on Fresnel reflectance
const COAT_MIN_INDEX = 1.38;    // MgF2, supplement: n1 = max(sqrt(n0*n2), 1.38)
const COAT_LAMBDA0_NM = 550;    // quarter-wave design wavelength
const COAT_SPREAD_NM = 40;      // per-surface variation so ghosts get different tints

// ---- PBRT lens parsing -----------------------------------------------------
function lensLabel(text, index) {
  const first = text.split('\n').map(l => l.trim()).find(l => l.startsWith('#')) || `lens ${index}`;
  const title = first.replace(/^#\s*/, '').replace(/"/g, '').trim();
  const scaled = text.match(/Scaled to ([\d.]+) mm/i);
  return `${index + 1}. ${title}${scaled ? ` (scaled to ${scaled[1]} mm)` : ''}`;
}

function parsePBRTLens(datText) {
  const LENS = [];                 // [radius, thicknessToNext, n, semiAperture]
  let IRIS_IDX = -1;

  for (const rawLine of datText.split('\n')) {
    const line = rawLine.split('#')[0].trim();
    if (!line) continue;
    const vals = line.split(/\s+/).map(Number);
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
  const BFD = -y / u;
  LENS[LENS.length - 1][1] = BFD;  // sensor sits at the paraxial focus (object at infinity)

  return { LENS, IRIS_IDX, FOCAL_LENGTH: -1.0 / u, BFD };
}

// ---- Model: geometry, dispersion, ghost enumeration ------------------------
function buildLensModel(datText, index) {
  const { LENS, IRIS_IDX, FOCAL_LENGTH } = parsePBRTLens(datText);
  const NUM_SURFACES = LENS.length;
  if (NUM_SURFACES > MAX_SURFACES) throw new Error(`lens has ${NUM_SURFACES} surfaces (max ${MAX_SURFACES})`);

  const Z_POS = [0];
  for (let k = 0; k < NUM_SURFACES; k++) Z_POS.push(Z_POS[k] + LENS[k][1]);

  // Dispersion-adjusted index per [channel][surface] (simple Cauchy-like model)
  const IOR = WAVELENGTHS_NM.map(wl =>
    LENS.map(s => (s[2] > 1.0001 ? s[2] + (s[2] - 1) * 0.035 * ((550 / wl) ** 2 - 1) : 1)));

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
    Z_POS, Z_SENSOR: Z_POS[NUM_SURFACES],
    IOR, coatLambda0, ghosts, NUM_GHOSTS: ghosts.length, GHOST_STEPS,
    coatMode: 1, zones: null, coefs: null, maskBase: 0, fitMs: 0,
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
        const nBeforeG = k ? IOR[1][k - 1] : 1;
        const nCoat = Math.max(Math.sqrt(nBeforeG * IOR[1][k]), COAT_MIN_INDEX);
        const d1 = M.coatLambda0[k] / (4 * nCoat);
        Rf = coatedReflectance(cosI, WAVELENGTHS_NM[ch], d1, n1, nCoat, n2);
      }
      tau *= Rf;
      dx += 2 * cosI * nx; dy += 2 * cosI * ny; dz += 2 * cosI * nz;
    } else {
      if (sin2T >= 1) return null;
      if (coatMode !== 1) tau *= 1 - Rf;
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
//  * a MASK_N x MASK_N grid of rho (max normalised radius) -> exact ghost outline,
//  * for every channel and every degree 1..5 its own least-squares polynomial for
//    sensor xy, aperture xy and tau (separate fits: truncating a degree-5 fit is
//    only optimal with complete sampling, which masked samples break).
const CHEB_NODES = Array.from({ length: FIT_N }, (_, i) => Math.cos(Math.PI * (i + 0.5) / FIT_N));

function fitZone(M, g, m) {
  const seq = M.GHOST_STEPS[g];
  const R = M.PUPIL_RADIUS;
  const irisR2 = M.LENS[M.IRIS_IDX][3] ** 2;
  const theta = m * D_THETA, dx = Math.sin(theta), dz = Math.cos(theta);
  const zoneIdx = g * NUM_ZONES + m;

  // 1. Coarse scan (green) for the bounding box of rays that reach the sensor
  const step = (2 * R) / (SCAN_N - 1);
  let u0 = 1e9, u1 = -1e9, v0 = 1e9, v1 = -1e9, valid = 0;
  for (let a = 0; a < SCAN_N; a++) {
    for (let b = 0; b < SCAN_N; b++) {
      const u = -R + a * step, v = -R + b * step;
      if (u * u + v * v > R * R) continue;
      const r = traceCPU(M, seq, 1, u, v, dx, 0, dz);
      if (r && r[4] <= 1 && r[2] * r[2] + r[3] * r[3] <= irisR2) {
        valid++;
        u0 = Math.min(u0, u); u1 = Math.max(u1, u);
        v0 = Math.min(v0, v); v1 = Math.max(v1, v);
      }
    }
  }
  if (valid < 3) return false;

  // Pad by 1.5 cells (red/blue shift slightly) and clamp to the pupil
  const pad = 1.5 * step;
  u0 = Math.max(-R, u0 - pad); u1 = Math.min(R, u1 + pad);
  v0 = Math.max(-R, v0 - pad); v1 = Math.min(R, v1 + pad);

  // 2. rho mask on a uniform grid (failed rays count as "far outside")
  const maskOffset = M.maskBase + zoneIdx * MASK_N * MASK_N;
  for (let j = 0; j < MASK_N; j++) {
    for (let i = 0; i < MASK_N; i++) {
      const r = traceCPU(M, seq, 1, u0 + (u1 - u0) * i / (MASK_N - 1), v0 + (v1 - v0) * j / (MASK_N - 1), dx, 0, dz);
      M.coefs[maskOffset + j * MASK_N + i] = r ? Math.min(r[4], MASK_RHO_CAP) : MASK_RHO_CAP;
    }
  }

  // 3. Least-squares fits. Failed rays are skipped; escaped-but-near rays
  //    (rho in (1, FIT_RHO_MAX]) are kept so the fit stays accurate at the edge.
  let rMin = 1e9, greenSamples = 0;
  for (let c = 0; c < 3; c++) {
    const A = Array.from({ length: POLY_TERMS }, () => new Float64Array(POLY_TERMS));
    const Y = Array.from({ length: POLY_TERMS }, () => new Float64Array(POLY_OUTPUTS));
    let count = 0, tauMax = 0;

    for (let a = 0; a < FIT_N; a++) {
      for (let b = 0; b < FIT_N; b++) {
        const qu = CHEB_NODES[a], qv = CHEB_NODES[b];
        const px = (u0 + u1) * 0.5 + (u1 - u0) * 0.5 * qu;
        const py = (v0 + v1) * 0.5 + (v1 - v0) * 0.5 * qv;
        const r = traceCPU(M, seq, c, px, py, dx, 0, dz);
        if (!r || r[4] > FIT_RHO_MAX) continue;

        const row = chebBasis2D(qu, qv);
        const vals = [r[0], r[1], r[2], r[3], r[5]];
        for (let i = 0; i < POLY_TERMS; i++) {
          for (let j = 0; j < POLY_TERMS; j++) A[i][j] += row[i] * row[j];
          for (let o = 0; o < POLY_OUTPUTS; o++) Y[i][o] += row[i] * vals[o];
        }
        count++;
        if (r[4] <= 1) {
          tauMax = Math.max(tauMax, r[5]);
          rMin = Math.min(rMin, Math.hypot(r[0], r[1]));
        }
      }
    }
    if (c === 1) greenSamples = count;

    const ridge = 1e-6 * Math.max(count, 1);
    for (let d = 1; d <= FIT_DEGREES; d++) {
      const nd = (d + 1) * (d + 2) / 2;
      const Ad = Array.from({ length: nd }, (_, i) => Float64Array.from(A[i].subarray(0, nd)));
      const Yd = Array.from({ length: nd }, (_, i) => Float64Array.from(Y[i]));
      for (let i = 0; i < nd; i++) Ad[i][i] += ridge;
      solveLinearSystem(Ad, Yd, nd, POLY_OUTPUTS);

      const base = ((zoneIdx * 3 + c) * FIT_DEGREES + (d - 1)) * FIT_STRIDE;
      for (let o = 0; o < POLY_OUTPUTS; o++) {
        for (let t = 0; t < nd; t++) M.coefs[base + o * POLY_TERMS + t] = Yd[t][o];
      }
      M.coefs[base + 105] = tauMax * 1.25;
    }
  }
  if (greenSamples < 8) return false;

  // [u0, u1, v0, v1] then [valid, minSensorRadius, 0, 0]
  M.zones.set([u0, u1, v0, v1, 1, rMin === 1e9 ? 0 : rMin, 0, 0], zoneIdx * 8);
  return true;
}

async function fitGhostPolynomials(M, onProgress) {
  const t0 = performance.now();
  const nGZ = M.NUM_GHOSTS * NUM_ZONES;
  const fitFloats = nGZ * 3 * FIT_DEGREES * FIT_STRIDE;
  M.zones = new Float32Array(nGZ * 8);
  M.maskBase = fitFloats;
  M.coefs = new Float32Array(fitFloats + nGZ * MASK_N * MASK_N);

  for (let g = 0; g < M.NUM_GHOSTS; g++) {
    onProgress(g + 1, M.NUM_GHOSTS);
    await new Promise(r => setTimeout(r));       // keep the UI responsive
    for (let m = 0; m < NUM_ZONES; m++) fitZone(M, g, m);
  }
  M.fitMs = performance.now() - t0;
}

// ---- Ghost culling -------------------------------------------------------------
// Ghosts that cannot reach the image for the current light direction (no valid
// pupil region, or their footprint lies entirely outside the sensor) are dropped.
// The test spans all zone pairs the jittered light can touch.
function activeGhosts(M, L, jitterRad, sensorRadiusMm, iso) {
  const theta = Math.acos(Math.max(-1, Math.min(1, L[2])));
  const out = [];
  if (theta - jitterRad >= (NUM_ZONES - 1) * D_THETA) return new Uint32Array(0);

  const lo = Math.min(NUM_ZONES - 2, Math.max(0, Math.floor((theta - jitterRad) / D_THETA)));
  const hi = Math.min(NUM_ZONES - 2, Math.floor((theta + jitterRad) / D_THETA));
  const first = iso >= 0 ? iso : 0, last = iso >= 0 ? iso : M.NUM_GHOSTS - 1;

  for (let g = first; g <= last && g < M.NUM_GHOSTS; g++) {
    for (let m = lo; m <= hi; m++) {
      const z0 = (g * NUM_ZONES + m) * 8, z1 = z0 + 8;
      if (!M.zones[z0 + 4] || !M.zones[z1 + 4]) continue;
      const rMin = 0.9 * Math.min(M.zones[z0 + 5], M.zones[z1 + 5]) - 1;
      if (rMin <= sensorRadiusMm) { out.push(g); break; }
    }
  }
  return new Uint32Array(out);
}