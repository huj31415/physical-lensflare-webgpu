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
function tuneCoatingDesign(design, nGlass, vGlass = 0) {
  const mats = design.layers.map(l => l[0]);
  const cost = q => {
    if (q.some(x => !(x >= 0.03 && x <= 5))) return 1e3;
    let sum = 0, worst = 0;
    for (const wl of COAT_TUNE_WL) {
      const nl = mats.map(n => dispersedIndex(n, wl));
      const d = mats.map((n, i) => q[i] * 550 / (4 * n));
      const ns = dispersedIndex(nGlass, wl, vGlass);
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
    const vA = k ? M.ABBE[k - 1] : 0, vB = M.ABBE[k];     // Abbe numbers (0: default dispersion)
    const airA = nA <= 1.0001, airB = nB <= 1.0001;
    let layers = [];
    if (airA !== airB && M.coatDesign) {
      const glass = airA ? nB : nA, vGlass = airA ? vB : vA;
      const key = glass.toFixed(4) + '/' + vGlass;
      if (!tuned.has(key)) {
        const d = M.coatDesign;
        const qw = d.tune ? tuneCoatingDesign(d, glass, vGlass) : d.layers.map(l => l[1]);
        tuned.set(key, d.layers.map((l, i) => [l[0], qw[i]]));
      }
      layers = tuned.get(key);                                   // air side first
      if (!airA) layers = layers.slice().reverse();              // order from A to B
    }
    M.coatLayersUsed[k] = layers.length ? (airA ? layers : layers.slice().reverse()).map(l => l.slice()) : null;
    for (let side = 0; side < 2; side++) {
      const stack = side ? layers.slice().reverse() : layers;
      const n0 = side ? nB : nA, ns = side ? nA : nB, v0 = side ? vB : vA, vs = side ? vA : vB;
      const d = stack.map(([n, qw]) => qw * M.coatLambda0[k] / (4 * n));
      const o0 = (k * 2 + side) * (N + 1) * F;
      for (let ch = 0; ch < M.NCH; ch++) {
        const wls = [], nl = [], n0w = [], nsw = [];
        let cc = 1;
        for (let s = 0; s < S; s++) {
          const wl = M.CH.wl[ch] + COAT_BAND_NM * (2 * s / (S - 1) - 1);
          wls.push(wl);
          nl.push(stack.map(([n]) => dispersedIndex(n, wl)));
          n0w.push(dispersedIndex(n0, wl, v0)); nsw.push(dispersedIndex(ns, wl, vs));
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