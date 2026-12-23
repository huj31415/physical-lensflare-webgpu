// ===========================================================================
// waves.js: extra wavelengths for the ghosts whose colours come apart.
//
// A ghost is fitted (and stored) at three wavelengths: 620, 530 and 470 nm. A strongly dispersed one then shows as
// three separate coloured images. Such a ghost is drawn at five or seven wavelengths instead. The ones in between are
// not fitted: everything a grid vertex needs changes smoothly along x = 1 / lambda^2 (in which the index of refraction
// is linear), so the ray paths are interpolated with the parabola through the three fitted wavelengths.
// Only the paths: red, green and blue keep the brightness of their own fitted wavelength, spread over more images. The extra
// wavelengths smooth the fringes, they do not change the colour of the ghost (nor how it compares with its neighbours).
//
// A "wave" is an index into WAVES: 0-2 the fitted wavelengths on their own, 3-7 the set of five, 8-14 the set of seven.
// The shaders draw one grid per (ghost, wave) of the ghost list. A model fitted at five wavelengths (CHANNEL_SETS[5])
// always uses waves 3-7, straight from its fits.
// ===========================================================================
const MAX_WAVES = 7;
const WAVE_FIRST = { 3: 0, 5: 3, 7: 8 };      // number of wavelengths -> the first wave of the set

// wl: wavelength (nm), rgb: what it adds to (R, G, B) per unit energy, ch: the fitted channel (R, G, B) it is, or 9: none,
// lag: weights of the three fitted channels
const WAVES = (() => {
  const inv = l => 1 / (l * l), fitted = CHANNEL_SETS[3].wl.map(inv);
  const lagrange = x => fitted.map((a, p) => fitted.reduce((q, b, r) => (r === p ? q : q * (x - b) / (a - b)), 1));
  const wave = (wl, rgb, ch) => ({ wl, rgb, ch, lag: ch < 3 ? [0, 1, 2].map(c => (c === ch ? 1 : 0)) : lagrange(inv(wl)) });
  // seven: 620, 530 and 470 nm and two in each gap at equal steps of x. Colours as in CHANNEL_SETS: hat functions over
  // that axis, every colour component sums to 1
  const between = (a, b, f) => 1 / Math.sqrt(inv(a) + (inv(b) - inv(a)) * f);
  const wl7 = [620, between(620, 530, 1 / 3), between(620, 530, 2 / 3), 530, between(530, 470, 1 / 3), between(530, 470, 2 / 3), 470];
  const r = [1 / 2, 1 / 3, 1 / 6, 0, 0, 0, 0], g = [0, 1 / 9, 2 / 9, 1 / 3, 2 / 9, 1 / 9, 0];
  return [
    ...CHANNEL_SETS[3].wl.map((wl, c) => wave(wl, CHANNEL_SETS[3].rgb[c], c)),
    ...CHANNEL_SETS[5].wl.map((wl, c) => wave(wl, CHANNEL_SETS[5].rgb[c], c % 2 ? 9 : c / 2)),
    ...wl7.map((wl, c) => wave(wl, [r[c], g[c], r[6 - c]], c % 3 ? 9 : c / 3)),
  ];
})();
// ---- Which ghosts get more ---------------------------------------------------------------------
// The scale the colour gaps are measured at: 1080 rows, 70 degrees vertical field of view
const WAVE_VIEW = { height: 1080, fov: 70 };
// A ghost that never gets brighter than this display level (0-1) stays at three wavelengths: nobody sees its fringes
const WAVE_MIN_LEVEL = 8 / 255;
const WAVE_MIN_BLUR = 1.5;      // pixels: a gap below this is never seen, however sharp the ghost

// Per ghost (brightness rank) of a fit: the largest distance between neighbouring fitted colours, over all light angles at
// which it has at least a tenth of its peak brightness, in widths of the image of the sun (at sun size 1), and per zone
// the mean transmittances of the three colours relative to the largest. Computed when first asked for and kept with the fit (M.ranking, which its
// subsets share).
const colourData = new WeakMap();
function ghostColours(M, k) {
  let all = colourData.get(M.ranking);
  if (!all) colourData.set(M.ranking, all = []);
  if (all[k]) return all[k];
  const NZ = M.NUM_ZONES, Z = M.zones, c = M.coefs;
  const K = WAVE_VIEW.height / 2 / Math.tan(WAVE_VIEW.fov * Math.PI / 360) / M.FOCAL_LENGTH;
  const tint = new Float32Array(NZ * 3);
  let peak = 0, gap = 0;
  for (let m = 0; m < NZ; m++) peak = Math.max(peak, Z[(k * NZ + m) * 8 + 6]);
  for (let m = 0; m < NZ; m++) {
    const zone = k * NZ + m, a = zone * 8;
    if (!Z[a + 4] || (m && Z[a + 7] <= Z[a - 1])) continue;
    const sum = [0, 0, 0];
    let red = 0, blue = 0;
    for (let i = 0; i < 9; i++) {
      for (let j = 0; j < 5; j++) {
        const qx = -1 + (2 * i + 1) / 9, qy = (j + 0.5) / 5;    // (the ghost is symmetric in y)
        if (maskAtCPU(M, zone, qx, qy) > 1) continue;
        const b = chebBasis2D(qx, qy), s = [0, 0, 0, 0, 0, 0], tau = [0, 0, 0];
        for (let ch = 0; ch < 3; ch++) {
          const base = ((zone * M.NCH + ch) * FIT_DEGREES + FIT_DEGREES - 1) * FIT_STRIDE;
          let lt = 0;
          for (let t = 0; t < POLY_TERMS; t++) {
            s[ch * 2] += c[base + t] * b[t];
            s[ch * 2 + 1] += c[base + POLY_TERMS + t] * b[t];
            lt += c[base + 4 * POLY_TERMS + t] * b[t];
          }
          tau[ch] = Math.exp(Math.min(lt, c[base + 5 * POLY_TERMS]));
          sum[ch] += tau[ch];
        }
        red += tau[1] * Math.hypot(s[0] - s[2], s[1] - s[3]);
        blue += tau[1] * Math.hypot(s[4] - s[2], s[5] - s[3]);
      }
    }
    if (!sum[1]) continue;
    tint.set(sum.map(t => t / Math.max(...sum)), m * 3);   // (only the ratios are used)
    if (Z[a + 6] < 0.1 * peak) continue;
    const j = M.sunJBase + zone * M.SUN_J_FLOATS + 4;            // green: d sensor / d theta, d sensor / d phi
    const blur = 2 * SUN_ANGULAR_RADIUS * K * Math.min(Math.hypot(c[j], c[j + 1]), Math.hypot(c[j + 2], c[j + 3]));
    gap = Math.max(gap, Math.max(red, blue) / sum[1] * K / Math.max(blur, WAVE_MIN_BLUR));
  }
  return (all[k] = { gap, tint });
}

// Wavelengths of a ghost: the fewest that keep neighbouring colours within `limit` sun widths of each other, at most `max`.
// It does not depend on the light angle: a ghost whose number changed under way would pop.
function wavesForGap(gap, max, limit, sunScale) {
  const g = gap / Math.max(sunScale, 0.25);
  return max < 5 || g <= limit ? 3 : max < 7 || g / 2 <= limit ? 5 : 7;
}
// The peak brightness score (M.ghostScore) of a ghost that just reaches WAVE_MIN_LEVEL
const waveMinScore = (M, exposure) => -Math.log(1 - WAVE_MIN_LEVEL) / exposure * (WAVE_VIEW.height / 2 / Math.tan(WAVE_VIEW.fov * Math.PI / 360) / M.FOCAL_LENGTH) ** 2;
// opts: { max, limit, sunScale, exposure }
function ghostWaves(M, k, opts) {
  if (M.NCH !== 3) return M.NCH;
  if (opts.max < 5 || M.ghostScore[k] < waveMinScore(M, opts.exposure)) return 3;
  return wavesForGap(ghostColours(M, k).gap, opts.max, opts.limit, opts.sunScale);
}

// Relative transmittances of the three colours of ghost k at off-axis angle theta
function ghostTint(M, k, theta) {
  const at = zoneInterval(M, k, theta);
  if (M.NCH !== 3 || !at) return [1, 1, 1];
  const { tint } = ghostColours(M, k), [m, f] = at;
  return [0, 1, 2].map(c => tint[m * 3 + c] * (1 - f) + tint[m * 3 + 3 + c] * f);
}

// What an image of one wave adds to R, G and B: brightness x colour. The colour has a largest component of 1 and is packed
// into 24 bits (R lowest). A vertex evaluated from the fit has the brightness [transmittance x rgb] summed over the colours
// for a wave between the fitted ones, else the transmittance of its channel; `fit` is the factor on it. A traced vertex
// has the transmittance at the wavelength itself, with the factor `traced` (at most 4: the colours of a ghost that is about
// to vanish can differ by any amount). The same as gridColour() in flare_data.glsl (exportFit.js).
function gridColour(tint, wave) {
  const { rgb, ch, lag } = WAVES[wave];
  let e = rgb, fit = Math.max(...rgb), traced = fit;
  if (ch > 4) {
    const own = rgb.map((w, c) => w * tint[c]), sum = own[0] + own[1] + own[2];
    if (sum > 0) {
      e = own;
      fit = Math.max(...e) / sum;
      const l = tint.map(t => Math.log(Math.max(t, 1e-30)));
      const lw = Math.min(Math.max(l[0] * lag[0] + l[1] * lag[1] + l[2] * lag[2], Math.min(...l)), Math.max(...l));
      traced = fit * Math.min(sum / Math.exp(lw), 4);
    }
  }
  const top = Math.max(...e), q = e.map(x => Math.round(x / top * 255));
  return { colour: q[0] + q[1] * 256 + q[2] * 65536, fit, traced };
}
