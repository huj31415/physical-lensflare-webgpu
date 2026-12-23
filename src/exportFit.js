// ===========================================================================
// exportFit.js — export the fitted lens model as a raw float texture (plus a GLSL include
// and a JSON manifest) for use outside this page, e.g. in a Minecraft shader pack.
//
// buildFlareExport makes the data of one lens; flareGlsl describes the data of one or several lenses that follow each
// other in one texture (the shader option LENS_ID picks one).
//
// Texture: RGBA, FLOAT (f32) or HALF_FLOAT (f16), little endian, EXPORT_TEX_WIDTH texels
// wide. The data is one linear array of floats: float i lives in texel (i/4 % W, i/4 / W),
// component i % 4. Every section starts on a texel boundary.
// ===========================================================================

const EXPORT_TEX_WIDTH = 1024;   // texels per row

// float -> IEEE half (round to nearest even), as uint16
function floatToHalf(x) {
  const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
  f32[0] = x;
  const b = u32[0];
  const sign = (b >>> 16) & 0x8000;
  const exp = (b >>> 23) & 0xff;
  let mant = b & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);          // inf / nan
  let e = exp - 127 + 15;
  if (e >= 0x1f) return sign | 0x7c00;                                 // overflow -> inf
  if (e <= 0) {                                                        // subnormal / zero
    if (e < -10) return sign;
    mant |= 0x800000;
    const shift = 14 - e;
    let h = mant >>> shift;
    const rem = mant & ((1 << shift) - 1), half = 1 << (shift - 1);
    if (rem > half || (rem === half && (h & 1))) h++;
    return sign | h;
  }
  let h = (e << 10) | (mant >>> 13);
  const rem = mant & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && (h & 1))) h++;                // may carry into the exponent: still correct
  return sign | h;
}

const halfToFloat = (() => {
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const e = (h >> 10) & 31, m = h & 1023;
    t[h] = (h & 0x8000 ? -1 : 1) * (e === 0 ? m * 2 ** -24 : e === 31 ? (m ? NaN : Infinity) : (1024 + m) * 2 ** (e - 25));
  }
  return h => t[h];
})();

// Builds the export of model M (the ghosts as currently kept, brightest first) for one
// polynomial degree. Returns { bin, offsets, consts, manifest, width, height }.
function buildFlareExport(M, degree, precision, name) {
  const deg = Math.max(1, Math.min(FIT_DEGREES, degree | 0));
  const T = ((deg + 1) * (deg + 2)) / 2;                // terms of total degree <= deg
  const tauTexels = Math.ceil((T + 1) / 4);             // tau terms + log(tau) upper clamp
  const fitTexels = T + tauTexels;                      // per (ghost, zone, channel)
  const nG = M.NUM_GHOSTS, nZ = M.NUM_ZONES, nGZ = nG * nZ, NC = M.NCH, lutF = coatLutFloats(NC);
  const stepStride = (M.GHOST_STEPS.reduce((m, s) => Math.max(m, s.length + 1), 1) + 3) & ~3;   // per lens (a multiple of 4: section sizes are)
  const chNames = NC === 3 ? 'R, G, B' : M.CH.wl.map(w => w + ' nm').join(', ');

  // ---- sections (sizes in floats, all multiples of 4)
  const sections = [
    ['GHOSTS', nG * 4, 'per ghost: [brightness score, surface i, surface j, step count]'],
    ['ZONES', nGZ * 8, 'per ghost and zone: [u0, u1, v0, v1] pupil box (mm, zone frame), [valid (0 = no; else the most grid triangles per channel up to the next zone), rMin, score, light angle (rad, ascending per ghost)]. f16: rMin is replaced by a correction to add to the light angle'],
    ['FITS', nGZ * NC * fitTexels * 4, `per ghost, zone and channel (${chNames}): ${T} texels [sensor x, sensor y, aperture x, aperture y] (one per Chebyshev term), then ${tauTexels} texels of log(tau) terms followed by the log(tau) upper clamp`],
    ['MASKS', nGZ * MASK_N * MASK_N, `per ghost and zone: ${MASK_N} x ${MASK_N} grid (row-major, j = v) of max(rho, |sensor| / ROI); <= 1 inside the ghost`],
    ['SUNJ', nGZ * M.SUN_J_FLOATS, 'per ghost and zone, per channel: [d sensor / d theta (x, y), d sensor / d phi (x, y)] in mm per rad, zone frame'],
    ['TINT', nGZ * 4, 'per ghost and zone: [relative mean transmittance of the three channels, largest gap between neighbouring colours of the ghost over all light angles, in sun widths at sun size 1]'],
    ['LENS', M.NUM_SURFACES * 12, 'per surface: [z, radius, semi-aperture, is iris], [index of channels 0..3], [index of channel 4 (0 with 3 channels), coating lambda0 nm, index of the middle channel, 0]'],
    ['STEPS', nG * stepStride, `per ghost: [count, packed steps...] (bits 0-7 surface, bit 8 reversed, bit 9 reflect)`],
    ['COATLUT', M.coatLUT ? M.coatLUT.length : 0, `multilayer coating table (empty unless COAT_MODE = 2): per surface and incidence side ${COAT_LUT_N + 1} texels, a header [cos of the critical angle of every channel, padded to ${lutF} floats] then ${COAT_LUT_N} samples [reflectance of every channel, padded to ${lutF} floats] at w = i / ${COAT_LUT_N - 1}, w^2 = (cos^2 - cc^2) / (1 - cc^2)`],
  ];
  const offsets = {};
  let total = 0;
  for (const [key, size] of sections) {
    offsets[key] = total;
    total += size;
  }
  const texels = total / 4;
  const width = EXPORT_TEX_WIDTH;
  const height = Math.max(1, Math.ceil(texels / width));
  const data = new Float32Array(width * height * 4);

  // ---- fill
  for (let g = 0; g < nG; g++) {
    const [si, sj] = M.ghosts[g];
    const { tint, gap } = NC === 3 ? ghostColours(M, g) : { tint: new Float32Array(nZ * 3).fill(1), gap: 0 };
    for (let m = 0; m < nZ; m++) data.set([tint[m * 3], tint[m * 3 + 1], tint[m * 3 + 2], gap], offsets.TINT + (g * nZ + m) * 4);
    data.set([M.ghostScore ? M.ghostScore[g] : 0, si, sj, M.GHOST_STEPS[g].length], offsets.GHOSTS + g * 4);
    const steps = M.GHOST_STEPS[g];
    data[offsets.STEPS + g * stepStride] = steps.length;
    data.set(steps, offsets.STEPS + g * stepStride + 1);
  }
  data.set(M.zones.subarray(0, nGZ * 8), offsets.ZONES);
  data.set(M.coefs.subarray(M.maskBase, M.maskBase + nGZ * MASK_N * MASK_N), offsets.MASKS);
  data.set(M.coefs.subarray(M.sunJBase, M.sunJBase + nGZ * M.SUN_J_FLOATS), offsets.SUNJ);
  for (let z = 0; z < nGZ; z++) {
    for (let c = 0; c < NC; c++) {
      const src = ((z * NC + c) * FIT_DEGREES + (deg - 1)) * FIT_STRIDE;   // optics.js layout
      const dst = offsets.FITS + (z * NC + c) * fitTexels * 4;
      for (let t = 0; t < T; t++) {
        for (let o = 0; o < 4; o++) data[dst + t * 4 + o] = M.coefs[src + o * POLY_TERMS + t];
        data[dst + T * 4 + t] = M.coefs[src + 4 * POLY_TERMS + t];
      }
      data[dst + T * 4 + T] = M.coefs[src + POLY_OUTPUTS * POLY_TERMS];  // log(tau) clamp
    }
  }
  // f16 resolves the light angles to 0.03-0.06 degrees only, and the zones around the end of a ghost are 0.1 apart: the
  // rounding error goes where rMin was (which no shader reads)
  if (precision === 'f16') {
    for (let z = 0; z < nGZ; z++) {
      const a = offsets.ZONES + z * 8, angle = data[a + 7];
      data[a + 5] = angle - halfToFloat(floatToHalf(angle));
    }
  }
  if (M.coatLUT) data.set(M.coatLUT, offsets.COATLUT);
  M.LENS.forEach((s, k) => {
    const n = c => (c < NC ? M.IOR[c][k] : 0);
    data.set([M.Z_POS[k], s[0], s[3], k === M.IRIS_IDX ? 1 : 0,
      n(0), n(1), n(2), n(3), n(4), M.coatLambda0[k], M.IOR[M.GCH][k], 0], offsets.LENS + k * 12);
  });

  // ---- encode (little endian)
  let bin;
  if (precision === 'f16') {
    const view = new DataView(new ArrayBuffer(data.length * 2));
    for (let i = 0; i < data.length; i++) view.setUint16(i * 2, floatToHalf(data[i]), true);
    bin = view.buffer;
  } else {
    const view = new DataView(new ArrayBuffer(data.length * 4));
    for (let i = 0; i < data.length; i++) view.setFloat32(i * 4, data[i], true);
    bin = view.buffer;
  }

  const consts = {
    NUM_GHOSTS: nG, NUM_ZONES: nZ, MAX_ZONE_ANGLE: M.MAX_ZONE_ANGLE, BASE_ZONES: M.BASE_ZONES, ZONES_AUTO: !!M.zoneAuto, MASK_N, POLY_DEGREE: deg, POLY_TERMS: T,
    FIT_TEXELS: fitTexels, TAU_TEXELS: tauTexels, SUN_J_FLOATS: M.SUN_J_FLOATS, STEP_STRIDE: stepStride,
    NUM_CHANNELS: NC, GREEN_CHANNEL: M.GCH, COAT_LUT_VEC4: lutF / 4,
    NUM_SURFACES: M.NUM_SURFACES, IRIS_IDX: M.IRIS_IDX, IRIS_MAX_RADIUS: M.LENS[M.IRIS_IDX][3],
    PUPIL_RADIUS: M.PUPIL_RADIUS, Z_SENSOR: M.Z_SENSOR, FOCAL_LENGTH: M.FOCAL_LENGTH,
    SENSOR_WIDTH, SENSOR_HEIGHT, ROI: M.roi, SUN_ANGULAR_RADIUS: typeof SUN_ANGULAR_RADIUS !== 'undefined' ? SUN_ANGULAR_RADIUS : 0.0047,
    WAVELENGTHS_NM: M.CH.wl, CHANNEL_RGB: M.CH.rgb,
    COAT_MODE: M.coatMode | 0, COAT_LUT_N,
  };
  const manifest = {
    name, generator: 'Lens flare ghost lab', precision,
    texture: { width, height, format: 'RGBA', type: precision === 'f16' ? 'HALF_FLOAT' : 'FLOAT', endian: 'little',
      bytes: bin.byteLength, addressing: 'float i -> texel (floor(i/4) % width, floor(i/4) / width), component i % 4' },
    sections: Object.fromEntries(sections.map(([key, size, desc]) => [key, { offsetFloats: offsets[key], sizeFloats: size, offsetTexels: offsets[key] / 4, layout: desc }])),
    constants: consts,
    coating: {
      mode: M.coatMode | 0,
      description: ['flat factor on the Fresnel reflectance', 'single quarter-wave layer (analytic)', M.coatName + ' (transfer matrix method)'][M.coatMode | 0],
      layersPerSurface: M.coatLayersUsed || null,   // [index at 550 nm, quarter waves of the surface's coating lambda0] from the air side; null = uncoated
    },
    ghosts: M.ghosts.map((s, g) => ({ index: g, surfaces: s, score: M.ghostScore ? M.ghostScore[g] : 0 })),
  };

  return { bin, offsets, consts, manifest, width, height };
}

const glslFloat = x => {
  const s = Number(x).toPrecision(9);
  return /[.eE]/.test(s) ? s : s + '.0';
};

// The defines that depend on the fitted data of one lens
function flareLensDefines({ name, offsets, consts: c, height, texPath }, id) {
  return `// ${name}
// Data: ${texPath}
#define FLARE_TEX_HEIGHT ${height}
#define FLARE_NUM_GHOSTS ${c.NUM_GHOSTS}
#define FLARE_NUM_CHANNELS ${c.NUM_CHANNELS}
#define FLARE_GREEN_CHANNEL ${c.GREEN_CHANNEL}
#define FLARE_EXTRA_WAVELENGTHS ${c.NUM_CHANNELS === 3 ? `FLARE_EXTRA_WAVELENGTHS_${id}` : '0'}   // interpolated wavelengths for dispersive ghosts
#define FLARE_NUM_ZONES ${c.NUM_ZONES}
#define FLARE_STEP_STRIDE ${c.STEP_STRIDE}
#define FLARE_NUM_SURFACES ${c.NUM_SURFACES}
#define FLARE_IRIS_IDX ${c.IRIS_IDX}
#define FLARE_IRIS_MAX_RADIUS ${glslFloat(c.IRIS_MAX_RADIUS)}
#define FLARE_PUPIL_RADIUS ${glslFloat(c.PUPIL_RADIUS)}
#define FLARE_Z_SENSOR ${glslFloat(c.Z_SENSOR)}
#define FLARE_FOCAL_LENGTH ${glslFloat(c.FOCAL_LENGTH)}
#define FLARE_ROI ${glslFloat(c.ROI)}
#define FLARE_COAT_MODE ${c.COAT_MODE}             // coating model of the fit (2 = multilayer table, 1 = single thin film, 0 = flat factor)
#define FLARE_COAT_LUT_VEC4 ${c.COAT_LUT_VEC4}
// Section offsets, in floats (all multiples of 4)
${Object.entries(offsets).map(([key, value]) => `#define FLARE_OFS_${key} ${value}`).join('\n')}
// Spectral channels: wavelength, and what the channel adds to (R, G, B) per unit energy
const float FLARE_CH_LAMBDA[FLARE_NUM_CHANNELS] = float[FLARE_NUM_CHANNELS](${c.WAVELENGTHS_NM.map(glslFloat).join(', ')});
const vec3 FLARE_CH_RGB[FLARE_NUM_CHANNELS] = vec3[FLARE_NUM_CHANNELS](${c.CHANNEL_RGB.map(r => `vec3(${r.map(glslFloat).join(', ')})`).join(', ')});
`;
}

// lenses: [{ name, offsets, consts, height, texPath }] in LENS_ID order, all with the same precision and polynomial degree
function flareGlsl(lenses, precision, width) {
  const fmt = precision === 'f16' ? 'RGBA16F' : 'RGBA32F';
  const type = precision === 'f16' ? 'HALF_FLOAT' : 'FLOAT';
  const c = lenses[0].consts, first = `${lenses[0].texPath} TEXTURE_2D ${fmt} ${width} ${lenses[0].height} RGBA ${type}`;
  const blocks = lenses.map((lens, id) => `#${id ? 'elif' : 'if'} LENS_ID == ${id}\n${flareLensDefines(lens, id)}`).join('');
  return `// ===========================================================================
// Lens flare ghost models exported by the Lens flare ghost lab:
${lenses.map((l, id) => `//   LENS_ID ${id}: ${l.name}\n//     ${l.texPath}, ${width} x ${l.height}`).join('\n')}
// Data: one raw RGBA ${type} texture per lens (little endian, linear). Only the one of the selected lens is loaded.
//
// Loading it as a raw custom texture, for example (check your loader's documentation):
//   Iris (shaders.properties):
//     customTexture.flareData = ${first}
//   OptiFine (shaders.properties):
//     texture.composite.flareData = ${first}
// (inside #if LENS_ID == 0; see flare_shaders.properties for all of them)
// Bind it to the sampler FLARE_DATA (settings.glsl, default flareData) with NEAREST filtering;
// everything is read with texelFetch.
//
// Conventions (same as the lab):
//  * Lens space: x right, y up on the sensor are mirrored (an image point at sensor (sx, sy)
//    mm lands at pixel (W/2 - sx*K, H/2 + sy*K), y down, K = imageHeight / FLARE_SENSOR_HEIGHT).
//  * Light direction in lens space: L = (-dot(sun, right), -dot(sun, up), dot(sun, forward))
//    for a world-space unit vector 'sun' towards the sun and the camera basis.
//  * A ghost sample: pick a pupil point q in [0,1]^2 of the zone's pupil box (flareLookup),
//    evaluate flarePoly with qn = 2q - 1, keep it if rho <= 1 and the aperture point is inside
//    the iris (flareIrisOK), and splat energy tau * boxArea / numSamples into the pixel of the
//    sensor point, per channel (FLARE_NUM_CHANNELS of them: R, G, B = 620, 530, 470 nm, or five wavelengths
//    620, 570, 530, 497, 470 nm; FLARE_CH_RGB[c] is what channel c adds to the red, green and blue of the image).
//  * Sun disk blur: flareSunJ gives J (mm per unit sun-disk offset when multiplied by the sun's
//    angular radius) so the ghost image moves by J u for a point u of the unit sun disk.
// ===========================================================================

#include "/lib/flare/settings.glsl"

// ---- The same for every lens
#define FLARE_TEX_WIDTH ${width}
#define FLARE_TEXTURE_F16 ${precision === 'f16' ? 1 : 0}
#define FLARE_MASK_N ${c.MASK_N}
#define FLARE_POLY_DEGREE ${c.POLY_DEGREE}
#define FLARE_POLY_TERMS ${c.POLY_TERMS}
#define FLARE_FIT_TEXELS ${c.FIT_TEXELS}
#define FLARE_SENSOR_WIDTH ${glslFloat(c.SENSOR_WIDTH)}
#define FLARE_SENSOR_HEIGHT ${glslFloat(c.SENSOR_HEIGHT)}
#define FLARE_SUN_ANGULAR_RADIUS ${glslFloat(c.SUN_ANGULAR_RADIUS)}
#define FLARE_COAT_LUT_N ${c.COAT_LUT_N}

// ---- The fitted data of the lens LENS_ID picks
${blocks}#else
#error "LENS_ID is not one of the exported lenses"
#endif

uniform sampler2D FLARE_DATA;

// texel k of the data
vec4 flareTexel(int k) {
  return texelFetch(FLARE_DATA, ivec2(k % FLARE_TEX_WIDTH, k / FLARE_TEX_WIDTH), 0);
}
// float i of the linear data
float flareFloat(int i) {
  vec4 v = flareTexel(i >> 2);
  int c = i & 3;
  return c == 0 ? v.x : (c == 1 ? v.y : (c == 2 ? v.z : v.w));
}

vec2 flareRot(vec2 v, float c, float s) {
  return vec2(c * v.x - s * v.y, s * v.x + c * v.y);
}

// Ghost g: x = brightness score, y/z = the two reflecting surfaces, w = step count
// Light angle of a zone (t: its second texel); in f16 its rounding error is stored next to it
float flareZoneAngle(int t) {
  vec4 z = flareTexel(t);
#if FLARE_TEXTURE_F16 == 1
  return z.w + z.y;
#else
  return z.w;
#endif
}
vec4 flareGhost(int g) {
  return flareTexel((FLARE_OFS_GHOSTS >> 2) + g);
}

// ---- light direction -> the two zones around its off-axis angle ----------------------------
struct FlareZone {
  bool ok;
  int i0, i1;          // zone indices (ghost * FLARE_NUM_ZONES + slice)
  float frac;          // blend between them
  vec4 box;            // pupil box [u0, u1, v0, v1] (mm, zone frame), interpolated
  float cosPhi, sinPhi;
};

FlareZone flareLookup(int ghost, vec3 L) {
  FlareZone z;
  z.ok = false; z.i0 = 0; z.i1 = 0; z.frac = 0.0; z.box = vec4(0.0); z.cosPhi = 1.0; z.sinPhi = 0.0;
  float theta = acos(clamp(L.z, -1.0, 1.0));
  int zt = FLARE_OFS_ZONES >> 2;
  // every ghost has zones at light angles of its own, in ascending order
  int lo = ghost * FLARE_NUM_ZONES, hi = lo + FLARE_NUM_ZONES - 1;
  float a0 = flareZoneAngle(zt + lo * 2 + 1), a1 = flareZoneAngle(zt + hi * 2 + 1);
  if (theta < a0 || theta >= a1) return z;
  while (hi - lo > 1) {
    int mid = (lo + hi) / 2;
    float a = flareZoneAngle(zt + mid * 2 + 1);
    if (a <= theta) { lo = mid; a0 = a; } else { hi = mid; a1 = a; }
  }
  float rxy = length(L.xy);
  if (rxy > 1e-9) { z.cosPhi = L.x / rxy; z.sinPhi = L.y / rxy; }
  z.frac = (theta - a0) / (a1 - a0);
  z.i0 = lo;
  z.i1 = hi;
  if (flareTexel(zt + z.i0 * 2 + 1).x < 0.5 || flareTexel(zt + z.i1 * 2 + 1).x < 0.5) return z;
  z.box = mix(flareTexel(zt + z.i0 * 2), flareTexel(zt + z.i1 * 2), z.frac);
  z.ok = true;
  return z;
}

// ---- polynomial of one zone: sensor xy, aperture xy (zone frame) and tau -------------------
void flareEvalZone(int zone, int channel, vec2 qn, out vec4 sensorAperture, out float tau) {
  vec2 q = clamp(qn, -1.0, 1.0);
  float tu[6], tv[6];
  tu[0] = 1.0; tu[1] = q.x; tv[0] = 1.0; tv[1] = q.y;
  for (int i = 2; i < 6; i++) {
    tu[i] = 2.0 * q.x * tu[i - 1] - tu[i - 2];
    tv[i] = 2.0 * q.y * tv[i - 1] - tv[i - 2];
  }
  int base = (FLARE_OFS_FITS >> 2) + (zone * FLARE_NUM_CHANNELS + channel) * FLARE_FIT_TEXELS;
  int tauBase = base + FLARE_POLY_TERMS;
  vec4 lt4 = vec4(0.0);   // four log(tau) terms per texel
  vec4 sa = vec4(0.0);
  float lt = 0.0;
  int t = 0;
  for (int D = 0; D <= FLARE_POLY_DEGREE; D++) {
    for (int b = 0; b <= D; b++) {
      float basis = tu[D - b] * tv[b];
      sa += flareTexel(base + t) * basis;
      if ((t & 3) == 0) lt4 = flareTexel(tauBase + (t >> 2));
      lt += lt4[t & 3] * basis;
      t++;
    }
  }
  sensorAperture = sa;
  // the upper clamp follows the last term
  if ((FLARE_POLY_TERMS & 3) == 0) lt4 = flareTexel(tauBase + (FLARE_POLY_TERMS >> 2));
  tau = exp(min(lt, lt4[FLARE_POLY_TERMS & 3]));
}

// Outline mask of one zone (bilinear): <= 1 inside the ghost
float flareEvalMask(int zone, vec2 qn) {
  vec2 uv = clamp(qn * 0.5 + 0.5, 0.0, 1.0) * float(FLARE_MASK_N - 1);
  int i0 = min(int(floor(uv.x)), FLARE_MASK_N - 2);
  int j0 = min(int(floor(uv.y)), FLARE_MASK_N - 2);
  vec2 f = uv - vec2(i0, j0);
  int base = FLARE_OFS_MASKS + zone * FLARE_MASK_N * FLARE_MASK_N + j0 * FLARE_MASK_N + i0;
  return mix(mix(flareFloat(base), flareFloat(base + 1), f.x),
             mix(flareFloat(base + FLARE_MASK_N), flareFloat(base + FLARE_MASK_N + 1), f.x), f.y);
}

// Both zones around L at the same normalised pupil coordinate qn in [-1,1]^2, blended and
// rotated into lens space. sensor / aperture in mm; rho <= 1 means the ray passes every element.
void flarePoly(FlareZone z, int channel, vec2 qn, out vec2 sensor, out vec2 aperture, out float tau, out float rho) {
  vec4 e0, e1;
  float t0, t1;
  flareEvalZone(z.i0, channel, qn, e0, t0);
  flareEvalZone(z.i1, channel, qn, e1, t1);
  vec4 e = mix(e0, e1, z.frac);
  sensor = flareRot(e.xy, z.cosPhi, z.sinPhi);
  aperture = flareRot(e.zw, z.cosPhi, z.sinPhi);
  tau = mix(t0, t1, z.frac);
  rho = mix(flareEvalMask(z.i0, qn), flareEvalMask(z.i1, qn), z.frac);
}

// ---- Waves: the images a ghost is drawn as. 0-2: the three fitted wavelengths; 3-7: five wavelengths, 8-14: seven, of which
// those between the fitted ones have interpolated paths. (A lens fitted at five wavelengths uses 3-7, all of them fitted.)
const vec3 FLARE_WAVE_RGB[${WAVES.length}] = vec3[${WAVES.length}](${WAVES.map(w => `vec3(${w.rgb.map(glslFloat).join(', ')})`).join(', ')});
const float FLARE_WAVE_LAMBDA[${WAVES.length}] = float[${WAVES.length}](${WAVES.map(w => glslFloat(w.wl)).join(', ')});   // nm
// the fitted channel, or 9: interpolated between the three with the weights FLARE_WAVE_LAG
const int FLARE_WAVE_CH[${WAVES.length}] = int[${WAVES.length}](${WAVES.map(w => w.ch).join(', ')});
const vec3 FLARE_WAVE_LAG[${WAVES.length}] = vec3[${WAVES.length}](${WAVES.map(w => `vec3(${w.lag.map(glslFloat).join(', ')})`).join(', ')});

int flareWaveFirst(int count) { return count == 3 ? ${WAVE_FIRST[3]} : count == 5 ? ${WAVE_FIRST[5]} : ${WAVE_FIRST[7]}; }

int flareWaveChannel(int wave) {
#if FLARE_NUM_CHANNELS == 5
  return wave - ${WAVE_FIRST[5]};
#else
  return FLARE_WAVE_CH[wave];
#endif
}

// Wavelengths of a ghost: the fewest that keep neighbouring colours within limit sun widths of each other. gap: the
// ghost's colour gap at sun size 1
int flareWaveCount(float gap, float limit) {
#if FLARE_NUM_CHANNELS == 5
  return 5;
#elif FLARE_EXTRA_WAVELENGTHS == 0 || FLARE_WAVELENGTHS < 5
  return 3;
#else
  float g = gap / max(FLARE_SUN_SCALE, 0.25);
  return g <= limit ? 3 : FLARE_WAVELENGTHS < 7 || g * 0.5 <= limit ? 5 : 7;
#endif
}

// Colour of an image of one wave (largest component 1, packed into 24 bits) and the factor on the tau of its vertices: of
// flarePolyWave() or, with traced = true, of a ray traced at the wavelength. tint: relative transmittances of the three
// fitted colours (section TINT). Red, green and blue keep the brightness of their own fitted wavelength
uint flareGridColour(vec3 tint, int wave, bool traced, out float gain) {
  vec3 rgb = FLARE_WAVE_RGB[wave];
  vec3 e = rgb;
  gain = max(rgb.r, max(rgb.g, rgb.b));
  float sum = dot(rgb, tint);
  if (flareWaveChannel(wave) > 4 && sum > 0.0) {
    e = rgb * tint;
    gain = max(e.r, max(e.g, e.b)) / sum;
    if (traced) {
      vec3 l = log(max(tint, 1.0e-30));
      float lw = clamp(dot(l, FLARE_WAVE_LAG[wave]), min(l.r, min(l.g, l.b)), max(l.r, max(l.g, l.b)));
      gain *= min(sum / exp(lw), 4.0);   // (the colours of a ghost that is about to vanish can differ by any amount)
    }
  }
  uvec3 q = uvec3(e / max(e.r, max(e.g, e.b)) * 255.0 + 0.5);
  return q.r | (q.g << 8) | (q.b << 16);
}

vec3 flareUnpackColour(uint c) { return unpackUnorm4x8(c).rgb; }

// flarePoly() of a wave. tau of a wave between the fitted ones: that of each colour times what the wave adds to it
void flarePolyWave(FlareZone z, int wave, vec2 qn, out vec2 sensor, out vec2 aperture, out float tau, out float rho) {
  int ch = flareWaveChannel(wave);
  bool mixed = ch > 4;
  int last = mixed ? 2 : ch;
  vec4 s0 = vec4(0.0), s1 = vec4(0.0);
  vec2 t = vec2(0.0);
  for (int c = mixed ? 0 : ch; c <= last; c++) {
    vec4 e0, e1;
    float t0, t1;
    flareEvalZone(z.i0, c, qn, e0, t0);
    flareEvalZone(z.i1, c, qn, e1, t1);
    float w = mixed ? FLARE_WAVE_LAG[wave][c % 3] : 1.0;
    s0 += w * e0;
    s1 += w * e1;
    t += (mixed ? FLARE_WAVE_RGB[wave][c % 3] : 1.0) * vec2(t0, t1);
  }
  vec4 e = mix(s0, s1, z.frac);
  sensor = flareRot(e.xy, z.cosPhi, z.sinPhi);
  aperture = flareRot(e.zw, z.cosPhi, z.sinPhi);
  tau = mix(t.x, t.y, z.frac);
  rho = mix(flareEvalMask(z.i0, qn), flareEvalMask(z.i1, qn), z.frac);
}

// Pupil point (lens space, mm) of normalised coordinate qn in the zone's box
vec2 flarePupilPoint(FlareZone z, vec2 qn) {
  vec2 p = vec2(mix(z.box.x, z.box.y, qn.x * 0.5 + 0.5), mix(z.box.z, z.box.w, qn.y * 0.5 + 0.5));
  return flareRot(p, z.cosPhi, z.sinPhi);
}

// Sun-disk blur: columns of d(sensor)/d(light direction) in lens space (mm per rad).
// Multiply by the sun's angular radius for mm per unit sun-disk offset.
mat2 flareSunJ(FlareZone z, int channel) {
  int k = FLARE_OFS_SUNJ >> 2;
  vec4 j = mix(flareTexel(k + z.i0 * FLARE_NUM_CHANNELS + channel), flareTexel(k + z.i1 * FLARE_NUM_CHANNELS + channel), z.frac);
  return mat2(flareRot(j.xy, z.cosPhi, z.sinPhi), flareRot(j.zw, z.cosPhi, z.sinPhi));
}

mat2 flareSunJWave(FlareZone z, int wave) {
  int ch = flareWaveChannel(wave);
  if (ch <= 4) {
    return flareSunJ(z, ch);
  }
  vec3 lag = FLARE_WAVE_LAG[wave];
  return flareSunJ(z, 0) * lag.x + flareSunJ(z, 1) * lag.y + flareSunJ(z, 2) * lag.z;
}

// Nearest edge of the iris polygon: distance of p along its normal, that normal, distance of the edges for corners at 1.
// One edge faces +x: the shape goes with diffraction spikes of which one is horizontal
vec4 flareIrisEdge(vec2 p) {
  vec4 m = vec4(0.0);
${IRIS_BLADES.map((n, i) => `#${i ? 'elif' : 'if'} FLARE_BLADES == ${n}\n${irisEdgeSource(n, false).map(l => '  ' + l).join('\n')}`).join('\n')}
#elif FLARE_BLADES >= 3
#error "FLARE_BLADES: no such blade count (${[0, ...IRIS_BLADES].join(', ')})"
#endif
  return m;
}

// Distance (mm, positive inside) of aperture point a to the edge of an iris whose corners are at radius r
// (<= FLARE_IRIS_MAX_RADIUS), and its gradient. FLARE_BLADE_ROUNDNESS blends the polygon with the circle through its corners:
// soft corners and slightly curved blades (not an exact distance then)
vec3 flareIrisSdf(vec2 a, float r) {
  vec4 e = flareIrisEdge(a);
  if (FLARE_BLADES >= 3 && FLARE_BLADE_ROUNDNESS <= 0.0) {
    return vec3(r * e.w - e.x, -e.yz);
  }
  float len = max(length(a), 1.0e-6);
  if (FLARE_BLADES < 3) {
    return vec3(r - len, -a / len);
  }
  return vec3(r * mix(e.w, 1.0, FLARE_BLADE_ROUNDNESS) - mix(e.x, len, FLARE_BLADE_ROUNDNESS), -mix(e.yz, a / len, FLARE_BLADE_ROUNDNESS));
}

bool flareIrisOK(vec2 a, float r) {
  return flareIrisSdf(a, r).x >= 0.0;
}

// Lens surface k: [z, radius, semi-aperture, is iris], [index of channels 0..3], [index of channel 4, coating lambda0 nm,
// index of the middle channel, 0]
vec4 flareLensA(int k) { return flareTexel((FLARE_OFS_LENS >> 2) + k * 3); }
vec4 flareLensB(int k) { return flareTexel((FLARE_OFS_LENS >> 2) + k * 3 + 1); }
vec4 flareLensC(int k) { return flareTexel((FLARE_OFS_LENS >> 2) + k * 3 + 2); }
// Multilayer coating (data made with coating mode 2, transfer matrix method): reflectance of surface k for
// light arriving from the side of surface k - 1 (side 0) or the other side (side 1), at cos(incidence) cosI
float flareCoatReflectance(int k, int side, float cosI, int channel) {
  // an entry of the table is FLARE_COAT_LUT_VEC4 texels: the value of channel c is component c & 3 of texel c >> 2
  int base = (FLARE_OFS_COATLUT >> 2) + (k * 2 + side) * (FLARE_COAT_LUT_N + 1) * FLARE_COAT_LUT_VEC4 + (channel >> 2);
  int es = FLARE_COAT_LUT_VEC4;
  float cc = flareTexel(base)[channel & 3];        // cosine of the critical angle (0 if none)
  if (cosI <= cc) return 1.0;                      // total internal reflection
  float w = sqrt(max(cosI * cosI - cc * cc, 0.0) / (1.0 - cc * cc));
  float x = min(w, 1.0) * float(FLARE_COAT_LUT_N - 1);
  int i = min(int(x), FLARE_COAT_LUT_N - 2);
  return mix(flareTexel(base + (1 + i) * es)[channel & 3], flareTexel(base + (2 + i) * es)[channel & 3], x - float(i));
}
// Ghost g step i (0 = count): bits 0-7 surface, bit 8 reversed, bit 9 reflect
int flareStep(int g, int i) { return int(flareFloat(FLARE_OFS_STEPS + g * FLARE_STEP_STRIDE + i) + 0.5); }
`;
}

// Download helpers
function downloadBlob(data, filename, type) {
  const url = URL.createObjectURL(new Blob([data], { type }));
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

// One zip for a shader pack: data texture + GLSL (accessors and the compute rasterizer) + passes
function exportFlareFiles(lenses, degree, precision, settings) {
  const pack = buildFlarePack(lenses, degree, precision, settings);
  const stem = lenses.length > 1 ? `${lenses.length}_lenses`
    : lenses[0].name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '').slice(0, 40) || 'lens';
  downloadBlob(makeZip(pack.files.map(([path, data]) => ['shaders/' + path, data])), `${stem}_flare_${precision}.zip`, 'application/zip');
  return pack;
}
