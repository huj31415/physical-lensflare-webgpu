// ===========================================================================
// shaders.js — WGSL for the flare scatter (compute), the optional hardware
// rasterizer, and the display pass. Constants come from optics.js.
// ===========================================================================

const wgslFloat = x => (Number.isInteger(x) ? x.toFixed(1) : String(x));

// ---------------------------------------------------------------------------
// Code shared by the compute and hardware-raster modules.
// Each module must declare `acc` (the fixed-point accumulation buffer).
//
// Uniform block (8 vec4f, one block per dispatch via dynamic offset):
//   a: xyz = light direction (lens space), w = light angular radius
//   b: x = 0 exact trace / 1 polynomial (also selects how grid vertices are computed),
//      y = grid size (grid methods) or poly degree, z = sample count, w = max pupil radius
//   c: x = iris radius, y = iris blade count, z = image width, w = image height
//   d: x = sensor->pixel scale K, y = random seed, z = active ghost count, w = poly degree
//   e: x = zone angle step, y = zone count, z = sensor z, w = energy multiplier
//   f: x = surface count, y = jitter sample index, z = jitter passes, w = coating mode (0 flat factor, 1 single layer, 2 multilayer table)
//   g: x = frames already in the history (resolve), y = offset of the rho masks in `coefs`,
//      z = grid sun-disk mode (0 = jitter the light per pass, 1 = single pass with traced
//          sun derivatives, 2 = single pass with the fitted blur Jacobian), w = unused
//   h: x = capacity of the gather rasterizer's tile list, y = offset of the sun Jacobians in `coefs`,
//      z = capacity of the gather rasterizer's primitive list
//
// Hullin grid vertices (`verts`), VERT_VEC4 vec4f each:
//   0: sensor xy, aperture xy            1: rho, tau, valid, pupil area per triangle
//   2: d(sensor xy)/d(sun u), d(sensor xy)/d(sun v)       (single-pass mode only)
//   3: d(aperture xy)/d(sun u), d(aperture xy)/d(sun v)   (single-pass mode only)
//   4: d(rho)/d(sun u), d(rho)/d(sun v), 0, 0              (single-pass mode only)
// where (u, v) are the coordinates of a point on the sun disk in units of the sun radius.
// ---------------------------------------------------------------------------
const VERT_VEC4 = 5;
const GATHER_TILE = 16;       // gather rasterizer tile size (pixels per side = workgroup size)
const WGSL_COMMON = `
struct Params {
  a: vec4f,
  b: vec4f,
  c: vec4f,
  d: vec4f,
  e: vec4f,
  f: vec4f,
  g: vec4f,
  h: vec4f,
  i: vec4f,
}
@group(0) @binding(0) var<uniform> P: Params;

// Spectral channels (optics.js CHANNEL_SETS): P.i.x = 3 (R, G, B) or 5. A channel is traced on its own and its
// energy is added to the R, G and B accumulators with the weights below, so everything after the splat or the
// gather (resolve, history, display) is RGB.
const CH_RGB5 = array<vec3f, 5>(${CHANNEL_SETS[5].rgb.map(c => `vec3f(${c.map(wgslFloat).join(', ')})`).join(', ')});
const CH_WL5 = array<f32, 5>(${CHANNEL_SETS[5].wl.map(wgslFloat).join(', ')});
const CH_WL3 = array<f32, 3>(${CHANNEL_SETS[3].wl.map(wgslFloat).join(', ')});

fn numChannels() -> u32 {
  return u32(P.i.x);
}

fn chanWeight(c: u32) -> vec3f {
  if (u32(P.i.x) == 3u) {
    return vec3f(f32(c == 0u), f32(c == 1u), f32(c == 2u));
  }
  return CH_RGB5[c];
}

fn chanLambda(c: u32) -> f32 {
  if (u32(P.i.x) == 3u) {
    return CH_WL3[c];
  }
  return CH_WL5[c];
}

// PCG hash and [0,1) random float
fn pcg(v: u32) -> u32 {
  let state = v * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn rnd(v: u32) -> f32 {
  return f32(pcg(v)) / 4294967296.0;
}

fn rotv(v: vec2f, cosA: f32, sinA: f32) -> vec2f {
  return vec2f(cosA * v.x - sinA * v.y, sinA * v.x + cosA * v.y);
}

// R2 low-discrepancy sequence in [0,1)^2
fn r2Sequence(idx: u32) -> vec2f {
  return vec2f(f32(idx * 3242174889u), f32(idx * 2447445414u)) * (1.0 / 4294967296.0);
}

// First tangent of the frame used to jitter a unit direction inside a cone; the second is cross(L, T1)
fn diskFrameT1(L: vec3f) -> vec3f {
  let upRef = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(L.y) > 0.9);
  return normalize(cross(L, upRef));
}

// Uniform point on the unit disk from (u,v) in [0,1)
fn unitDisk(u: f32, v: f32) -> vec2f {
  let r = sqrt(u);
  let a = 6.2831853 * v;
  return vec2f(r * cos(a), r * sin(a));
}

// Jitter a unit direction inside a cone of angular radius \`radius\` (u,v in [0,1))
fn diskJitter(L: vec3f, u: f32, v: f32, radius: f32) -> vec3f {
  let T1 = diskFrameT1(L);
  let T2 = cross(L, T1);
  let d = unitDisk(u, v) * radius;
  return normalize(L + T1 * d.x + T2 * d.y);
}

// Polygonal (or circular) iris test
fn irisOK(a: vec2f) -> bool {
  let r = length(a);
  if (r > P.c.x) {
    return false;
  }
  let numBlades = P.c.y;
  if (numBlades < 3.0) {
    return true;
  }
  let sector = 6.2831853 / numBlades;
  let angle = atan2(a.y, a.x);
  let relAngle = angle - sector * floor(angle / sector) - 0.5 * sector;
  return r * cos(relAngle) <= P.c.x * cos(0.5 * sector);
}

// Saturating fixed-point add (a wrapped u32 would turn the brightest caustics black)
fn splat(i: u32, v: u32) {
  let old = atomicAdd(&acc[i], v);
  if (old > 0xFFFFFFFFu - v) {
    atomicMax(&acc[i], 0xFFFFFFFFu);
  }
}

// Fixed-point energy v (already scaled) of a spectral channel into the RGB accumulators of a pixel
fn splatChan(pixel: u32, channel: u32, v: f32) {
  let w = chanWeight(channel);
  if (w.x > 0.0) {
    splat(pixel * 3u, u32(min(v * w.x + 0.5, 4.2e9)));
  }
  if (w.y > 0.0) {
    splat(pixel * 3u + 1u, u32(min(v * w.y + 0.5, 4.2e9)));
  }
  if (w.z > 0.0) {
    splat(pixel * 3u + 2u, u32(min(v * w.z + 0.5, 4.2e9)));
  }
}
`;

// ---------------------------------------------------------------------------
// Compute module: exact trace / polynomial scatter (cs), sparse grid vertices (gv),
// the tile-binned gather rasterizer (primBuild, binScan, binFill, gather) and the
// history resolve pass.
// ---------------------------------------------------------------------------
// evalZone as fully unrolled code: the Chebyshev values and the 21 terms are scalars with static
// indices (dynamic indexing of local arrays goes through memory), a term group is skipped by a
// uniform check of the degree. Same sums in the same order as the loops it replaces.
// Outputs: [sensor x, sensor y, aperture x, aperture y, tau]  (tau is stored as log(tau))
function evalZoneWgsl() {
  const L = [];
  L.push('fn evalZone(zoneIdx: u32, channel: u32, q: vec2f, deg: u32) -> array<f32, 5> {');
  L.push('  let x = clamp(q.x, -1.0, 1.0);');
  L.push('  let y = clamp(q.y, -1.0, 1.0);');
  for (const [n, v] of [['u', 'x'], ['v', 'y']]) {
    L.push(`  let ${n}0 = 1.0;`);
    L.push(`  let ${n}1 = ${v};`);
    for (let i = 2; i < 6; i++) L.push(`  let ${n}${i} = 2.0 * ${v} * ${n}${i - 1} - ${n}${i - 2};`);
  }
  L.push('  let dg = clamp(deg, 1u, 5u);');
  L.push('  let base = ((zoneIdx * u32(P.i.x) + channel) * 5u + (dg - 1u)) * FIT_STRIDE;');
  for (let o = 0; o < 5; o++) L.push(`  var o${o} = 0.0;`);
  let n = 0;
  for (let D = 0; D <= 5; D++) {
    if (D > 0) L.push(`  if (dg >= ${D}u) {`);
    for (let b = 0; b <= D; b++) {
      L.push(`  let w${n} = u${D - b} * v${b};`);
      for (let o = 0; o < 5; o++) L.push(`  o${o} += coefs[base + ${o * 21 + n}u] * w${n};`);
      n++;
    }
    if (D > 0) L.push('  }');
  }
  L.push('  return array<f32, 5>(o0, o1, o2, o3, exp(min(o4, coefs[base + 105u])));');
  L.push('}');
  return L.join('\n');
}

const CS_SOURCE = `
${WGSL_COMMON}

const COAT = ${wgslFloat(COAT_FLAT)};
const COAT_MIN_INDEX = ${wgslFloat(COAT_MIN_INDEX)};
const COAT_LUT_N = ${COAT_LUT_N}u;
const STEP_STRIDE = ${STEP_STRIDE}u;
const FIT_STRIDE = ${FIT_STRIDE}u;
const MASK_N = ${MASK_N}u;
const VERT_VEC4 = ${VERT_VEC4}u;

@group(0) @binding(1) var<storage, read> lens: array<vec4f>;       // 3 vec4f per surface: [z, radius, aperture, isIris], [n of channels 0..3], [n of channel 4, coatLambda0, n of the middle channel, -]; then the coating table (below)
@group(0) @binding(2) var<storage, read> steps: array<u32>;        // STEP_STRIDE u32 per ghost: [count, packed steps...]
@group(0) @binding(3) var<storage, read> zones: array<vec4f>;      // 2 vec4f per zone: [xmin,xmax,ymin,ymax], [valid, rMin, 0, 0]
@group(0) @binding(4) var<storage, read> coefs: array<f32>;        // polynomial fits, then rho masks (offset P.g.y)
@group(0) @binding(5) var<storage, read_write> acc: array<atomic<u32>>; // fixed-point RGB (x P.g.w)
@group(0) @binding(6) var<storage, read_write> verts: array<vec4f>;     // Hullin grid vertices
@group(0) @binding(7) var<storage, read_write> hist: array<vec4f>;      // float history (temporal accumulation)
@group(0) @binding(8) var<storage, read> ghostList: array<u32>;         // indices of the ghosts that are not culled

// Workgroup copies of data every thread needs
var<workgroup> sLens: array<vec4f, 96>;   // 3 vec4f x MAX_SURFACES
var<workgroup> sSteps: array<u32, ${STEP_STRIDE}>;

struct TraceResult {
  ok:  bool,
  s:   vec2f, // sensor hit
  a:   vec2f, // position where the ray last crossed the iris plane
  rho: f32,   // max normalised radius over all lens elements
  tau: f32,   // accumulated reflectance
}

fn loadSharedLens(li: u32) {
  let n = u32(P.f.x) * 3u;
  if (li < n) {
    sLens[li] = lens[li];
  }
  if (li + 64u < n) {
    sLens[li + 64u] = lens[li + 64u];
  }
}

// index of channel c from the two parts a (channels 0..3) and b (channel 4) of a surface's index record
fn iorOf(a: vec4f, b: f32, c: u32) -> f32 {
  return select(a[min(c, 3u)], b, c >= 4u);
}

// Single-layer thin-film reflectance (Hullin 2011 supplement)
fn coatedReflectance(cos0: f32, lambdaNm: f32, d1: f32, n0: f32, n1: f32, n2: f32) -> f32 {
  let sin0 = sqrt(max(0.0, 1.0 - cos0 * cos0));
  let s1 = sin0 * n0 / n1;
  let s2 = sin0 * n0 / n2;
  if (s1 >= 0.9999 || s2 >= 0.9999) {
    return 1.0;
  }
  let cos1 = sqrt(1.0 - s1 * s1);
  let cos2 = sqrt(1.0 - s2 * s2);

  let rs01 = (n0 * cos0 - n1 * cos1) / (n0 * cos0 + n1 * cos1);
  let rp01 = (n1 * cos0 - n0 * cos1) / (n1 * cos0 + n0 * cos1);
  let ts01 = 2.0 * n0 * cos0 / (n0 * cos0 + n1 * cos1);
  let tp01 = 2.0 * n0 * cos0 / (n1 * cos0 + n0 * cos1);
  let rs12 = (n1 * cos1 - n2 * cos2) / (n1 * cos1 + n2 * cos2);
  let rp12 = (n2 * cos1 - n1 * cos2) / (n2 * cos1 + n1 * cos2);

  let ris = ts01 * ts01 * rs12;
  let rip = tp01 * tp01 * rp12;
  let dy = d1 * n1;
  let dx = (s1 / cos1) * dy;
  let delay = sqrt(dx * dx + dy * dy);
  let phase = 12.5663706 / lambdaNm * (delay - dx * sin0);
  let c = cos(phase);
  let outS = rs01 * rs01 + ris * ris + 2.0 * rs01 * ris * c;
  let outP = rp01 * rp01 + rip * rip + 2.0 * rp01 * rip * c;
  return clamp(0.5 * (outS + outP), 0.0, 1.0);
}

// Multilayer coating (coating mode 2): reflectance table baked by the transfer matrix method (optics.js), stored in
// the lens buffer after the surfaces: per (surface, side) a header and COAT_LUT_N entries of (nch + 3) / 4 vec4f each
// (the value of channel c is component c & 3 of vec4f c >> 2; the header holds the critical cosines), sampled uniformly in w = sqrt((cos^2 - cc^2) / (1 - cc^2)), cc = cosine of the critical angle (see buildCoatingLUT).
// side 0: the light arrives from the side of surface k - 1, side 1: from the other side.
fn coatLUT(elemIdx: u32, side: u32, cosI: f32, channel: u32) -> f32 {
  let fv = (u32(P.i.x) + 3u) / 4u;              // vec4f per table entry
  let base0 = u32(P.f.x) * 3u + (elemIdx * 2u + side) * (COAT_LUT_N + 1u) * fv + (channel >> 2u);
  let cc = lens[base0][channel & 3u];           // cosine of the critical angle (0 if none)
  if (cosI <= cc) {
    return 1.0;                                 // total internal reflection
  }
  let w = sqrt(max(cosI * cosI - cc * cc, 0.0) / (1.0 - cc * cc));
  let x = min(w, 1.0) * f32(COAT_LUT_N - 1u);
  let i = min(u32(x), COAT_LUT_N - 2u);
  return mix(lens[base0 + (1u + i) * fv][channel & 3u], lens[base0 + (2u + i) * fv][channel & 3u], x - f32(i));
}

// Exact sequential trace through one ghost's reflect/refract sequence.
// Steps come from workgroup memory when every thread of the workgroup shares the ghost.
fn trace(ghostIdx: u32, channel: u32, originXY: vec2f, dir0: vec3f, useShared: bool) -> TraceResult {
  var res: TraceResult;
  res.ok = false;

  var o = vec3f(originXY, 0.0);
  var d = dir0;
  var tau = 1.0;
  var rho = 0.0;
  var aperturePos = vec2f(0.0);

  let base = ghostIdx * STEP_STRIDE;
  var stepCount = 0u;
  if (useShared) {
    stepCount = sSteps[0];
  } else {
    stepCount = steps[base];
  }
  let thinFilm = P.f.w > 0.5;       // coating modes 1 and 2 are lossless in transmission
  let multiLayer = P.f.w > 1.5;
  let lambdaNm = chanLambda(channel);

  for (var i = 1u; i <= stepCount; i++) {
    var packed = 0u;
    if (useShared) {
      packed = sSteps[i];
    } else {
      packed = steps[base + i];
    }
    let elemIdx = packed & 255u;
    let mode = packed >> 8u; // bit 0: reverse direction, bit 1: reflect (1) vs refract (0)

    let elemGeo = sLens[elemIdx * 3u];
    let elemIOR = sLens[elemIdx * 3u + 1u];
    let elemX = sLens[elemIdx * 3u + 2u];

    // Flat aperture stop
    if (elemGeo.w > 0.5) {
      let t = (elemGeo.x - o.z) / d.z;
      o = o + t * d;
      aperturePos = o.xy;
      continue;
    }

    // Spherical surface: fixed-order intersection (t may be negative, as in the paper)
    let radius = elemGeo.y;
    let center = vec3f(0.0, 0.0, elemGeo.x + radius);
    let oc = o - center;
    let B = dot(oc, d);
    let C = dot(oc, oc) - radius * radius;
    let disc = B * B - C;
    if (disc < 0.0) {
      return res;
    }

    let t = -B - sign(radius) * sign(d.z) * sqrt(disc);
    o = o + t * d;

    var normal = normalize(o - center);
    if (dot(normal, d) > 0.0) {
      normal = -normal;
    }

    rho = max(rho, dot(o.xy, o.xy) / (elemGeo.z * elemGeo.z));

    // Index before/after the surface along the original travel direction
    var nBefore = 1.0;
    var nBeforeG = 1.0;
    if (elemIdx > 0u) {
      let prevX = sLens[(elemIdx - 1u) * 3u + 2u];
      nBefore = iorOf(sLens[(elemIdx - 1u) * 3u + 1u], prevX.x, channel);
      nBeforeG = prevX.z;
    }
    let nAfter = iorOf(elemIOR, elemX.x, channel);
    var n1 = nBefore;
    var n2 = nAfter;
    if ((mode & 1u) == 1u) {
      n1 = nAfter;
      n2 = nBefore;
    }

    // Uncoated Fresnel with a flat coating factor (legacy mode)
    let eta = n1 / n2;
    let cosI = -dot(normal, d);
    let sin2T = eta * eta * (1.0 - cosI * cosI);
    var fresnelR = 1.0;
    var cosT = 0.0;
    if (sin2T < 1.0) {
      cosT = sqrt(1.0 - sin2T);
      let rs = (n1 * cosI - n2 * cosT) / (n1 * cosI + n2 * cosT);
      let rp = (n1 * cosT - n2 * cosI) / (n1 * cosT + n2 * cosI);
      fresnelR = 0.5 * (rs * rs + rp * rp) * COAT;
    }

    if ((mode & 2u) != 0u) {
      // Reflection
      var refl = fresnelR;
      if (multiLayer) {
        refl = coatLUT(elemIdx, mode & 1u, cosI, channel);
      } else if (thinFilm) {
        let nCoat = max(sqrt(nBeforeG * elemX.z), COAT_MIN_INDEX);
        let d1 = elemX.y / (4.0 * nCoat);
        refl = coatedReflectance(cosI, lambdaNm, d1, n1, nCoat, n2);
      }
      tau *= refl;
      d = d + 2.0 * cosI * normal;
    } else {
      // Refraction (abort on total internal reflection); the paper ignores transmission loss
      if (sin2T >= 1.0) {
        return res;
      }
      if (!thinFilm) {
        tau *= (1.0 - fresnelR);
      }
      d = eta * d + (eta * cosI - cosT) * normal;
    }
  }

  let tSensor = (P.e.z - o.z) / d.z;
  let sensorHit = o + tSensor * d;

  res.ok  = true;
  res.s   = sensorHit.xy;
  res.a   = aperturePos;
  res.rho = rho;
  res.tau = tau;
  return res;
}

// ---- Light direction -> zone lookup (shared by gv and cs) -------------------
struct ZoneInfo {
  ok: bool,
  i0: u32,
  i1: u32,
  frac: f32,
  bb: vec4f,
  cosPhi: f32,
  sinPhi: f32,
}

fn lookupZones(ghostIdx: u32, L: vec3f) -> ZoneInfo {
  var zi: ZoneInfo;
  zi.ok = false;

  let theta = acos(clamp(L.z, -1.0, 1.0));
  let numZones = u32(P.e.y);
  let dTheta = P.e.x;
  if (theta >= dTheta * f32(numZones - 1u)) {
    return zi;
  }

  let phi = atan2(L.y, L.x);
  zi.cosPhi = cos(phi);
  zi.sinPhi = sin(phi);

  let tz = theta / dTheta;
  let zoneM = min(u32(floor(tz)), numZones - 2u);
  zi.frac = tz - f32(zoneM);
  zi.i0 = ghostIdx * numZones + zoneM;
  zi.i1 = zi.i0 + 1u;

  if (zones[zi.i0 * 2u + 1u].x < 0.5 || zones[zi.i1 * 2u + 1u].x < 0.5) {
    return zi;
  }
  zi.bb = mix(zones[zi.i0 * 2u], zones[zi.i1 * 2u], zi.frac);
  zi.ok = true;
  return zi;
}

// ---- Polynomial evaluation ----------------------------------------------------
// Polynomials and masks are parametrised by the normalised box coordinate q in [-1,1]^2 of
// the zone they were fitted in. Between two zones the pupil box is interpolated and BOTH
// zones are evaluated at the same q, so no polynomial is ever extrapolated.
${evalZoneWgsl()}

// Bilinear lookup of the baked outline grid: max(rho, |sensor| / ROI), <= 1 inside the ghost
fn evalMask(zoneIdx: u32, q: vec2f) -> f32 {
  let uv = clamp(q * 0.5 + vec2f(0.5), vec2f(0.0), vec2f(1.0)) * f32(MASK_N - 1u);
  let i0 = min(u32(floor(uv.x)), MASK_N - 2u);
  let j0 = min(u32(floor(uv.y)), MASK_N - 2u);
  let fr = uv - vec2f(f32(i0), f32(j0));
  let base = u32(P.g.y) + zoneIdx * MASK_N * MASK_N + j0 * MASK_N + i0;
  let v00 = coefs[base];
  let v10 = coefs[base + 1u];
  let v01 = coefs[base + MASK_N];
  let v11 = coefs[base + MASK_N + 1u];
  return mix(mix(v00, v10, fr.x), mix(v01, v11, fr.x), fr.y);
}

// ---- Grid vertex from the polynomial fit ---------------------------------------
// Same outputs as trace(), but evaluated from the fitted polynomials and outline mask of the
// two zones around L. origin is the pupil point in lens space; it is rotated into the zone
// frame and normalised to that zone's (interpolated) pupil box.
fn polyTrace(ghostIdx: u32, channel: u32, origin: vec2f, L: vec3f) -> TraceResult {
  var res: TraceResult;
  res.ok = false;
  let zi = lookupZones(ghostIdx, L);
  if (!zi.ok) {
    return res;
  }
  let p = rotv(origin, zi.cosPhi, -zi.sinPhi);
  let bb = zi.bb;
  let qn = vec2f((2.0 * p.x - bb.x - bb.y) / (bb.y - bb.x), (2.0 * p.y - bb.z - bb.w) / (bb.w - bb.z));
  let deg = u32(P.d.w);
  let e0 = evalZone(zi.i0, channel, qn, deg);
  let e1 = evalZone(zi.i1, channel, qn, deg);
  res.s   = rotv(vec2f(mix(e0[0], e1[0], zi.frac), mix(e0[1], e1[1], zi.frac)), zi.cosPhi, zi.sinPhi);
  res.a   = rotv(vec2f(mix(e0[2], e1[2], zi.frac), mix(e0[3], e1[3], zi.frac)), zi.cosPhi, zi.sinPhi);
  res.tau = mix(e0[4], e1[4], zi.frac);
  res.rho = mix(evalMask(zi.i0, qn), evalMask(zi.i1, qn), zi.frac);
  res.ok  = true;
  return res;
}

// Grid vertex: exact trace (P.b.x = 0) or polynomial (P.b.x = 1)
fn gridSample(ghostIdx: u32, channel: u32, origin: vec2f, L: vec3f) -> TraceResult {
  if (P.b.x > 0.5) {
    return polyTrace(ghostIdx, channel, origin, L);
  }
  return trace(ghostIdx, channel, origin, L, false);
}

// ---- Entry: sparse grid vertices (Hullin 2011; traced or polynomial) ---------------------------------------
// One thread per (ghost slot, channel, grid vertex). Two ways of integrating a finite sun:
//  * mode 0: the light direction is jittered per pass (P.f.y = sample index), one full
//    trace + raster per pass;
//  * mode 1 (single pass): the vertex is traced for the centre of the sun and for two
//    directions one sun radius away along orthogonal tangents. The differences are the
//    derivatives of every output with respect to the point on the sun disk; the rasterizer
//    blurs each triangle by them analytically.
//  * mode 2 (single pass, fitted blur): as mode 1, but the derivatives come from the
//    per-zone blur Jacobian fitted on the CPU, so no extra evaluations are needed.
@compute @workgroup_size(64)
fn gv(@builtin(global_invocation_id) gid: vec3u,
      @builtin(num_workgroups) nw: vec3u,
      @builtin(local_invocation_index) li: u32) {
  loadSharedLens(li);
  workgroupBarrier();

  let gridN = u32(P.b.y);
  let vertsPerSide = gridN + 1u;
  let vertsPerGrid = vertsPerSide * vertsPerSide;
  let numGhosts = u32(P.d.z);
  let idx = gid.y * nw.x * 64u + gid.x;

  let nch = numChannels();
  if (idx >= vertsPerGrid * numGhosts * nch) {
    return;
  }

  let vIdx = idx % vertsPerGrid;
  let rem = idx / vertsPerGrid;
  let channel = rem % nch;
  let ghostSlot = rem / nch;
  let ghostIdx = ghostList[ghostSlot];

  let outBase = ((ghostSlot * nch + channel) * vertsPerGrid + vIdx) * VERT_VEC4;
  verts[outBase + 1u] = vec4f(0.0); // invalid unless traced below

  let singlePass = P.g.z > 0.5;
  var L = normalize(P.a.xyz);
  if (!singlePass && P.a.w > 0.0) {
    let q = r2Sequence(u32(P.f.y));
    L = diskJitter(L, q.x, q.y, P.a.w);
  }

  let zi = lookupZones(ghostIdx, L);
  if (!zi.ok) {
    return;
  }

  let bb = zi.bb;
  let p = vec2f(
    mix(bb.x, bb.y, f32(vIdx % vertsPerSide) / f32(gridN)),
    mix(bb.z, bb.w, f32(vIdx / vertsPerSide) / f32(gridN))
  );
  let origin = rotv(p, zi.cosPhi, zi.sinPhi);

  let res = gridSample(ghostIdx, channel, origin, L);
  if (!res.ok) {
    return;
  }

  // A cell is split into two triangles, each of which carries half of the cell's pupil area
  let triPupilArea = 0.5 * (bb.y - bb.x) * (bb.w - bb.z) / f32(gridN * gridN);
  verts[outBase]      = vec4f(res.s, res.a);
  verts[outBase + 1u] = vec4f(res.rho, res.tau, 1.0, triPupilArea);

  if (P.g.z > 1.5) {
    // Fitted blur (no extra evaluations): the ghost moves rigidly by J u per unit sun offset u,
    // J = d(sensor)/d(light direction) at a fixed iris point, fitted per zone (optics.js).
    // u is taken along (e_theta, e_phi), which is fine as the sun disk is isotropic.
    let jb = u32(P.h.y) + channel * 4u;
    let jz = 4u * nch;   // floats per zone
    let J = mix(
      vec4f(coefs[jb + zi.i0 * jz], coefs[jb + zi.i0 * jz + 1u], coefs[jb + zi.i0 * jz + 2u], coefs[jb + zi.i0 * jz + 3u]),
      vec4f(coefs[jb + zi.i1 * jz], coefs[jb + zi.i1 * jz + 1u], coefs[jb + zi.i1 * jz + 2u], coefs[jb + zi.i1 * jz + 3u]),
      zi.frac) * P.a.w;
    verts[outBase + 2u] = vec4f(rotv(J.xy, zi.cosPhi, zi.sinPhi), rotv(J.zw, zi.cosPhi, zi.sinPhi));
    verts[outBase + 3u] = vec4f(0.0);
    verts[outBase + 4u] = vec4f(0.0);
  } else if (singlePass) {
    let T1 = diskFrameT1(L);
    let T2 = cross(L, T1);
    let r1 = gridSample(ghostIdx, channel, origin, normalize(L + T1 * P.a.w));
    let r2 = gridSample(ghostIdx, channel, origin, normalize(L + T2 * P.a.w));
    // A failed neighbour trace leaves that derivative at zero (the vertex is simply not smeared that way)
    var ds = vec4f(0.0);
    var da = vec4f(0.0);
    var dr = vec4f(0.0);
    if (r1.ok) {
      ds = vec4f(r1.s - res.s, ds.zw);
      da = vec4f(r1.a - res.a, da.zw);
      dr.x = r1.rho - res.rho;
    }
    if (r2.ok) {
      ds = vec4f(ds.xy, r2.s - res.s);
      da = vec4f(da.xy, r2.a - res.a);
      dr.y = r2.rho - res.rho;
    }
    verts[outBase + 2u] = ds;
    verts[outBase + 3u] = da;
    verts[outBase + 4u] = dr;
  }
}

// ---- Tile-binned gather rasterizer for the sparse grid --------------------------
// Each surviving triangle (or sun-blur splat) is built once into a compact record list
// (primBuild); records are binned into TILE x TILE pixel tiles (primBuild counts -> binScan ->
// binFill, with a triangle/tile overlap test); then one workgroup per tile and one thread per pixel
// gathers the triangles of its tile from workgroup memory and writes its own pixel once
// (no per-fragment atomics, no per-triangle pixel loops).
//
// Triangle records are precomputed in pixel space: a bounding box for an early reject, the
// barycentric edge planes and the planes of rho, tau and the aperture position, so a pixel
// test is a handful of FMAs.
//
// Finite sun (single-pass modes, P.g.z > 0.5): the image is the ghost image convolved with
// the sun disk mapped through J = d(sensor)/d(sun offset u). Two regimes, chosen per region:
//  * blur large compared with the grid cells: nodes of a per-grid energy pyramid (cells
//    combined 2x2 per level, energy already clipped) become soft-edged ellipse splats
//    c + J u. The coarsest node that is small compared with its blur is used, so the work
//    per pixel stays roughly constant however large the blur gets.
//  * blur small compared with the cells: triangles. Edges shared by two interior triangles
//    need no blur (blurred neighbours add up to the same smooth density). Boundary triangles
//    (an outer edge - no traced neighbour, a neighbour drawn as a splat, or a fold of the mesh,
//    the ghost's caustic - or thinner than their blur) blur all three edges, a translation;
//    their neighbours blur the shared edge too, so both sides move together. The clipping
//    (rho <= 1, iris) is always blurred. For a sun offset u each blurred constraint is a
//    half-plane in u; the coverage is the fraction of the unit disk inside all of them:
//    one acos when a single constraint is active, otherwise the exact area of the clipped
//    polygon inside the disk. Analytic, noise free, energy conserving.
const TILE = ${GATHER_TILE}u;
const GATHER_BATCH = 64u;
const TRI_VEC4 = 12u;
const SLIVER_T = 1.0;      // a triangle is a sliver when its blur reaches past this x its height
const MIN_THICKNESS = 1.0; // slivers are given this height (pixels), see buildTri
const SUN_LOD_K = 1.0;     // splat a cell / pyramid node when its radius is at most this x its blur radius
const SPLAT_RIM = ${SPLAT_RIM};     // splat soft-rim width, in point spacings (along the blur's minor axis)

@group(0) @binding(9)  var<storage, read_write> tileCount: array<atomic<u32>>; // [0,T): triangles per tile, [T,2T): fill cursors
@group(0) @binding(10) var<storage, read_write> tileOffset: array<u32>;        // exclusive prefix sum of the counts (T+1 entries)
@group(0) @binding(11) var<storage, read_write> tileList: array<u32>;          // primitive ids grouped by tile (capacity P.h.x)
@group(0) @binding(14) var<storage, read_write> prims: array<vec4f>;           // compacted primitive records (capacity P.h.z)

fn numTiles() -> vec2u {
  return vec2u((u32(P.c.z) + TILE - 1u) / TILE, (u32(P.c.w) + TILE - 1u) / TILE);
}

// Triangle record (TRI_VEC4 vec4f, pixel space; a plane is (d/dx, d/dy, value at 0)):
//   area triangles (mode 0)
//     r0: bounding box (incl. sun reach)   r1: w0 plane, w1.dx      r2: w1.dy, w1.c, channel, mode
//     r3: rho plane, density scale         r4: tau plane, -         r5: ap.x plane, ap.y.dx
//     r6: ap.y.dy, ap.y.c, -, -            (sun only)
//     r7: Wj0, Wj1 (edge i covers sun offsets with Wj_i . u <= w_i; Wj2 = -Wj0 - Wj1)
//     r8: d(rho)/du, d(ap.x)/du (at a fixed pixel)    r9: d(ap.y)/du, m0, m1
//     r10: tau at the corners              r11: -, -, m2, blur minor semi-axis (boundary triangles; else 0)
//     (m_i = |Wj_i| for blurred edges; 0 for sharp shared edges)
//   point splats (mode 1): sub-pixel triangles, or cells much smaller than the sun blur
//     r0: bounding box   r1: centroid, energy, ellipse area (0 = tent filter)
//     r2: rim width (pixels), -, channel, mode
//     r3: rho, ap, soft edge width (u units)   r4: J^-1 (rows)
//     r8: d(rho)/du, d(ap.x)/du   r9: d(ap.y)/du, -, -
//   invalid: r2.w = -1
struct Tri {
  ok: bool,
  r: array<vec4f, 12>,
  tileMin: vec2i,
  tileMax: vec2i,
}

fn toPixel(s: vec2f) -> vec2f {
  return vec2f(P.c.z * 0.5 - s.x * P.d.x, P.c.w * 0.5 + s.y * P.d.x);
}

// plane through three values at the triangle corners, from the barycentric planes
fn attrPlane(v: vec3f, e0: vec3f, e1: vec3f) -> vec3f {
  let e2 = vec3f(-e0.x - e1.x, -e0.y - e1.y, 1.0 - e0.z - e1.z);
  return v.x * e0 + v.y * e1 + v.z * e2;
}

// Soft rim of a splat: 1 inside, 0 outside, a smooth step of width ew (in |u|) across the
// ellipse edge. Overlapping splats on the (warped) grid sum flat: a smooth step's ripple on a
// lattice is small for any width beyond the spacing, a linear ramp's is not (it is flat only
// when its width is a whole number of spacings).
fn rimProfile(d: f32, ew: f32) -> f32 {
  let t = clamp((1.0 - d) / ew + 0.5, 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

// Ellipse c + J u (|u| <= 1, J columns c1, c2 in pixels) as a point-splat record
fn pointRecord(t: ptr<function, Tri>, c: vec2f, energy: f32, c1: vec2f, c2: vec2f, spacing: f32) -> bool {
  let detJ = c1.x * c2.y - c1.y * c2.x;
  var ell = 3.14159265 * abs(detJ);
  var ext = vec2f(1.0);
  var ew = 1.0;
  if (P.g.z > 0.5 && ell >= 1.0) {
    (*t).r[4] = vec4f(c2.y, -c2.x, -c1.y, c1.x) / detJ;
    // soften the rim over the point spacing (in every direction, so along the minor axis)
    // so overlapping splats blend without ripples
    ew = min(SPLAT_RIM * max(spacing, 1.0) / max(minAxis(vec4f(c1, c2)), 1.0e-3), 2.0);
    ext = vec2f(length(vec2f(c1.x, c2.x)), length(vec2f(c1.y, c2.y))) * (1.0 + 0.5 * ew);
  } else {
    ell = 0.0;
  }
  // the soft rim (smooth step over [1 - ew/2, 1 + ew/2] in |u|) integrates to more than the
  // disk; normalise so the splat carries exactly its energy
  let ra = 1.0 - 0.5 * ew;
  let rb = 1.0 + 0.5 * ew;
  let r0 = max(ra, 0.0);
  var rimArea = r0 * r0;   // in units of the unit disk: integral of profile(r) 2 r dr
  let dr = (rb - r0) / 16.0;
  for (var k = 0u; k < 16u; k++) {
    let r = r0 + (f32(k) + 0.5) * dr;
    rimArea += rimProfile(r, ew) * 2.0 * r * dr;
  }
  (*t).r[1] = vec4f(c, energy / select(1.0, rimArea, ell > 0.0), ell);
  // r2.x: width of the soft rim in pixels (smooth splats are evaluated on a coarse lattice)
  (*t).r[2] = vec4f(select(0.0, ew * minAxis(vec4f(c1, c2)), ell > 0.0), 0.0, (*t).r[2].z, 1.0);
  (*t).r[3].w = ew;
  let lo = c - ext;
  let hi = c + ext;
  (*t).r[0] = vec4f(lo, hi);
  return !(hi.x < 0.0 || hi.y < 0.0 || lo.x >= P.c.z || lo.y >= P.c.w);
}

fn setTiles(t: ptr<function, Tri>) {
  let nt = vec2i(numTiles());
  (*t).tileMin = clamp(vec2i(floor((*t).r[0].xy / f32(TILE))), vec2i(0), nt - vec2i(1));
  (*t).tileMax = clamp(vec2i(floor((*t).r[0].zw / f32(TILE))), vec2i(0), nt - vec2i(1));
}

// ---- Sun-blur level of detail: per-grid energy pyramid ----------------------------------
// Leaf = one grid cell: clipped energy (tau, rho <= 1, iris at its corners), the energy
// centroid on the sensor (pixels), a bounding radius and the blur J (pixels per unit sun
// offset). Level l > 0 nodes combine 2x2 children (pyramid: one workgroup per grid, a barrier per level).
// The rasterizer uses the coarsest node whose radius is at most SUN_LOD_K x its smallest blur
// semi-axis, as one soft-edged ellipse splat.
@group(0) @binding(12) var<storage, read_write> nodes: array<vec4f>;   // 2 vec4f per node: (centroid, energy, radius), J
@group(0) @binding(13) var<uniform> LV: vec4u;                         // unused (was the level built by nodeBuild)

struct Node {
  c: vec2f,
  e: f32,
  r: f32,
  J: vec4f,
}

fn levelSize(N: u32, l: u32) -> u32 {
  return (N + (1u << l) - 1u) >> l;
}

fn numLevels(N: u32) -> u32 {
  var l = 0u;
  loop {
    if (levelSize(N, l) <= 1u) {
      return l;
    }
    l++;
  }
}

// nodes of levels >= 1 before level l
fn levelOffset(N: u32, l: u32) -> u32 {
  var o = 0u;
  for (var k = 1u; k < l; k++) {
    let n = levelSize(N, k);
    o += n * n;
  }
  return o;
}

fn nodesPerGrid(N: u32) -> u32 {
  return levelOffset(N, numLevels(N) + 1u);
}

// smallest semi-axis of the ellipse {J u, |u| <= 1}
fn minAxis(J: vec4f) -> f32 {
  let a = dot(J.xy, J.xy) + dot(J.zw, J.zw);
  let d = J.x * J.w - J.y * J.z;
  return sqrt(max(0.5 * (a - sqrt(max(a * a - 4.0 * d * d, 0.0))), 0.0));
}

fn leafNode(base: u32, vps: u32, ci: u32, cj: u32) -> Node {
  var nd: Node;
  let K = P.d.x;
  let i0 = base + cj * vps + ci;
  let idx = array<u32, 4>(i0, i0 + 1u, i0 + vps + 1u, i0 + vps);
  var q: array<vec2f, 4>;
  var w: array<f32, 4>;
  var ok: array<bool, 4>;
  var area = 0.0;
  var ds = vec4f(0.0);
  var nds = 0.0;
  for (var k = 0u; k < 4u; k++) {
    let o = idx[k] * VERT_VEC4;
    let v1 = verts[o + 1u];
    ok[k] = v1.z > 0.5;
    if (ok[k]) {
      let v0 = verts[o];
      q[k] = toPixel(v0.xy);
      w[k] = select(0.0, max(v1.y, 0.0), v1.x <= 1.0 && irisOK(v0.zw));
      area = v1.w;
      ds += verts[o + 2u];
      nds += 1.0;
    }
  }
  var ce = vec2f(0.0);
  var lo = vec2f(1.0e9);
  var hi = vec2f(-1.0e9);
  for (var tri = 0u; tri < 2u; tri++) {
    let ib = 1u + tri;
    let ic = 2u + tri;
    if (!(ok[0] && ok[ib] && ok[ic])) {
      continue;
    }
    let ws = w[0] + w[ib] + w[ic];
    let et = area * P.e.w * ws / 3.0;
    lo = min(lo, min(q[0], min(q[ib], q[ic])));
    hi = max(hi, max(q[0], max(q[ib], q[ic])));
    if (et > 0.0) {
      ce += (w[0] * q[0] + w[ib] * q[ib] + w[ic] * q[ic]) / ws * et;
      nd.e += et;
    }
  }
  if (nd.e > 0.0) {
    nd.c = ce / nd.e;
    nd.r = length(max(abs(lo - nd.c), abs(hi - nd.c)));
    ds /= nds;
    nd.J = vec4f(-ds.x, ds.y, -ds.z, ds.w) * K;
  }
  return nd;
}

fn loadNode(k: u32) -> Node {
  var nd: Node;
  let a = nodes[k * 2u];
  nd.c = a.xy;
  nd.e = a.z;
  nd.r = a.w;
  nd.J = nodes[k * 2u + 1u];
  return nd;
}

// Build node (ni, nj) of pyramid level l >= 1 of grid gs from level l - 1 (level 0 = cells, computed on the fly)
fn buildNodeAt(gs: u32, l: u32, ni: u32, nj: u32) {
  let N = u32(P.b.y);
  let n = levelSize(N, l);
  let npg = nodesPerGrid(N);
  let vps = N + 1u;
  let base = gs * vps * vps;
  let nc = levelSize(N, l - 1u);
  let childBase = gs * npg + levelOffset(N, l - 1u);

  var ch: array<Node, 4>;
  for (var k = 0u; k < 4u; k++) {
    let ci = 2u * ni + (k & 1u);
    let cj = 2u * nj + (k >> 1u);
    if (ci >= nc || cj >= nc) {
      continue;
    }
    if (l == 1u) {
      ch[k] = leafNode(base, vps, ci, cj);
    } else {
      ch[k] = loadNode(childBase + cj * nc + ci);
    }
  }
  var e = 0.0;
  var ce = vec2f(0.0);
  var je = vec4f(0.0);
  for (var k = 0u; k < 4u; k++) {
    e += ch[k].e;
    ce += ch[k].c * ch[k].e;
    je += ch[k].J * ch[k].e;
  }
  var nd: Node;
  if (e > 0.0) {
    nd.e = e;
    nd.c = ce / e;
    nd.J = je / e;
    for (var k = 0u; k < 4u; k++) {
      if (ch[k].e > 0.0) {
        nd.r = max(nd.r, length(ch[k].c - nd.c) + ch[k].r);
      }
    }
  }
  let k = gs * npg + levelOffset(N, l) + nj * n + ni;
  nodes[k * 2u] = vec4f(nd.c, nd.e, nd.r);
  nodes[k * 2u + 1u] = nd.J;
}

// Point-splat record for a pyramid node (its clipping is already in the energy)
fn nodeRecord(t: ptr<function, Tri>, nd: Node, channel: u32) -> bool {
  (*t).r[2].z = f32(channel);
  (*t).r[3] = vec4f(-1.0e9, 0.0, 0.0, 0.0);
  return pointRecord(t, nd.c, nd.e, nd.J.xy, nd.J.zw, 2.0 * nd.r);
}

// (1/pi) * integral over the unit disk of max(1 - G x, 0)^2: the mean area, relative to the
// triangle, of a triangle whose blurred edges are shifted by a sun offset (|g| = G)
fn wedgeGain(G: f32) -> f32 {
  if (G <= 1.0) {
    return 1.0 + 0.25 * G * G;
  }
  let c = 1.0 / G;
  let s = sqrt(max(1.0 - c * c, 0.0));
  let a = asin(c) + 1.5707963;
  let i0 = c * s + a;
  let i1 = -(2.0 / 3.0) * s * s * s;
  let i2 = 0.25 * (c * (2.0 * c * c - 1.0) * s + a);
  return (i0 - 2.0 * G * i1 + G * G * i2) * 0.318309886;
}

// Sun blur classification of one triangle of cell (ci, cj): bits 0-2 = edge k is outer (no
// neighbour cell, the neighbour's opposite vertex not traced, the neighbour drawn as a splat,
// or a fold of the mesh - the ghost's caustic), bit 3 = boundary triangle (an outer edge, or
// thinner than its blur: some |Wj| > 1). Edge k is opposite corner k; the triangle across
// edge k is triangle 1 - tri of cell nbCell[k].
fn triInfo(gs: u32, base: u32, vps: u32, N: u32, ci: u32, cj: u32, tri: u32) -> u32 {
  let ia = cj * vps + ci;
  var ib = ia + 1u;
  var ic = ia + vps + 1u;
  if (tri == 1u) {
    ib = ic;
    ic = ia + vps;
  }
  let oa = (base + ia) * VERT_VEC4;
  let ob = (base + ib) * VERT_VEC4;
  let oc = (base + ic) * VERT_VEC4;
  let qs = array<vec2f, 3>(toPixel(verts[oa].xy), toPixel(verts[ob].xy), toPixel(verts[oc].xy));
  let sj = (verts[oa + 2u] + verts[ob + 2u] + verts[oc + 2u]) / 3.0;
  let c1 = vec2f(-sj.x, sj.y) * P.d.x;
  let c2 = vec2f(-sj.z, sj.w) * P.d.x;
  let det = (qs[1].x - qs[0].x) * (qs[2].y - qs[0].y) - (qs[1].y - qs[0].y) * (qs[2].x - qs[0].x);
  var info = 0u;
  if (abs(det) < 1.0e-6) {
    info = 8u;
  } else {
    let g0 = vec2f(qs[1].y - qs[2].y, qs[2].x - qs[1].x) / det;
    let g1 = vec2f(qs[2].y - qs[0].y, qs[0].x - qs[2].x) / det;
    let g2 = -g0 - g1;
    let W0 = vec2f(dot(g0, c1), dot(g0, c2));
    let W1 = vec2f(dot(g1, c1), dot(g1, c2));
    let W2 = vec2f(dot(g2, c1), dot(g2, c2));
    if (max(dot(W0, W0), max(dot(W1, W1), dot(W2, W2))) > SLIVER_T * SLIVER_T) {
      info = 8u;
    }
  }
  let i = i32(ci);
  let j = i32(cj);
  var nbCell: array<vec2i, 3>;
  var nbOpp: array<vec2i, 3>;
  if (tri == 0u) {
    nbCell = array<vec2i, 3>(vec2i(i + 1, j), vec2i(i, j), vec2i(i, j - 1));
    nbOpp = array<vec2i, 3>(vec2i(i + 2, j + 1), vec2i(i, j + 1), vec2i(i, j - 1));
  } else {
    nbCell = array<vec2i, 3>(vec2i(i, j + 1), vec2i(i - 1, j), vec2i(i, j));
    nbOpp = array<vec2i, 3>(vec2i(i + 1, j + 2), vec2i(i - 1, j), vec2i(i + 1, j));
  }
  let Ni = i32(N);
  for (var k = 0u; k < 3u; k++) {
    let nc = nbCell[k];
    let nv = nbOpp[k];
    var inner = nc.x >= 0 && nc.y >= 0 && nc.x < Ni && nc.y < Ni;
    if (inner) {
      inner = nv.x >= 0 && nv.y >= 0 && nv.x <= Ni && nv.y <= Ni;
    }
    var vo = 0u;
    if (inner) {
      vo = (base + u32(nv.y) * vps + u32(nv.x)) * VERT_VEC4;
      inner = verts[vo + 1u].z > 0.5;
    }
    if (inner) {
      // folded when both opposite vertices lie on the same side of the shared edge
      let ea = qs[(k + 1u) % 3u];
      let eb = qs[(k + 2u) % 3u];
      let qn = toPixel(verts[vo].xy);
      let e = eb - ea;
      let sOwn = e.x * (qs[k].y - ea.y) - e.y * (qs[k].x - ea.x);
      let sNb = e.x * (qn.y - ea.y) - e.y * (qn.x - ea.x);
      inner = sOwn * sNb < 0.0;
    }
    if (inner && any(nc != vec2i(i, j))) {
      inner = cellFlag(base, vps, u32(nc.x), u32(nc.y));
    }
    if (!inner) {
      info |= (1u << k) | 8u;
    }
  }
  return info;
}

// Smooth density. The grid gives every triangle the same pupil area, so the image density is
// constant per triangle (its pupil area / its image area) and steps from triangle to triangle:
// a visible grid wherever the density changes quickly (bright ghosts at high exposure). Instead the
// triangle carries a linear density with the same integral: the plane through the densities of its
// three edge neighbours supplies the slope, the triangle's own density the mean. The linear density
// is applied as a factor on the corner values of tau (which the pixels already interpolate), then
// renormalised so the triangle's energy is unchanged. A neighbour that is missing, folded
// over (the caustic) or a sliver leaves the triangle flat.
fn smoothTau(base: u32, vps: u32, N: u32, ci: u32, cj: u32, tri: u32, q: array<vec2f, 3>, area: f32, tau: vec3f) -> vec3f {
  let i = i32(ci);
  let j = i32(cj);
  var nbOpp: array<vec2i, 3>;
  if (tri == 0u) {
    nbOpp = array<vec2i, 3>(vec2i(i + 2, j + 1), vec2i(i, j + 1), vec2i(i, j - 1));
  } else {
    nbOpp = array<vec2i, 3>(vec2i(i + 1, j + 2), vec2i(i - 1, j), vec2i(i + 1, j));
  }
  let Ni = i32(N);
  let cT = (q[0] + q[1] + q[2]) / 3.0;
  let dT = 1.0 / area;
  var xs: array<vec2f, 3>;
  var ys: array<f32, 3>;
  for (var k = 0u; k < 3u; k++) {
    let nv = nbOpp[k];
    if (nv.x < 0 || nv.y < 0 || nv.x > Ni || nv.y > Ni) {
      return tau;
    }
    let vo = (base + u32(nv.y) * vps + u32(nv.x)) * VERT_VEC4;
    if (verts[vo + 1u].z <= 0.5) {
      return tau;
    }
    let ea = q[(k + 1u) % 3u];
    let eb = q[(k + 2u) % 3u];
    let qn = toPixel(verts[vo].xy);
    let e = eb - ea;
    let sOwn = e.x * (q[k].y - ea.y) - e.y * (q[k].x - ea.x);
    let sNb = e.x * (qn.y - ea.y) - e.y * (qn.x - ea.x);
    if (sOwn * sNb >= 0.0 || abs(sNb) < 2.0) {
      return tau;
    }
    xs[k] = (ea + eb + qn) / 3.0 - cT;
    ys[k] = 2.0 / abs(sNb) - dT;   // 1 / neighbour area, relative to this triangle's
  }
  let d1 = xs[1] - xs[0];
  let d2 = xs[2] - xs[0];
  let det = d1.x * d2.y - d1.y * d2.x;
  if (abs(det) < 1.0e-3 * area) {
    return tau;
  }
  let y1 = ys[1] - ys[0];
  let y2 = ys[2] - ys[0];
  let g = vec2f(y1 * d2.y - y2 * d1.y, d1.x * y2 - d2.x * y1) / det;
  let sh = clamp(vec3f(1.0) + area * vec3f(dot(g, q[0] - cT), dot(g, q[1] - cT), dot(g, q[2] - cT)), vec3f(0.25), vec3f(3.0));
  let wt = tau * sh;
  let m1 = wt.x + wt.y + wt.z;
  if (m1 <= 1.0e-12) {
    return tau;
  }
  return wt * ((tau.x + tau.y + tau.z) / m1);
}

// triId -> (ghost slot, channel, cell, triangle); same numbering as the hardware path
fn buildTri(triId: u32) -> Tri {
  var t: Tri;
  t.ok = false;

  let gridN = u32(P.b.y);
  let vertsPerSide = gridN + 1u;
  let vertsPerGrid = vertsPerSide * vertsPerSide;
  let triIdx = triId % 2u;
  let r1 = triId / 2u;
  let cellIdx = r1 % (gridN * gridN);
  let r2 = r1 / (gridN * gridN);
  let channel = r2 % numChannels();

  let ci = cellIdx % gridN;
  let cj = cellIdx / gridN;
  let ia = cj * vertsPerSide + ci;
  var ib = cj * vertsPerSide + ci + 1u;
  var ic = (cj + 1u) * vertsPerSide + ci + 1u;
  if (triIdx == 1u) {
    ib = ic;
    ic = (cj + 1u) * vertsPerSide + ci;
  }
  let base = r2 * vertsPerGrid;

  // Sun blur level of detail: walk the pyramid from the top; the first node that is small
  // compared with its blur represents all cells below it (emitted once, by the first
  // triangle of its first cell). Empty subtrees draw nothing.
  if (P.g.z > 0.5) {
    let npg = nodesPerGrid(gridN);
    for (var l = numLevels(gridN); l >= 1u; l--) {
      let n = levelSize(gridN, l);
      let nd = loadNode(r2 * npg + levelOffset(gridN, l) + (cj >> l) * n + (ci >> l));
      if (nd.e <= 0.0) {
        return t;
      }
      if (nd.r <= SUN_LOD_K * minAxis(nd.J)) {
        let mask = (1u << l) - 1u;
        if (triIdx == 0u && (ci & mask) == 0u && (cj & mask) == 0u && nodeRecord(&t, nd, channel)) {
          setTiles(&t);
          t.ok = true;
        }
        return t;
      }
    }
    let leaf = leafNode(base, vertsPerSide, ci, cj);
    if (leaf.e > 0.0 && leaf.r <= SUN_LOD_K * minAxis(leaf.J)) {
      if (triIdx == 0u && nodeRecord(&t, leaf, channel)) {
        setTiles(&t);
        t.ok = true;
      }
      return t;
    }
  }

  let va = (base + ia) * VERT_VEC4;
  let vb = (base + ib) * VERT_VEC4;
  let vc = (base + ic) * VERT_VEC4;
  let a0 = verts[va];
  let b0 = verts[va + 1u];
  let a1 = verts[vb];
  let b1 = verts[vb + 1u];
  let a2 = verts[vc];
  let b2 = verts[vc + 1u];
  if (b0.z < 0.5 || b1.z < 0.5 || b2.z < 0.5) {
    return t;
  }
  var tauV = vec3f(b0.y, b1.y, b2.y);
  if (max(tauV.x, max(tauV.y, tauV.z)) <= 0.0) {
    return t;
  }

  let W = P.c.z;
  let H = P.c.w;
  let K = P.d.x;
  var q0 = toPixel(a0.xy);
  var q1 = toPixel(a1.xy);
  var q2 = toPixel(a2.xy);
  var det = (q1.x - q0.x) * (q2.y - q0.y) - (q1.y - q0.y) * (q2.x - q0.x);
  var triArea = abs(det) * 0.5;
  if (triArea >= 1.0) {
    tauV = smoothTau(base, vertsPerSide, gridN, ci, cj, triIdx, array<vec2f, 3>(q0, q1, q2), triArea, tauV);
  }
  // A sliver (the mesh folds over along the ghost's caustic: the triangles there are long and have no area, down
  // to exactly none) holds its energy in almost no area. Its density E / area then is huge and the planes divided
  // by det blow up, so a pixel centre that happens to fall inside, or the translated triangle of the sun blur
  // evaluated in float, gives a spike a thousand times brighter than the ghost. Give it a minimum thickness:
  // the vertex opposite its longest edge moves away from that edge, the energy stays.
  {
    let d01 = dot(q1 - q0, q1 - q0);
    let d12 = dot(q2 - q1, q2 - q1);
    let d20 = dot(q0 - q2, q0 - q2);
    let dm = max(d01, max(d12, d20));
    if (dm >= 9.0 && 4.0 * triArea * triArea < MIN_THICKNESS * MIN_THICKNESS * dm) {
      var pa = q0;
      var pb = q1;
      var pc = q2;
      var apexIdx = 2u;   // the vertex opposite the longest edge
      if (dm == d12) {
        pa = q1;
        pb = q2;
        pc = q0;
        apexIdx = 0u;
      } else if (dm == d20) {
        pa = q2;
        pb = q0;
        pc = q1;
        apexIdx = 1u;
      }
      let dir = (pb - pa) / sqrt(dm);
      var nrm = vec2f(-dir.y, dir.x);
      if (dot(pc - pa, nrm) < 0.0) {
        nrm = -nrm;
      }
      let apex = pa + dir * dot(pc - pa, dir) + nrm * MIN_THICKNESS;
      if (apexIdx == 0u) {
        q0 = apex;
      } else if (apexIdx == 1u) {
        q1 = apex;
      } else {
        q2 = apex;
      }
      det = (q1.x - q0.x) * (q2.y - q0.y) - (q1.y - q0.y) * (q2.x - q0.x);
      triArea = abs(det) * 0.5;
    }
  }
  let bbMin = min(q0, min(q1, q2));
  let bbMax = max(q0, max(q1, q2));
  if (bbMax.x - bbMin.x > 2.0 * W || bbMax.y - bbMin.y > 2.0 * H) {
    return t;
  }

  // Sun-disk derivatives (pixel space; sensor x is mirrored, y flipped), averaged over the triangle
  let sun = P.g.z > 0.5;
  var c1 = vec2f(0.0);
  var c2 = vec2f(0.0);
  var dRho = vec2f(0.0);
  var dAp1 = vec2f(0.0);
  var dAp2 = vec2f(0.0);
  if (sun) {
    let s = (verts[va + 2u] + verts[vb + 2u] + verts[vc + 2u]) / 3.0;
    c1 = vec2f(-s.x, s.y) * K;
    c2 = vec2f(-s.z, s.w) * K;
    let f = (verts[va + 3u] + verts[vb + 3u] + verts[vc + 3u]) / 3.0;
    dAp1 = f.xy;
    dAp2 = f.zw;
    dRho = ((verts[va + 4u] + verts[vb + 4u] + verts[vc + 4u]) / 3.0).xy;
  }
  let reach = sqrt(dot(c1, c1) + dot(c2, c2));   // bound of |J u| for |u| <= 1

  // Every corner (hence, by linearity, the whole triangle) is outside the lens for every sun offset
  let rhoV = vec3f(b0.x, b1.x, b2.x);
  if (min(rhoV.x, min(rhoV.y, rhoV.z)) - length(dRho) > 1.0) {
    return t;
  }

  let edge = max(max(length(q1 - q0), length(q2 - q1)), length(q0 - q2));
  let pointMode = triArea < 1.0 && edge < 3.0;
  var lo: vec2f;
  var hi: vec2f;

  if (pointMode) {
    // ---- tent filter at the centroid, or (sun) the ellipse c + J u, |u| <= 1
    let third = vec3f(1.0 / 3.0);
    t.r[2].z = f32(channel);
    t.r[3] = vec4f(dot(rhoV, third), (a0.zw + a1.zw + a2.zw) / 3.0, 0.0);
    if (!pointRecord(&t, (q0 + q1 + q2) / 3.0, dot(tauV, third) * b0.w * P.e.w, c1, c2, edge)) {
      return t;
    }
    lo = t.r[0].xy;
    hi = t.r[0].zw;
  } else {
    // barycentric planes w_i(p) = g_i . p + h_i
    let g0 = vec2f(q1.y - q2.y, q2.x - q1.x) / det;
    let g1 = vec2f(q2.y - q0.y, q0.x - q2.x) / det;
    let e0 = vec3f(g0, (q1.x * q2.y - q1.y * q2.x) / det);
    let e1 = vec3f(g1, (q2.x * q0.y - q2.y * q0.x) / det);
    let rhoP = attrPlane(rhoV, e0, e1);
    let tauP = attrPlane(tauV, e0, e1);
    let apxP = attrPlane(vec3f(a0.z, a1.z, a2.z), e0, e1);
    let apyP = attrPlane(vec3f(a0.w, a1.w, a2.w), e0, e1);
    t.r[1] = vec4f(e0, e1.x);
    t.r[2] = vec4f(e1.y, e1.z, f32(channel), 0.0);
    t.r[3] = vec4f(rhoP, b0.w * P.e.w / triArea);
    t.r[4] = vec4f(tauP, 0.0);
    t.r[5] = vec4f(apxP, apyP.x);
    // r6.z = 1: no clipping anywhere in the triangle (rho is linear and the iris convex, so
    // the corners decide); the pixels then skip the rho and iris tests
    let unclipped = max(rhoV.x, max(rhoV.y, rhoV.z)) <= 1.0 && irisOK(a0.zw) && irisOK(a1.zw) && irisOK(a2.zw);
    t.r[6] = vec4f(apyP.yz, select(0.0, 1.0, unclipped && !sun), 0.0);
    lo = bbMin;
    hi = bbMax;
    if (sun) {
      // w_i(p - J u) = w_i(p) - Wj_i . u ; attr(p - J u) + dAttr . u = attr(p) + (dAttr - grad . J) . u
      let Wj0 = vec2f(dot(g0, c1), dot(g0, c2));
      let Wj1 = vec2f(dot(g1, c1), dot(g1, c2));
      t.r[7] = vec4f(Wj0, Wj1);
      let rhoU = dRho - vec2f(dot(rhoP.xy, c1), dot(rhoP.xy, c2));
      let apUx = vec2f(dAp1.x, dAp2.x) - vec2f(dot(apxP.xy, c1), dot(apxP.xy, c2));
      let apUy = vec2f(dAp1.y, dAp2.y) - vec2f(dot(apyP.xy, c1), dot(apyP.xy, c2));
      t.r[8] = vec4f(rhoU, apUx);

      // Which edges are blurred. A boundary triangle (an outer edge, or thinner than its blur)
      // blurs all three: a plain translation, area exact. Any other triangle blurs the edges
      // it shares with a boundary triangle, so both sides of every edge move together.
      let i = i32(ci);
      let j = i32(cj);
      var nbCell: array<vec2i, 3>;
      if (triIdx == 0u) {
        nbCell = array<vec2i, 3>(vec2i(i + 1, j), vec2i(i, j), vec2i(i, j - 1));
      } else {
        nbCell = array<vec2i, 3>(vec2i(i, j + 1), vec2i(i - 1, j), vec2i(i, j));
      }
      let Ws = array<vec2f, 3>(Wj0, Wj1, -Wj0 - Wj1);
      let mAll = vec3f(length(Ws[0]), length(Ws[1]), length(Ws[2]));
      var m = vec3f(0.0);
      let info = triInfo(r2, base, vertsPerSide, gridN, ci, cj, triIdx);
      let boundary = (info & 8u) != 0u;
      if (boundary) {
        // A boundary triangle small compared with its blur, unclipped for every sun offset:
        // its translated image is close to the blur ellipse itself. Draw it as a soft splat
        // (no per-pixel clipping, so it can use the lattice) carrying the triangle's energy.
        let cen = (q0 + q1 + q2) / 3.0;
        let rad = sqrt(max(dot(q0 - cen, q0 - cen), max(dot(q1 - cen, q1 - cen), dot(q2 - cen, q2 - cen))));
        var clear = rad <= SUN_LOD_K * minAxis(vec4f(c1, c2)) && max(rhoV.x, max(rhoV.y, rhoV.z)) + length(rhoU) <= 1.0;
        let aps = array<vec2f, 3>(a0.zw, a1.zw, a2.zw);
        for (var k = 0u; k < 3u && clear; k++) {
          let g = irisSdf(aps[k]);
          clear = g.x >= length(g.y * apUx + g.z * apUy);
        }
        if (clear) {
          var sp: Tri;
          sp.ok = false;
          sp.r[2].z = f32(channel);
          sp.r[3] = vec4f(-1.0e9, 0.0, 0.0, 0.0);
          if (pointRecord(&sp, cen, dot(tauV, vec3f(1.0 / 3.0)) * b0.w * P.e.w, c1, c2, 2.0 * rad)) {
            setTiles(&sp);
            sp.ok = true;
          }
          return sp;
        }
      }
      if (boundary) {
        m = mAll;
      } else {
        for (var k = 0u; k < 3u; k++) {
          let nc = nbCell[k];
          if ((triInfo(r2, base, vertsPerSide, gridN, u32(nc.x), u32(nc.y), 1u - triIdx) & 8u) != 0u) {
            m[k] = mAll[k];
          }
        }
      }
      if (boundary) {
        lo = bbMin - vec2f(reach);
        hi = bbMax + vec2f(reach);
      } else if (any(m > vec3f(0.0))) {
        // Shifting only some edges by Wj . u leaves the region {w_k >= t_k}: the triangle
        // scaled by max(1 - g . u, 0) (g = sum of the blurred Wj), which holds wedgeGain(|g|)
        // times the triangle's energy on average over the sun disk; divide it out.
        var gsum = vec2f(0.0);
        for (var k = 0u; k < 3u; k++) {
          if (m[k] > 0.0) {
            gsum += Ws[k];
          }
        }
        t.r[3].w /= wedgeGain(length(gsum));
        // corners of {w >= -m}: every pixel the shifted triangle can reach
        let v0 = q0 * (1.0 + m.y + m.z) - m.y * q1 - m.z * q2;
        let v1 = q1 * (1.0 + m.x + m.z) - m.x * q0 - m.z * q2;
        let v2 = q2 * (1.0 + m.x + m.y) - m.x * q0 - m.y * q1;
        lo = min(v0, min(v1, v2));
        hi = max(v0, max(v1, v2));
      }
      t.r[9] = vec4f(apUy, m.xy);
      t.r[10] = vec4f(tauV, 0.0);
      // boundary triangles have no sharp edge: smooth at the scale of the blur's minor axis
      t.r[11] = vec4f(0.0, 0.0, m.z, select(0.0, minAxis(vec4f(c1, c2)), boundary));
      // r6.w = 1: no clipping for any sun offset anywhere in the triangle (rho and the iris
      // distance are linear in u at each corner); the pixels then skip the clip constraints
      var clipFree = max(rhoV.x, max(rhoV.y, rhoV.z)) + length(rhoU) <= 1.0;
      let apc = array<vec2f, 3>(a0.zw, a1.zw, a2.zw);
      for (var k = 0u; k < 3u && clipFree; k++) {
        let g = irisSdf(apc[k]);
        clipFree = g.x >= length(g.y * apUx + g.z * apUy);
      }
      t.r[6].w = select(0.0, 1.0, clipFree);
      // every corner (hence the whole triangle) is outside the lens for every sun offset
      if (min(rhoV.x, min(rhoV.y, rhoV.z)) - length(rhoU) > 1.0) {
        return t;
      }
    }
  }
  if (pointMode && sun) {
    t.r[8] = vec4f(dRho, dAp1.x, dAp2.x);
    t.r[9] = vec4f(dAp1.y, dAp2.y, 0.0, 0.0);
  }

  if (hi.x < 0.0 || hi.y < 0.0 || lo.x >= W || lo.y >= H) {
    return t;
  }
  t.r[0] = vec4f(lo, hi);
  let nt = vec2i(numTiles());
  t.tileMin = clamp(vec2i(floor(lo / f32(TILE))), vec2i(0), nt - vec2i(1));
  t.tileMax = clamp(vec2i(floor(hi / f32(TILE))), vec2i(0), nt - vec2i(1));
  t.ok = true;
  return t;
}

// ---- Entry: flag every cell that is drawn as triangles (single-pass sun blur only) ------------
// ---- Entry: one workgroup per grid builds its whole sun-blur pyramid (level by level, a barrier
// between levels) and then the flags of its cells. One dispatch instead of one per level.
@compute @workgroup_size(256)
fn pyramid(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u,
           @builtin(local_invocation_index) li: u32) {
  let N = u32(P.b.y);
  let gs = wid.y * nw.x + wid.x;
  if (gs >= u32(P.d.z) * numChannels()) {
    return;
  }
  for (var l = 1u; l <= numLevels(N); l++) {
    let n = levelSize(N, l);
    for (var i = li; i < n * n; i += 256u) {
      buildNodeAt(gs, l, i % n, i / n);
    }
    storageBarrier();
    workgroupBarrier();
  }
  let vps = N + 1u;
  let base = gs * vps * vps;
  for (var cell = li; cell < N * N; cell += 256u) {
    let ci = cell % N;
    let cj = cell / N;
    verts[(base + cj * vps + ci) * VERT_VEC4 + 4u].w = select(0.0, 1.0, cellIsTriangles(gs, base, vps, N, ci, cj));
  }
}

// Primitive count (appended by primBuild; the counter sits after the tile counts and cursors)
fn primCount() -> u32 {
  let nt = numTiles();
  return min(atomicLoad(&tileCount[2u * nt.x * nt.y]), u32(P.h.z));
}

fn primTileRange(p: u32) -> vec4i {
  let bb = prims[p * TRI_VEC4];
  let nt = vec2i(numTiles());
  let lo = clamp(vec2i(floor(bb.xy / f32(TILE))), vec2i(0), nt - vec2i(1));
  let hi = clamp(vec2i(floor(bb.zw / f32(TILE))), vec2i(0), nt - vec2i(1));
  return vec4i(lo, hi);
}

// Conservative triangle / tile overlap: every edge, pushed out by the sun reach, must reach the
// tile. The edge planes are read once per primitive (overlapSetup), not once per tile.
struct OverlapTest {
  point: bool,
  ellipse: bool,   // a splat with a blur ellipse: its support is the ellipse, not its box
  c: vec2f,
  Ji: vec4f,
  rimOut: f32,
  e0: vec3f,
  e1: vec3f,
  e2: vec3f,
  ms: vec3f,
}

fn overlapSetup(p: u32) -> OverlapTest {
  let o = p * TRI_VEC4;
  let r1 = prims[o + 1u];
  let r2 = prims[o + 2u];
  var t: OverlapTest;
  t.point = r2.w > 0.5;   // point-like: the bounding box test is enough
  t.ellipse = t.point && r1.w > 0.0;
  t.c = r1.xy;
  t.Ji = vec4f(0.0);
  t.rimOut = 0.0;
  if (t.ellipse) {
    t.Ji = prims[o + 4u];                    // maps pixels to the unit sun disk
    t.rimOut = 1.0 + 0.5 * prims[o + 3u].w;   // the soft rim reaches this far in |u|
  }
  t.e0 = r1.xyz;
  t.e1 = vec3f(r1.w, r2.xy);
  t.e2 = vec3f(-t.e0.x - t.e1.x, -t.e0.y - t.e1.y, 1.0 - t.e0.z - t.e1.z);
  t.ms = vec3f(0.0);   // 0 without sun blur
  if (!t.point && P.g.z > 0.5) {
    t.ms = vec3f(prims[o + 9u].zw, prims[o + 11u].z);
  }
  return t;
}

fn tileOverlaps(t: OverlapTest, tx: i32, ty: i32) -> bool {
  let half = f32(TILE) * 0.5;
  let centre = vec2f(f32(tx), f32(ty)) * f32(TILE) + vec2f(half);
  if (t.point) {
    if (!t.ellipse) {
      return true;
    }
    // the tile (a square of half-width half) against the ellipse, in the unit-disk frame
    let d = centre - t.c;
    let u0 = vec2f(dot(t.Ji.xy, d), dot(t.Ji.zw, d));
    let reach = length(vec2f(abs(t.Ji.x) + abs(t.Ji.y), abs(t.Ji.z) + abs(t.Ji.w))) * half;
    return length(u0) - reach <= t.rimOut;
  }
  return dot(t.e0.xy, centre) + t.e0.z + (abs(t.e0.x) + abs(t.e0.y)) * half + t.ms.x >= 0.0
      && dot(t.e1.xy, centre) + t.e1.z + (abs(t.e1.x) + abs(t.e1.y)) * half + t.ms.y >= 0.0
      && dot(t.e2.xy, centre) + t.e2.z + (abs(t.e2.x) + abs(t.e2.y)) * half + t.ms.z >= 0.0;
}

// Number of triangles in all grids
fn numTris() -> u32 {
  let gridN = u32(P.b.y);
  return gridN * gridN * 2u * u32(P.d.z) * numChannels();
}

// ---- Entry: build each primitive record once, append it to the compact list and count its tiles ----
@compute @workgroup_size(64)
fn primBuild(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let idx = gid.y * nw.x * 64u + gid.x;
  if (idx >= numTris()) {
    return;
  }
  let t = buildTri(idx);
  if (!t.ok) {
    return;
  }
  let nt = numTiles();
  let p = atomicAdd(&tileCount[2u * nt.x * nt.y], 1u);
  if (p >= u32(P.h.z)) {
    return;
  }
  for (var k = 0u; k < TRI_VEC4; k++) {
    prims[p * TRI_VEC4 + k] = t.r[k];
  }
  // count the primitive in every tile it reaches (binFill lists it there after the prefix sum)
  let tr = primTileRange(p);
  let ntx = i32(nt.x);
  let ov = overlapSetup(p);
  for (var ty = tr.y; ty <= tr.w; ty++) {
    for (var tx = tr.x; tx <= tr.z; tx++) {
      if (tileOverlaps(ov, tx, ty)) {
        atomicAdd(&tileCount[u32(ty * ntx + tx)], 1u);
      }
    }
  }
}

// ---- Entry: exclusive prefix sum of the tile counts (one workgroup) ---------------
var<workgroup> sScan: array<u32, 256>;

@compute @workgroup_size(256)
fn binScan(@builtin(local_invocation_index) li: u32) {
  let nt = numTiles();
  let T = nt.x * nt.y;
  let per = (T + 255u) / 256u;
  let s0 = min(li * per, T);
  let s1 = min(s0 + per, T);
  var sum = 0u;
  for (var i = s0; i < s1; i++) {
    sum += atomicLoad(&tileCount[i]);
  }
  sScan[li] = sum;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off <<= 1u) {
    var v = sScan[li];
    if (li >= off) {
      v += sScan[li - off];
    }
    workgroupBarrier();
    sScan[li] = v;
    workgroupBarrier();
  }
  var run = 0u;
  if (li > 0u) {
    run = sScan[li - 1u];
  }
  for (var i = s0; i < s1; i++) {
    tileOffset[i] = run;
    run += atomicLoad(&tileCount[i]);
  }
  if (li == 255u) {
    tileOffset[T] = sScan[255];
  }
}

// ---- Entry: write triangle ids into their tiles' lists ------------------------------
@compute @workgroup_size(64)
fn binFill(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let idx = gid.y * nw.x * 64u + gid.x;
  if (idx >= primCount()) {
    return;
  }
  let tr = primTileRange(idx);
  let nt = numTiles();
  let T = nt.x * nt.y;
  let cap = u32(P.h.x);
  let ov = overlapSetup(idx);
  for (var ty = tr.y; ty <= tr.w; ty++) {
    for (var tx = tr.x; tx <= tr.z; tx++) {
      if (!tileOverlaps(ov, tx, ty)) {
        continue;
      }
      let tile = u32(ty) * nt.x + u32(tx);
      let pos = tileOffset[tile] + atomicAdd(&tileCount[T + tile], 1u);
      if (pos < cap) {
        tileList[pos] = idx;
      }
    }
  }
}

// ---- Analytic sun-disk coverage ---------------------------------------------------------
// Fraction of the unit disk {u} on the side n.u <= d of a line (t = d / |n|)
fn diskFraction(d: f32, n: vec2f) -> f32 {
  let len = length(n);
  if (len < 1.0e-6) {
    return select(0.0, 1.0, d >= 0.0);
  }
  let x = clamp(d / len, -1.0, 1.0);
  return 1.0 - (acos(x) - x * sqrt(1.0 - x * x)) * 0.318309886;
}

// Signed distance to the iris edge in aperture units (positive inside) and its gradient
fn irisSdf(a: vec2f) -> vec3f {
  let r = max(length(a), 1.0e-6);
  let numBlades = P.c.y;
  if (numBlades < 3.0) {
    return vec3f(P.c.x - r, -a / r);
  }
  let sector = 6.2831853 / numBlades;
  let angle = atan2(a.y, a.x);
  let centre = sector * (floor(angle / sector) + 0.5);
  let n = vec2f(cos(centre), sin(centre));
  return vec3f(P.c.x * cos(0.5 * sector) - dot(a, n), -n);
}

// Coverage of the sun disk by "rho <= 1 and inside the iris" at (rho, ap) with u-derivatives
fn clipCoverage(rho: f32, ap: vec2f, rhoU: vec2f, apUx: vec2f, apUy: vec2f) -> f32 {
  let g = irisSdf(ap);
  // g(ap + apU u) ~ g + grad . (apU u) >= 0  <=>  -(apU^T grad) . u <= g
  let irisN = -(g.y * apUx + g.z * apUy);
  return diskFraction(1.0 - rho, rhoU) * diskFraction(g.x, irisN);
}

// Signed area of (unit disk) n (triangle origin, a, b)
fn diskSector(a: vec2f, b: vec2f) -> f32 {
  return 0.5 * atan2(a.x * b.y - a.y * b.x, dot(a, b));
}

fn diskEdgeArea(a: vec2f, b: vec2f) -> f32 {
  let d = b - a;
  let A = dot(d, d);
  if (A < 1.0e-12) {
    return 0.0;
  }
  let B = dot(a, d);
  let disc = B * B - A * (dot(a, a) - 1.0);
  if (disc <= 0.0) {
    return diskSector(a, b);
  }
  let sq = sqrt(disc);
  let t1 = clamp((-B - sq) / A, 0.0, 1.0);
  let t2 = clamp((-B + sq) / A, 0.0, 1.0);
  let p1 = a + d * t1;
  let p2 = a + d * t2;
  // the arcs (atan2) only where an end lies outside the disk
  var area = 0.5 * (p1.x * p2.y - p1.y * p2.x);
  if (t1 > 0.0) {
    area += diskSector(a, p1);
  }
  if (t2 < 1.0) {
    area += diskSector(p2, b);
  }
  return area;
}

// Fraction of the sun disk for which the pixel is covered and passes the clipping. Every
// blurred constraint is a half-plane n . u <= d; those that are always (|d| >= |n|) satisfied
// are dropped, a violated one gives 0. One active constraint: closed form; more: the square
// around the disk clipped by them, intersected exactly with the disk. A translated triangle
// (all three edges blurred) covers the sun offsets of the triangle {Wj_i . u <= w_i}: its
// vertices are known, so it starts from that triangle instead (no clipping without clip
// constraints).
// The clipping half-planes {cK . u <= dK}, at most 5, are kept as a queue in scalars (c0 / d0 first)
fn sunCoverage(w: vec3f, m: vec3f, r7: vec4f, rho: f32, ap: vec2f, r8: vec4f, apUy: vec2f, translated: bool, clipFree: bool) -> f32 {
  var cn: array<vec2f, 5>;
  var cd: array<f32, 5>;
  var na = 0u;
  let Ws = array<vec2f, 3>(r7.xy, r7.zw, -r7.xy - r7.zw);
  for (var i = 0u; i < 3u; i++) {
    if (w[i] < m[i]) {   // m > 0 here: shared edges were rejected by w >= 0 already
      cn[na] = Ws[i];
      cd[na] = w[i];
      na++;
    }
  }
  let ne = na;
  if (!clipFree) {
    let rl = length(r8.xy);
    if (1.0 - rho <= -rl) {
      return 0.0;
    }
    if (1.0 - rho < rl) {
      cn[na] = r8.xy;
      cd[na] = 1.0 - rho;
      na++;
    }
    let g = irisSdf(ap);
    let irisN = -(g.y * r8.zw + g.z * apUy);
    let il = length(irisN);
    if (g.x <= -il) {
      return 0.0;
    }
    if (g.x < il) {
      cn[na] = irisN;
      cd[na] = g.x;
      na++;
    }
  }
  if (na == 0u) {
    return 1.0;
  }
  if (na == 1u) {
    return diskFraction(cd[0], cn[0]);
  }
  // Two halves of one array: the clipper reads one and writes the other (no array copies)
  var poly: array<vec2f, 24>;
  var n = 4u;
  var k0 = 0u;
  var src = 0u;
  let det = Ws[1].x * Ws[2].y - Ws[1].y * Ws[2].x;
  if (translated && ne >= 2u && abs(det) > 1.0e-8) {
    let v0 = vec2f(w.y * Ws[2].y - w.z * Ws[1].y, Ws[1].x * w.z - Ws[2].x * w.y) / det;
    let v1 = vec2f(w.z * Ws[0].y - w.x * Ws[2].y, Ws[2].x * w.x - Ws[0].x * w.z) / det;
    let v2 = vec2f(w.x * Ws[1].y - w.y * Ws[0].y, Ws[0].x * w.y - Ws[1].x * w.x) / det;
    if (na == ne) {
      let a = diskEdgeArea(v0, v1) + diskEdgeArea(v1, v2) + diskEdgeArea(v2, v0);
      return clamp(abs(a) * 0.318309886, 0.0, 1.0);
    }
    poly[0] = v0;
    poly[1] = v1;
    poly[2] = v2;
    n = 3u;
    k0 = ne;
  } else {
    poly[0] = vec2f(-1.0, -1.0);
    poly[1] = vec2f(1.0, -1.0);
    poly[2] = vec2f(1.0, 1.0);
    poly[3] = vec2f(-1.0, 1.0);
  }
  for (var k = k0; k < na; k++) {
    // keep the part with cn . u <= cd (Sutherland-Hodgman)
    let nrm = cn[k];
    let d = cd[k];
    if (n == 0u || dot(nrm, nrm) < 1.0e-12) {
      if (d < 0.0) {
        n = 0u;
      }
      continue;
    }
    let dst = 12u - src;
    var m = 0u;
    for (var i = 0u; i < n; i++) {
      let a = poly[src + i];
      let b = poly[src + (i + 1u) % n];
      let da = dot(nrm, a) - d;
      let db = dot(nrm, b) - d;
      if (da <= 0.0) {
        poly[dst + m] = a;
        m++;
      }
      if ((da <= 0.0) != (db <= 0.0)) {
        poly[dst + m] = a + (b - a) * (da / (da - db));
        m++;
      }
    }
    src = dst;
    n = m;
  }
  var area = 0.0;
  for (var i = 0u; i < n; i++) {
    area += diskEdgeArea(poly[src + i], poly[src + (i + 1u) % n]);
  }
  return clamp(abs(area) * 0.318309886, 0.0, 1.0);
}

// The cell flags, computed once per cell by pyramid and kept in the spare w of the first
// vertex's fourth record (the neighbour lookups of triInfo would otherwise walk the pyramid again)
fn cellFlag(base: u32, vps: u32, ci: u32, cj: u32) -> bool {
  return verts[(base + cj * vps + ci) * VERT_VEC4 + 4u].w > 0.5;
}

// Is the cell drawn as triangles (not as a pyramid splat, and not empty)? Mirrors buildTri.
fn cellIsTriangles(gs: u32, base: u32, vps: u32, N: u32, ci: u32, cj: u32) -> bool {
  let npg = nodesPerGrid(N);
  for (var l = numLevels(N); l >= 1u; l--) {
    let n = levelSize(N, l);
    let nd = loadNode(gs * npg + levelOffset(N, l) + (cj >> l) * n + (ci >> l));
    if (nd.e <= 0.0 || nd.r <= SUN_LOD_K * minAxis(nd.J)) {
      return false;
    }
  }
  let leaf = leafNode(base, vps, ci, cj);
  return !(leaf.e > 0.0 && leaf.r <= SUN_LOD_K * minAxis(leaf.J));
}

// ---- Per-pixel evaluation of one triangle record (energy into the pixel centred at p) ----
fn shadeTri(k: u32, p: vec2f) -> f32 {
  let o = k * TRI_VEC4;
  let sun = P.g.z > 0.5;
  let mode = sTri[o + 2u].w;

  if (mode > 0.5) {
    let r1 = sTri[o + 1u];
    let r3 = sTri[o + 3u];
    let ap = r3.yz;
    if (r1.w <= 0.0) {
      let d = abs(r1.xy - p);
      let w = max(0.0, 1.0 - d.x) * max(0.0, 1.0 - d.y);
      if (w <= 0.0 || r3.x > 1.0 || !irisOK(ap)) {
        return 0.0;
      }
      return r1.z * w;
    }
    let Ji = sTri[o + 4u];
    let d = p - r1.xy;
    let u = vec2f(dot(Ji.xy, d), dot(Ji.zw, d));
    let rim = rimProfile(length(u), r3.w);
    if (rim <= 0.0) {
      return 0.0;
    }
    if (r3.x < -1.0e8) {
      return r1.z / r1.w * rim;   // clipping is already in the energy (pyramid nodes, clear triangles)
    }
    let r8 = sTri[o + 8u];
    let r9 = sTri[o + 9u];
    if (r3.x + dot(r8.xy, u) > 1.0 || !irisOK(ap + vec2f(dot(r8.zw, u), dot(r9.xy, u)))) {
      return 0.0;
    }
    return r1.z / r1.w * rim;
  }

  let r1 = sTri[o + 1u];
  let r2 = sTri[o + 2u];
  let ph = vec3f(p, 1.0);
  let w0 = dot(r1.xyz, ph);
  let w1 = dot(vec3f(r1.w, r2.xy), ph);
  let w2 = 1.0 - w0 - w1;
  let r3 = sTri[o + 3u];
  if (!sun) {
    if (min(w0, min(w1, w2)) < 0.0) {
      return 0.0;
    }
    let r4 = sTri[o + 4u];
    let density = max(dot(r4.xyz, ph), 0.0) * r3.w;
    let r6 = sTri[o + 6u];
    if (r6.z > 0.5) {
      return density;
    }
    let r5 = sTri[o + 5u];
    let rho = dot(r3.xyz, ph);
    let ap = vec2f(dot(r5.xyz, ph), dot(vec3f(r5.w, r6.xy), ph));
    if (rho > 1.0 || !irisOK(ap)) {
      return 0.0;
    }
    return density;
  }
  // shared edges are sharp, outer ones are pushed out by m (their reach over the sun disk)
  let r9 = sTri[o + 9u];
  let w = vec3f(w0, w1, w2);
  let m = vec3f(r9.zw, sTri[o + 11u].z);
  if (any(w + m < vec3f(0.0))) {
    return 0.0;
  }
  let r6 = sTri[o + 6u];
  let clipFree = r6.w > 0.5;
  if (clipFree && all(m == vec3f(0.0))) {
    // sharp, unclipped: the plain density
    return max(dot(sTri[o + 4u].xyz, ph), 0.0) * r3.w;
  }
  var rho = 0.0;
  var ap = vec2f(0.0);
  if (!clipFree) {
    let r5 = sTri[o + 5u];
    rho = dot(r3.xyz, ph);
    ap = vec2f(dot(r5.xyz, ph), dot(vec3f(r5.w, r6.xy), ph));
  }
  // density at the pixel clamped into the triangle (no extrapolation beyond blurred edges)
  let wc = max(w, vec3f(0.0));
  let tauIn = dot(wc, sTri[o + 10u].xyz) / max(wc.x + wc.y + wc.z, 1.0e-6);
  let r7 = sTri[o + 7u];
  let r8 = sTri[o + 8u];
  return max(tauIn, 0.0) * r3.w * sunCoverage(w, m, r7, rho, ap, r8, r9.xy, sTri[o + 11u].w > 0.0, clipFree);
}

// ---- Whole-tile fast path ------------------------------------------------------------
// If the tile lies entirely inside a primitive's plateau (inside the triangle for every sun
// offset and unclipped, or inside the flat part of a splat), its contribution over the tile
// is a plane: value at the tile centre plus a gradient. The loading thread adds that plane to
// per-tile sums once instead of every pixel evaluating the primitive.
// Returns (channel, value at the tile centre, d/dx, d/dy) or channel -1.
fn tilePlane(o: u32, lo: vec2f, hi: vec2f) -> vec4f {
  let none = vec4f(-1.0, 0.0, 0.0, 0.0);
  let r2 = sTri[o + 2u];
  if (r2.z < 0.0) {
    return none;
  }
  // a primitive whose box is smaller than the tile cannot cover it
  let box = sTri[o];
  if (box.z - box.x < hi.x - lo.x || box.w - box.y < hi.y - lo.y) {
    return none;
  }
  let corners = array<vec2f, 4>(lo, vec2f(hi.x, lo.y), hi, vec2f(lo.x, hi.y));
  let centre = 0.5 * (lo + hi);
  let sun = P.g.z > 0.5;

  if (r2.w > 0.5) {
    // splat: only blurred splats without per-pixel clipping (pyramid nodes)
    let r1 = sTri[o + 1u];
    let r3 = sTri[o + 3u];
    if (r1.w <= 0.0 || r3.x > -1.0e8) {
      return none;
    }
    let Ji = sTri[o + 4u];
    let plateau = 1.0 - 0.5 * r3.w;
    for (var k = 0u; k < 4u; k++) {
      let d = corners[k] - r1.xy;
      let u = vec2f(dot(Ji.xy, d), dot(Ji.zw, d));
      if (length(u) > plateau) {
        return none;
      }
    }
    return vec4f(r2.z, r1.z / r1.w, 0.0, 0.0);
  }

  // area triangle: inside (for every sun offset), unclipped, at all four corners (all the
  // tests are linear or concave over the tile, so the corners suffice)
  let r1 = sTri[o + 1u];
  let r3 = sTri[o + 3u];
  let r4 = sTri[o + 4u];
  let r5 = sTri[o + 5u];
  let r6 = sTri[o + 6u];
  var m = vec3f(0.0);
  var r8 = vec4f(0.0);
  var apUy = vec2f(0.0);
  if (sun) {
    let r9 = sTri[o + 9u];
    m = vec3f(r9.zw, sTri[o + 11u].z);
    r8 = sTri[o + 8u];
    apUy = r9.xy;
  }
  for (var k = 0u; k < 4u; k++) {
    let ph = vec3f(corners[k], 1.0);
    let w0 = dot(r1.xyz, ph);
    let w1 = dot(vec3f(r1.w, r2.xy), ph);
    let w = vec3f(w0, w1, 1.0 - w0 - w1);
    if (any(w < m)) {
      return none;
    }
    let rho = dot(r3.xyz, ph);
    let ap = vec2f(dot(r5.xyz, ph), dot(vec3f(r5.w, r6.xy), ph));
    if (dot(r4.xyz, ph) < 0.0) {
      return none;
    }
    if (sun) {
      let g = irisSdf(ap);
      let irisN = -(g.y * r8.zw + g.z * apUy);
      if (1.0 - rho < length(r8.xy) || g.x < length(irisN)) {
        return none;
      }
    } else if (rho > 1.0 || !irisOK(ap)) {
      return none;
    }
  }
  let c = dot(r4.xyz, vec3f(centre, 1.0)) * r3.w;
  return vec4f(r2.z, c, r4.x * r3.w, r4.y * r3.w);
}

// ---- Entry: per-pixel gather, one workgroup per tile ---------------------------------
var<workgroup> sTri: array<vec4f, 768>;   // GATHER_BATCH * TRI_VEC4
var<workgroup> sRange: vec2u;
var<workgroup> sPlane: array<atomic<u32>, 9>;   // f32 bits; per channel: value at the tile centre, d/dx, d/dy
// Smooth splats (soft rim >= LATTICE_MIN_RIM pixels) and blurred boundary triangles (blur
// semi-axes >= LATTICE_MIN_BLUR pixels) are evaluated on a 5 x 5 lattice (spacing TILE / 4)
// and interpolated bilinearly by the pixels. The batch's smooth primitives are dealt out to
// the warps (25 lanes each), whose sums meet in sLatA.
const LATTICE_MIN_RIM = 8.0;
// boundary triangles: smallest blur semi-axis, pixels. Not below the lattice spacing (TILE / 4 = 4): a blur of
// 2-3 pixels sampled every 4 shows as blocky edges (it did at half resolution, where a 2.4 pixel blur qualified)
const LATTICE_MIN_BLUR = 4.0;
var<workgroup> sLat: array<vec4f, 25>;
var<workgroup> sCoarseN: atomic<u32>;
var<workgroup> sCoarseIdx: array<u32, 64>;
// Very smooth primitives (rims / blurs of at least COARSE_MIN_* pixels) need only a 3 x 3 lattice (spacing
// TILE / 2) with biquadratic interpolation, so a warp evaluates three of them at once (9 lanes each).
// They fill sCoarseIdx from the top. Per batch the warps are split between the two lattices (a warp keeps
// one lattice's sums in its register; it hands them over when its lattice changes).
const COARSE_MIN_RIM = 32.0;
const COARSE_MIN_BLUR = 12.0;
var<workgroup> sCoarse3N: atomic<u32>;
var<workgroup> sLat3: array<vec4f, 9>;
var<workgroup> sLat3A: array<atomic<u32>, 27>;
// Per-batch lists of the primitives each band of rows (one warp: BAND_THREADS pixels) must
// evaluate, so a warp only walks the primitives that reach its rows
const BAND_THREADS = 32u;
const NUM_BANDS = TILE * TILE / BAND_THREADS;
var<workgroup> sBandN: array<atomic<u32>, NUM_BANDS>;
var<workgroup> sBand: array<u32, NUM_BANDS * GATHER_BATCH>;
var<workgroup> sLatA: array<atomic<u32>, 75>;   // lattice sums (f32 bits), 25 points x 3 channels

fn latAdd(i: u32, v: f32) {
  var old = atomicLoad(&sLatA[i]);
  loop {
    let r = atomicCompareExchangeWeak(&sLatA[i], old, bitcast<u32>(bitcast<f32>(old) + v));
    if (r.exchanged) {
      break;
    }
    old = r.old_value;
  }
}

// A warp's lattice sums into the tile's: 5 x 5 (25 lanes) or 3 x 3 (27 lanes = 3 groups of 9)
fn flushLat(lat: vec3f, lat5: bool, lane: u32) {
  if (lat5 && lane < 25u) {
    for (var c = 0u; c < 3u; c++) {
      if (lat[c] != 0.0) {
        latAdd(lane * 3u + c, lat[c]);
      }
    }
  }
  if (!lat5 && lane < 27u) {
    for (var c = 0u; c < 3u; c++) {
      if (lat[c] != 0.0) {
        var old = atomicLoad(&sLat3A[(lane % 9u) * 3u + c]);
        loop {
          let r = atomicCompareExchangeWeak(&sLat3A[(lane % 9u) * 3u + c], old, bitcast<u32>(bitcast<f32>(old) + lat[c]));
          if (r.exchanged) {
            break;
          }
          old = r.old_value;
        }
      }
    }
  }
}

// float add on workgroup memory (compare-exchange; contention is one add per primitive)
fn planeAdd(i: u32, v: f32) {
  var old = atomicLoad(&sPlane[i]);
  loop {
    let r = atomicCompareExchangeWeak(&sPlane[i], old, bitcast<u32>(bitcast<f32>(old) + v));
    if (r.exchanged) {
      break;
    }
    old = r.old_value;
  }
}

// a spectral channel's tile plane (value, d/dx, d/dy) into the R, G and B planes
fn planeAddRGB(w: vec3f, tp: vec4f) {
  for (var c = 0u; c < 3u; c++) {
    let wc = select(select(w.z, w.y, c == 1u), w.x, c == 0u);
    if (wc != 0.0) {
      planeAdd(c * 3u, tp.y * wc);
      if (tp.z != 0.0 || tp.w != 0.0) {
        planeAdd(c * 3u + 1u, tp.z * wc);
        planeAdd(c * 3u + 2u, tp.w * wc);
      }
    }
  }
}

// Element t of this thread's share of the batch starting at list position b (zero past the end)
fn fetchRec(b: u32, end: u32, recLen: u32, li: u32, t: u32) -> vec4f {
  let n = min(GATHER_BATCH, end - min(b, end));
  let e = li + t * TILE * TILE;
  if (e >= n * recLen) {
    return vec4f(0.0);
  }
  let k = e / recLen;
  return prims[tileList[b + k] * TRI_VEC4 + (e - k * recLen)];
}

fn storeRec(v: vec4f, n: u32, recLen: u32, li: u32, t: u32) {
  let e = li + t * TILE * TILE;
  if (e < n * recLen) {
    let k = e / recLen;
    sTri[k * TRI_VEC4 + (e - k * recLen)] = v;
  }
}

@compute @workgroup_size(${GATHER_TILE}, ${GATHER_TILE})
fn gather(@builtin(workgroup_id) wid: vec3u,
          @builtin(local_invocation_id) lid: vec3u,
          @builtin(local_invocation_index) li: u32) {
  let nt = numTiles();
  let tile = wid.y * nt.x + wid.x;
  if (li == 0u) {
    let cap = u32(P.h.x);
    sRange = vec2u(min(tileOffset[tile], cap), min(tileOffset[tile + 1u], cap));
  }
  if (li < 9u) {
    atomicStore(&sPlane[li], 0u);
  }
  for (var i = li; i < 75u; i += TILE * TILE) {
    atomicStore(&sLatA[i], 0u);
  }
  if (li < 27u) {
    atomicStore(&sLat3A[li], 0u);
  }
  let range = workgroupUniformLoad(&sRange);
  let tileLo = vec2f(wid.xy * TILE);
  let tileHi = tileLo + vec2f(f32(TILE));

  let px = wid.xy * TILE + lid.xy;
  let W = u32(P.c.z);
  let inside = px.x < W && px.y < u32(P.c.w);
  let p = vec2f(px) + vec2f(0.5);

  var col = vec3f(0.0);
  var lat = vec3f(0.0);
  var latIs5 = true;   // which lattice the sums in lat belong to
  let band = li / BAND_THREADS;
  let lane = li % BAND_THREADS;
  let EMPTY = vec4f(1.0e9, 1.0e9, -1.0e9, -1.0e9);
  // without sun blur only the first 7 vec4f of a record are used
  let recLen = select(7u, TRI_VEC4, P.g.z > 0.5);
  // The batch's records are fetched one batch ahead into registers (3 vec4 per thread cover
  // GATHER_BATCH * TRI_VEC4 records), so their latency hides behind the previous batch's shading.
  var pre0 = fetchRec(range.x, range.y, recLen, li, 0u);
  var pre1 = fetchRec(range.x, range.y, recLen, li, 1u);
  var pre2 = fetchRec(range.x, range.y, recLen, li, 2u);
  for (var b = range.x; b < range.y; b += GATHER_BATCH) {
    let n = min(GATHER_BATCH, range.y - b);
    if (li < NUM_BANDS) {
      atomicStore(&sBandN[li], 0u);
    }
    if (li == 0u) {
      atomicStore(&sCoarseN, 0u);
      atomicStore(&sCoarse3N, 0u);
    }
    // the whole workgroup stores the batch (coalesced)
    storeRec(pre0, n, recLen, li, 0u);
    storeRec(pre1, n, recLen, li, 1u);
    storeRec(pre2, n, recLen, li, 2u);
    workgroupBarrier();
    if (li < n) {
      let r2 = sTri[li * TRI_VEC4 + 2u];
      // pixel centres span [lo + 0.5, hi - 0.5]
      let tp = tilePlane(li * TRI_VEC4, tileLo + vec2f(0.5), tileHi - vec2f(0.5));
      var perPixel = true;
      if (tp.x >= 0.0) {
        planeAddRGB(chanWeight(u32(tp.x)), tp);
        perPixel = false;
      } else if (P.g.z > 0.5) {
        let smoothSplat = r2.w > 0.5 && r2.x >= LATTICE_MIN_RIM && sTri[li * TRI_VEC4 + 3u].x < -1.0e8;
        let smoothTri = r2.w < 0.5 && r2.w > -0.5 && sTri[li * TRI_VEC4 + 11u].w >= LATTICE_MIN_BLUR;
        if (smoothSplat || smoothTri) {
          if (select(sTri[li * TRI_VEC4 + 11u].w >= COARSE_MIN_BLUR, r2.x >= COARSE_MIN_RIM, smoothSplat)) {
            sCoarseIdx[63u - atomicAdd(&sCoarse3N, 1u)] = li;
          } else {
            sCoarseIdx[atomicAdd(&sCoarseN, 1u)] = li;
          }
          perPixel = false;
        }
      }
      if (perPixel) {
        // list it for every band of rows (one warp each) whose pixel centres its box spans
        let bb = sTri[li * TRI_VEC4];
        let x0 = max(ceil(bb.x - tileLo.x - 0.5), 0.0);
        let x1 = min(floor(bb.z - tileLo.x - 0.5), f32(TILE - 1u));
        let y0 = max(ceil(bb.y - tileLo.y - 0.5), 0.0);
        let y1 = min(floor(bb.w - tileLo.y - 0.5), f32(TILE - 1u));
        if (x0 <= x1 && y0 <= y1) {
          let rowsPerBand = BAND_THREADS / TILE;
          // triangles: edge planes, pushed out by the sun reach; a band is listed only if its
          // rectangle of pixels can touch the triangle
          let tri = r2.w < 0.5;
          let r1 = sTri[li * TRI_VEC4 + 1u];
          let es = array<vec3f, 3>(r1.xyz, vec3f(r1.w, r2.xy), vec3f(-r1.x - r1.w, -r1.y - r2.x, 1.0 - r1.z - r2.y));
          let ms = select(vec3f(0.0), vec3f(sTri[li * TRI_VEC4 + 9u].zw, sTri[li * TRI_VEC4 + 11u].z), P.g.z > 0.5);
          let halfBand = vec2f(0.5 * f32(TILE), 0.5 * f32(rowsPerBand));
          for (var bd = u32(y0) / rowsPerBand; bd <= u32(y1) / rowsPerBand; bd++) {
            if (tri) {
              let c = tileLo + vec2f(halfBand.x, (f32(bd) + 0.5) * f32(rowsPerBand));
              var hit = true;
              for (var e = 0u; e < 3u; e++) {
                hit = hit && dot(es[e].xy, c) + es[e].z + dot(abs(es[e].xy), halfBand) + ms[e] >= 0.0;
              }
              if (!hit) {
                continue;
              }
            }
            let slot = atomicAdd(&sBandN[bd], 1u);
            sBand[bd * GATHER_BATCH + slot] = li;
          }
        }
      }
    }
    workgroupBarrier();
    // start fetching the next batch (consumed at the top of the next iteration)
    pre0 = fetchRec(b + GATHER_BATCH, range.y, recLen, li, 0u);
    pre1 = fetchRec(b + GATHER_BATCH, range.y, recLen, li, 1u);
    pre2 = fetchRec(b + GATHER_BATCH, range.y, recLen, li, 2u);
    // One loop, so shadeTri is inlined once (two call sites double the register pressure and
    // the code of the kernel, which costs far more than the loop's few extra selects): first this
    // warp's share of the smooth primitives (every NUM_BANDS-th; their first 25 lanes evaluate the
    // lattice), then the primitives listed for its band of rows (every lane its own pixel).
    {
      var nL = 0u;
      var lat5 = true;                // this warp evaluates the 5 x 5 lattice
      var s0 = band;                  // position (in its lattice's primitives) of the first primitive of this lane
      var pstep = NUM_BANDS;
      var lim = select(0u, 0xFFFFFFFFu, lane < 25u);   // lanes past the lattice skip every primitive
      var lp = tileLo + vec2f(f32(lane % 5u), f32(lane / 5u)) * (f32(TILE) * 0.25);
      if (P.g.z > 0.5) {
        let cnt5 = atomicLoad(&sCoarseN);
        let cnt3 = atomicLoad(&sCoarse3N);
        // split the warps so that both lattices take about the same number of iterations
        let w5 = cnt5 * 3u + cnt3;
        var a = (NUM_BANDS * 3u * cnt5 + w5 / 2u) / max(w5, 1u);
        a = clamp(a, select(0u, 1u, cnt5 > 0u), select(NUM_BANDS, NUM_BANDS - 1u, cnt3 > 0u));
        lat5 = band < a;
        if (lat5) {
          pstep = a;
          lim = select(0u, cnt5, lane < 25u);
          nL = select(0u, (cnt5 - band + a - 1u) / a, cnt5 > band);
        } else {
          let g3 = lane / 9u;
          let pt3 = lane - g3 * 9u;
          let ng = 3u * (NUM_BANDS - a);
          s0 = (band - a) * 3u + g3;
          pstep = ng;
          lim = select(0u, cnt3, g3 < 3u);
          lp = tileLo + vec2f(f32(pt3 % 3u), f32(pt3 / 3u)) * (f32(TILE) * 0.5);
          nL = select(0u, (cnt3 - (band - a) * 3u + ng - 1u) / ng, cnt3 > (band - a) * 3u);
        }
        if (lat5 != latIs5) {
          flushLat(lat, latIs5, lane);
          lat = vec3f(0.0);
          latIs5 = lat5;
        }
      }
      let lbase = select(63u - s0, s0, lat5);
      let lstep = select(0u - pstep, pstep, lat5);
      let nP = atomicLoad(&sBandN[band]);
      for (var i = 0u; i < nL + nP; i++) {
        let isLat = i < nL;
        var k: u32;
        if (isLat) {
          if (s0 + i * pstep >= lim) {
            continue;
          }
          k = sCoarseIdx[lbase + i * lstep];
        } else {
          if (!inside) {
            continue;
          }
          k = sBand[band * GATHER_BATCH + (i - nL)];
        }
        let q = select(p, lp, isLat);
        let bb = sTri[k * TRI_VEC4];
        if (q.x < bb.x || q.y < bb.y || q.x > bb.z || q.y > bb.w) {
          continue;
        }
        // the spectral channel's colour weights (a dynamic index into a vec3 goes through memory)
        let ch = u32(sTri[k * TRI_VEC4 + 2u].z + 0.5);
        let v = shadeTri(k, q) * chanWeight(ch);
        if (isLat) {
          lat += v;
        } else {
          col += v;
        }
      }
    }
    workgroupBarrier();
  }

  if (P.g.z > 0.5) {
    flushLat(lat, latIs5, lane);
  }
  workgroupBarrier();
  if (li < 9u) {
    sLat3[li] = vec4f(bitcast<f32>(atomicLoad(&sLat3A[li * 3u])), bitcast<f32>(atomicLoad(&sLat3A[li * 3u + 1u])), bitcast<f32>(atomicLoad(&sLat3A[li * 3u + 2u])), 0.0);
  }
  if (li < 25u) {
    sLat[li] = vec4f(bitcast<f32>(atomicLoad(&sLatA[li * 3u])), bitcast<f32>(atomicLoad(&sLatA[li * 3u + 1u])), bitcast<f32>(atomicLoad(&sLatA[li * 3u + 2u])), 0.0);
  }
  workgroupBarrier();
  let lq = (p - tileLo) / (f32(TILE) * 0.25);
  let li0 = min(vec2u(lq), vec2u(3u));
  let lf = lq - vec2f(li0);
  let l00 = sLat[li0.y * 5u + li0.x].xyz;
  let l10 = sLat[li0.y * 5u + li0.x + 1u].xyz;
  let l01 = sLat[(li0.y + 1u) * 5u + li0.x].xyz;
  let l11 = sLat[(li0.y + 1u) * 5u + li0.x + 1u].xyz;
  col += mix(mix(l00, l10, lf.x), mix(l01, l11, lf.x), lf.y);
  // biquadratic interpolation of the 3 x 3 lattice (nodes at 0, 1/2, 1 of the tile)
  let uq = lq * 0.25;
  let wx = vec3f((1.0 - uq.x) * (1.0 - 2.0 * uq.x), 4.0 * uq.x * (1.0 - uq.x), uq.x * (2.0 * uq.x - 1.0));
  let wy = vec3f((1.0 - uq.y) * (1.0 - 2.0 * uq.y), 4.0 * uq.y * (1.0 - uq.y), uq.y * (2.0 * uq.y - 1.0));
  col += (sLat3[0].xyz * wx.x + sLat3[1].xyz * wx.y + sLat3[2].xyz * wx.z) * wy.x
       + (sLat3[3].xyz * wx.x + sLat3[4].xyz * wx.y + sLat3[5].xyz * wx.z) * wy.y
       + (sLat3[6].xyz * wx.x + sLat3[7].xyz * wx.y + sLat3[8].xyz * wx.z) * wy.z;
  let dc = p - 0.5 * (tileLo + tileHi);
  for (var c = 0u; c < 3u; c++) {
    let pl = vec3f(bitcast<f32>(atomicLoad(&sPlane[c * 3u])), bitcast<f32>(atomicLoad(&sPlane[c * 3u + 1u])), bitcast<f32>(atomicLoad(&sPlane[c * 3u + 2u])));
    col[c] += max(pl.x + pl.y * dc.x + pl.z * dc.y, 0.0);
  }

  // Each pixel is owned by exactly one thread: plain read-modify-write, no contention.
  // (Adds rather than stores so multi-pass sun jitter accumulates.)
  if (inside) {
    let pix = px.y * W + px.x;
    for (var c = 0u; c < 3u; c++) {
      if (col[c] > 0.0) {
        let i = pix * 3u + c;
        let old = atomicLoad(&acc[i]);
        let add = u32(min(col[c] * P.g.w + 0.5, 4.2e9));
        atomicStore(&acc[i], select(0xFFFFFFFFu, old + add, old <= 0xFFFFFFFFu - add));
      }
    }
  }
}

// ---- Entry: quasi-Monte Carlo ray splatting (exact trace or polynomial) ------
// Every ghost owns nch x N workgroup-aligned sample blocks (one per spectral channel; N, a multiple of 64,
// depends on the ghost: see the sample budget in main.js). ghostList holds the ghost indices, then (from
// index numGhosts on) the cumulative end of each ghost's blocks, in workgroups. All threads of a workgroup
// share one (ghost, channel) pair and can share the ghost's step list in workgroup memory.
var<workgroup> sSlot: u32;

@compute @workgroup_size(64)
fn cs(@builtin(global_invocation_id) gid: vec3u,
      @builtin(num_workgroups) nw: vec3u,
      @builtin(workgroup_id) wid: vec3u,
      @builtin(local_invocation_index) li: u32) {
  let numGhosts = u32(P.d.z);
  let wgIdx = wid.y * nw.x + wid.x;
  if (li == 0u) {
    var lo = 0u;
    var hi = numGhosts;
    while (lo < hi) {   // first ghost whose blocks end after this workgroup
      let mid = (lo + hi) / 2u;
      if (ghostList[numGhosts + mid] > wgIdx) { hi = mid; } else { lo = mid + 1u; }
    }
    sSlot = lo;
  }
  workgroupBarrier();
  let wgSlot = sSlot;
  let valid = wgSlot < numGhosts;
  let wgGhost = ghostList[min(wgSlot, max(numGhosts, 1u) - 1u)];
  loadSharedLens(li);
  sSteps[li] = steps[wgGhost * STEP_STRIDE + li];
  workgroupBarrier();

  if (!valid) {
    return;
  }

  let wgStart = select(0u, ghostList[numGhosts + wgSlot - 1u], wgSlot > 0u);
  let numSamples = (ghostList[numGhosts + wgSlot] - wgStart) * 64u / numChannels();   // samples per channel of this ghost
  let local = (wgIdx - wgStart) * 64u + li;

  let sampleIdx = local % numSamples;
  let channel = local / numSamples;
  let ghostIdx = wgGhost;

  // R2 sequence over the pupil + random jitter over the light disk
  let seed = ghostIdx * 9781u + u32(P.d.y) * 6271u;
  let q = vec2f(
    f32(sampleIdx * 3242174889u + pcg(seed)),
    f32(sampleIdx * 2447445414u + pcg(seed + 1u))
  ) * (1.0 / 4294967296.0);
  let L = diskJitter(
    normalize(P.a.xyz),
    rnd(sampleIdx * 3u + seed + 7u),
    rnd(sampleIdx * 5u + seed + 11u),
    P.a.w
  );

  let zi = lookupZones(ghostIdx, L);
  if (!zi.ok) {
    return;
  }

  let bb = zi.bb;
  let p = vec2f(mix(bb.x, bb.y, q.x), mix(bb.z, bb.w, q.y));
  var sensorPos: vec2f;
  var aperturePos: vec2f;
  var rho: f32;
  var tau: f32;

  if (P.b.x < 0.5) {
    let res = trace(ghostIdx, channel, rotv(p, zi.cosPhi, zi.sinPhi), L, true);
    if (!res.ok) {
      return;
    }
    sensorPos = res.s;
    aperturePos = res.a;
    rho = res.rho;
    tau = res.tau;
  } else {
    let deg = u32(P.b.y);
    let qn = q * 2.0 - vec2f(1.0);   // same normalised coordinate in both zones
    let e0 = evalZone(zi.i0, channel, qn, deg);
    let e1 = evalZone(zi.i1, channel, qn, deg);
    sensorPos   = rotv(vec2f(mix(e0[0], e1[0], zi.frac), mix(e0[1], e1[1], zi.frac)), zi.cosPhi, zi.sinPhi);
    aperturePos = rotv(vec2f(mix(e0[2], e1[2], zi.frac), mix(e0[3], e1[3], zi.frac)), zi.cosPhi, zi.sinPhi);
    tau = mix(e0[4], e1[4], zi.frac);
    rho = mix(evalMask(zi.i0, qn), evalMask(zi.i1, qn), zi.frac);
  }

  if (rho > 1.0 || tau <= 0.0 || !irisOK(aperturePos)) {
    return;
  }

  let area = (bb.y - bb.x) * (bb.w - bb.z);
  let energy = tau * area / f32(numSamples) * P.e.w;

  let W = i32(P.c.z);
  let H = i32(P.c.w);
  let ix = i32(floor(f32(W) * 0.5 - sensorPos.x * P.d.x));
  let iy = i32(floor(f32(H) * 0.5 + sensorPos.y * P.d.x));
  if (ix < 0 || iy < 0 || ix >= W || iy >= H) {
    return;
  }

  splatChan(u32(iy * W + ix), channel, energy * P.g.w);
}

// ---- Entry: fold this frame's fixed-point buffer into the float history -------
// P.g.x = number of frames already averaged (0 = replace, i.e. no accumulation).
@compute @workgroup_size(64)
fn resolve(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let idx = gid.y * nw.x * 64u + gid.x;
  let numPixels = u32(P.c.z) * u32(P.c.w);
  if (idx >= numPixels) {
    return;
  }
  // A ghost-buffer pixel covers P.h.w x P.h.w image pixels: report the flux per image pixel
  let cur = vec3f(f32(atomicLoad(&acc[idx * 3u])), f32(atomicLoad(&acc[idx * 3u + 1u])), f32(atomicLoad(&acc[idx * 3u + 2u]))) / (P.g.w * P.h.w * P.h.w);
  let prev = hist[idx].xyz;
  hist[idx] = vec4f(prev + (cur - prev) / (P.g.x + 1.0), 1.0);
}
`;

// ---------------------------------------------------------------------------
// Hardware rasterizer for the Hullin grid. Reads the traced vertices written by
// gv and blends fragments into the same fixed-point buffer with atomics (the colour
// target is a dummy with writeMask 0; it only defines the viewport).
// ---------------------------------------------------------------------------
const HW_SOURCE = `
${WGSL_COMMON}

const VERT_VEC4 = ${VERT_VEC4}u;
const MIN_THICKNESS = 1.0;   // sliver thickness, pixels (see buildTri)

@group(0) @binding(1) var<storage, read> verts: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> acc: array<atomic<u32>>;

struct HwVertex {
  @builtin(position) pos: vec4f,
  @location(0) ap: vec2f,
  @location(1) rho: f32,
  @location(2) tau: f32,
  @location(3) @interpolate(flat) gain: f32,
  @location(4) @interpolate(flat) chan: u32,
}

// One vertex invocation per triangle corner: vertex_index -> (ghost, channel, cell, triangle, corner)
@vertex
fn hwVs(@builtin(vertex_index) vi: u32) -> HwVertex {
  var out: HwVertex;
  out.pos = vec4f(2.0, 2.0, 0.5, 1.0); // outside clip space = culled
  out.ap = vec2f(0.0);
  out.rho = 2.0;
  out.tau = 0.0;
  out.gain = 0.0;
  out.chan = 0u;

  let gridN = u32(P.b.y);
  let vertsPerSide = gridN + 1u;
  let vertsPerGrid = vertsPerSide * vertsPerSide;

  let corner = vi % 3u;
  let triId = vi / 3u;
  let triIdx = triId % 2u;
  let r1 = triId / 2u;
  let cellIdx = r1 % (gridN * gridN);
  let r2 = r1 / (gridN * gridN);
  let nch = numChannels();
  let channel = r2 % nch;
  let ghostSlot = r2 / nch;

  let ci = cellIdx % gridN;
  let cj = cellIdx / gridN;
  let ia = cj * vertsPerSide + ci;
  var ib = cj * vertsPerSide + ci + 1u;
  var ic = (cj + 1u) * vertsPerSide + ci + 1u;
  if (triIdx == 1u) {
    ib = ic;
    ic = (cj + 1u) * vertsPerSide + ci;
  }

  let base = (ghostSlot * nch + channel) * vertsPerGrid;
  let a0 = verts[(base + ia) * VERT_VEC4];
  let b0 = verts[(base + ia) * VERT_VEC4 + 1u];
  let a1 = verts[(base + ib) * VERT_VEC4];
  let b1 = verts[(base + ib) * VERT_VEC4 + 1u];
  let a2 = verts[(base + ic) * VERT_VEC4];
  let b2 = verts[(base + ic) * VERT_VEC4 + 1u];
  if (b0.z < 0.5 || b1.z < 0.5 || b2.z < 0.5) {
    return out;
  }

  let W = P.c.z;
  let H = P.c.w;
  let K = P.d.x;
  let q0 = vec2f(W * 0.5 - a0.x * K, H * 0.5 + a0.y * K);
  let q1 = vec2f(W * 0.5 - a1.x * K, H * 0.5 + a1.y * K);
  let q2 = vec2f(W * 0.5 - a2.x * K, H * 0.5 + a2.y * K);

  let det = (q1.x - q0.x) * (q2.y - q0.y) - (q1.y - q0.y) * (q2.x - q0.x);
  var triArea = abs(det) * 0.5;
  let d01 = dot(q1 - q0, q1 - q0);
  let d12 = dot(q2 - q1, q2 - q1);
  let d20 = dot(q0 - q2, q0 - q2);
  let dm = max(d01, max(d12, d20));
  if (dm < 1.0e-8) {
    return out;
  }
  let bbMin = min(q0, min(q1, q2));
  let bbMax = max(q0, max(q1, q2));
  if (bbMax.x - bbMin.x > 2.0 * W || bbMax.y - bbMin.y > 2.0 * H) {
    return out;
  }

  // Sub-pixel triangles would often miss every pixel centre. Grow them (about the
  // centroid) to ~1 pixel of area and keep the energy density E / area, which keeps the
  // expected energy per pixel unbiased.
  var qs = array<vec2f, 3>(q0, q1, q2);
  var scale = 1.0;
  if (dm >= 9.0 && 4.0 * triArea * triArea < MIN_THICKNESS * MIN_THICKNESS * dm) {
    // a sliver (long, hardly any area: the fold of the mesh) grown to a minimum thickness instead, like the
    // gather rasterizer does: the vertex opposite its longest edge moves away from that edge
    var apexIdx = 2u;
    if (dm == d12) {
      apexIdx = 0u;
    } else if (dm == d20) {
      apexIdx = 1u;
    }
    let pa = qs[(apexIdx + 1u) % 3u];
    let pb = qs[(apexIdx + 2u) % 3u];
    let pc = qs[apexIdx];
    let dir = (pb - pa) / sqrt(dm);
    var nrm = vec2f(-dir.y, dir.x);
    if (dot(pc - pa, nrm) < 0.0) {
      nrm = -nrm;
    }
    qs[apexIdx] = pa + dir * dot(pc - pa, dir) + nrm * MIN_THICKNESS;
    triArea = 0.5 * sqrt(dm) * MIN_THICKNESS;
  } else if (triArea < 1.0) {
    scale = min(inverseSqrt(max(triArea, 1.0e-6)), 1000.0);
  }
  let centroid = (qs[0] + qs[1] + qs[2]) / 3.0;
  var aps = array<vec2f, 3>(a0.zw, a1.zw, a2.zw);
  var rhos = array<f32, 3>(b0.x, b1.x, b2.x);
  var taus = array<f32, 3>(b0.y, b1.y, b2.y);

  let qv = centroid + (qs[corner] - centroid) * scale;
  out.pos = vec4f(qv.x / W * 2.0 - 1.0, 1.0 - qv.y / H * 2.0, 0.5, 1.0);
  out.ap = aps[corner];
  out.rho = rhos[corner];
  out.tau = taus[corner];
  out.gain = b0.w / (triArea * scale * scale) * P.e.w * P.g.w;
  out.chan = channel;
  return out;
}

@fragment
fn hwFs(in: HwVertex) -> @location(0) vec4f {
  if (in.rho > 1.0 || !irisOK(in.ap)) {
    return vec4f(0.0);
  }
  let Wi = u32(P.c.z);
  let ix = u32(in.pos.x);
  let iy = u32(in.pos.y);
  splatChan(iy * Wi + ix, in.chan, in.tau * in.gain);
  return vec4f(0.0);
}
`;

// ---------------------------------------------------------------------------
// Display pass
//   U[0].xyz right, U[1].xyz up, U[2].xyz forward
//   U[3]: xyz sun direction, w sun disk cosine threshold
//   U[4]: x width, y height, z pixel scale, w focal length
//   U[5]: x exposure, y view (0 selected, 1 reference, 2 diff), z blur radius
// ---------------------------------------------------------------------------
const FS_SOURCE = `
@group(0) @binding(0) var<uniform> U: array<vec4f, 8>;
@group(0) @binding(1) var<storage, read> A: array<vec4f>; // history of the selected method
@group(0) @binding(2) var<storage, read> B: array<vec4f>; // history of the reference

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
}

// Reconstruction of a ghost buffer (U[7]: x, y size in texels, z image pixels per texel, w filter) at an
// image position p (pixel units, pixel centres at +0.5). Texel centres sit at integer coordinates of t.
fn cubicWeights(f: f32, bspline: bool) -> vec4f {
  let f2 = f * f;
  let f3 = f2 * f;
  if (bspline) {
    return vec4f((1.0 - f) * (1.0 - f) * (1.0 - f), 3.0 * f3 - 6.0 * f2 + 4.0, -3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0, f3) / 6.0;
  }
  // Catmull-Rom
  return vec4f(-0.5 * f3 + f2 - 0.5 * f, 1.5 * f3 - 2.5 * f2 + 1.0, -1.5 * f3 + 2.0 * f2 + 0.5 * f, 0.5 * f3 - 0.5 * f2);
}

${['A', 'B'].map(n => `
fn tex${n}(x: i32, y: i32) -> vec3f {
  let gw = i32(U[7].x);
  let gh = i32(U[7].y);
  return ${n}[u32(clamp(y, 0, gh - 1) * gw + clamp(x, 0, gw - 1))].xyz;
}

fn up${n}(p: vec2f) -> vec3f {
  let mode = u32(U[7].w);
  let s = U[7].z;
  let t = vec2f(U[7].x, U[7].y) * 0.5 + (p - vec2f(U[4].x, U[4].y) * 0.5) / s - vec2f(0.5);
  let i = vec2i(floor(t));
  let f = t - vec2f(i);
  if (s <= 1.0 || mode == 0u) {
    let n = vec2i(floor(t + vec2f(0.5)));
    return tex${n}(n.x, n.y);
  }
  if (mode == 1u) {
    return mix(mix(tex${n}(i.x, i.y), tex${n}(i.x + 1, i.y), f.x), mix(tex${n}(i.x, i.y + 1), tex${n}(i.x + 1, i.y + 1), f.x), f.y);
  }
  let wx = cubicWeights(f.x, mode == 4u);
  let wy = cubicWeights(f.y, mode == 4u);
  var sum = vec3f(0.0);
  var lo = vec3f(1e30);
  var hi = vec3f(-1e30);
  for (var j = 0; j < 4; j++) {
    var row = vec3f(0.0);
    for (var k = 0; k < 4; k++) {
      let v = tex${n}(i.x + k - 1, i.y + j - 1);
      row += wx[k] * v;
      if (j == 1 || j == 2) {
        if (k == 1 || k == 2) {
          lo = min(lo, v);
          hi = max(hi, v);
        }
      }
    }
    sum += wy[j] * row;
  }
  if (mode == 3u) {
    sum = clamp(sum, lo, hi);   // Catmull-Rom without the overshoot (ringing) of its negative lobes
  }
  return max(sum, vec3f(0.0));
}
`).join('')}

// Sky is black; only the sun disk is drawn
fn scene(dir: vec3f) -> vec3f {
  var col = vec3f(0.0);
  if (dir.y >= 0.0 && dot(dir, U[3].xyz) > U[3].w) {
    col = vec3f(60.0, 55.0, 45.0);
  }
  return col;
}
// Procedural sky + sun + fogged checkerboard ground plane
// fn scene(dir: vec3f) -> vec3f {
//   let sunDir = U[3].xyz;
//   let cosSun = dot(dir, sunDir);
//   var col = vec3f(0.0);

//   if (dir.y >= 0.0) {
//     // Sky gradient + solar glow + sun disk
//     col = mix(vec3f(0.62, 0.74, 0.95), vec3f(0.14, 0.30, 0.68), sqrt(dir.y)) + vec3f(1.0, 0.8, 0.5) * pow(max(cosSun, 0.0), 64.0) * 0.3;
//     if (cosSun > U[3].w) {
//       col = vec3f(60.0, 55.0, 45.0);
//     }
//   } else {
//     // Intersect ground plane at y = 0
//     let t = -U[6].y / dir.y;
//     let hitXZ = U[6].xz + dir.xz * t;
//     let checker = f32((i32(floor(hitXZ.x)) + i32(floor(hitXZ.y))) & 1);
//     col = mix(vec3f(0.22, 0.25, 0.19), vec3f(0.36, 0.40, 0.30), checker);
//     col = mix(vec3f(0.70, 0.78, 0.90), col, exp(-t * 0.02)); // Distance fog
//   }
//   return col;
// }

@fragment
fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let k = U[4].z;
  let focal = U[4].w;
  let xm =  (pos.x - U[4].x * 0.5) / k;
  let ym = -(pos.y - U[4].y * 0.5) / k;
  let dir = normalize(U[0].xyz * (xm / focal) + U[1].xyz * (ym / focal) + U[2].xyz);

  // Optional inverse-distance-squared blur ("denoise")
  let radius = i32(U[5].z);

  var a = vec3f(0.0);
  var b = vec3f(0.0);
  var weightSum = 0.0;
  for (var j = -radius; j <= radius; j++) {
    for (var i = -radius; i <= radius; i++) {
      let w = 1.0 / (1.0 + f32(i * i + j * j));
      a += w * upA(pos.xy + vec2f(f32(i), f32(j)));
      b += w * upB(pos.xy + vec2f(f32(i), f32(j)));
      weightSum += w;
    }
  }
  a /= weightSum;
  b /= weightSum;

  let exposure = U[5].x;
  let viewMode = u32(U[5].y);
  var col = scene(dir);

  if (viewMode == 0u) {
    col += a * exposure;
  } else if (viewMode == 1u) {
    col += b * exposure;
  } else {
    // red = selected method brighter, blue = reference brighter
    let diffLum = dot((a - b) * exposure, vec3f(0.3, 0.6, 0.1));
    col = col * 0.25 + vec3f(max(diffLum, 0.0), 0.2 * abs(diffLum), max(-diffLum, 0.0));
  }

  return vec4f(1.0 - exp(-col), 1.0);
}
`;