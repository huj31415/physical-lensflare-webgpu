// ===========================================================================
// shaders.js — WGSL for the flare scatter (compute), the optional hardware
// rasterizer, and the display pass. Constants come from optics.js.
// ===========================================================================

const wgslFloat = x => (Number.isInteger(x) ? x.toFixed(1) : String(x));

// ---------------------------------------------------------------------------
// Code shared by the compute and hardware-raster modules.
// Each module must declare `acc` (the fixed-point accumulation buffer).
//
// Uniform block (7 vec4f, one block per dispatch via dynamic offset):
//   a: xyz = light direction (lens space), w = light angular radius
//   b: x = 0 exact trace / 1 polynomial, y = grid size (Hullin) or poly degree,
//      z = sample count, w = max pupil radius
//   c: x = iris radius, y = iris blade count, z = image width, w = image height
//   d: x = sensor->pixel scale K, y = random seed, z = active ghost count
//   e: x = zone angle step, y = zone count, z = sensor z, w = energy multiplier
//   f: x = surface count, y = jitter sample index, z = jitter passes, w = coating mode
//   g: x = frames already in the history (resolve), y = offset of the rho masks in `coefs`,
//      z = Hullin sun-disk mode (0 = jitter the light per pass, 1 = single pass with offset rays),
//      w = sun-disk samples per triangle / pixel (single-pass mode)
//
// Hullin grid vertices (`verts`), VERT_VEC4 vec4f each:
//   0: sensor xy, aperture xy            1: rho, tau, valid, pupil area per triangle
//   2: d(sensor xy)/d(sun u), d(sensor xy)/d(sun v)       (single-pass mode only)
//   3: d(aperture xy)/d(sun u), d(aperture xy)/d(sun v)   (single-pass mode only)
//   4: d(rho)/d(sun u), d(rho)/d(sun v), 0, 0              (single-pass mode only)
// where (u, v) are the coordinates of a point on the sun disk in units of the sun radius.
// ---------------------------------------------------------------------------
const VERT_VEC4 = 5;
const WGSL_COMMON = `
struct Params {
  a: vec4f,
  b: vec4f,
  c: vec4f,
  d: vec4f,
  e: vec4f,
  f: vec4f,
  g: vec4f,
}
@group(0) @binding(0) var<uniform> P: Params;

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
`;

// ---------------------------------------------------------------------------
// Compute module: exact trace / polynomial scatter (cs), Hullin grid trace (gv)
// and software rasterizer (rs), plus the history resolve pass.
// ---------------------------------------------------------------------------
const CS_SOURCE = `
${WGSL_COMMON}

const COAT = ${wgslFloat(COAT_FLAT)};
const COAT_MIN_INDEX = ${wgslFloat(COAT_MIN_INDEX)};
const STEP_STRIDE = ${STEP_STRIDE}u;
const FIT_STRIDE = ${FIT_STRIDE}u;
const MASK_N = ${MASK_N}u;
const VERT_VEC4 = ${VERT_VEC4}u;

@group(0) @binding(1) var<storage, read> lens: array<vec4f>;       // 2 vec4f per surface: [z, radius, aperture, isIris], [nR, nG, nB, coatLambda0]
@group(0) @binding(2) var<storage, read> steps: array<u32>;        // STEP_STRIDE u32 per ghost: [count, packed steps...]
@group(0) @binding(3) var<storage, read> zones: array<vec4f>;      // 2 vec4f per zone: [xmin,xmax,ymin,ymax], [valid, rMin, 0, 0]
@group(0) @binding(4) var<storage, read> coefs: array<f32>;        // polynomial fits, then rho masks (offset P.g.y)
@group(0) @binding(5) var<storage, read_write> acc: array<atomic<u32>>; // fixed-point RGB (x1e8)
@group(0) @binding(6) var<storage, read_write> verts: array<vec4f>;     // Hullin grid vertices
@group(0) @binding(7) var<storage, read_write> hist: array<vec4f>;      // float history (temporal accumulation)
@group(0) @binding(8) var<storage, read> ghostList: array<u32>;         // indices of the ghosts that are not culled

// Workgroup copies of data every thread needs
var<workgroup> sLens: array<vec4f, 64>;
var<workgroup> sSteps: array<u32, ${STEP_STRIDE}>;

struct TraceResult {
  ok:  bool,
  s:   vec2f, // sensor hit
  a:   vec2f, // position where the ray last crossed the iris plane
  rho: f32,   // max normalised radius over all lens elements
  tau: f32,   // accumulated reflectance
}

fn loadSharedLens(li: u32) {
  if (li < 64u && li < u32(P.f.x) * 2u) {
    sLens[li] = lens[li];
  }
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
  let thinFilm = P.f.w > 0.5;
  let lambdaNm = 650.0 - 100.0 * f32(channel);

  for (var i = 1u; i <= stepCount; i++) {
    var packed = 0u;
    if (useShared) {
      packed = sSteps[i];
    } else {
      packed = steps[base + i];
    }
    let elemIdx = packed & 255u;
    let mode = packed >> 8u; // bit 0: reverse direction, bit 1: reflect (1) vs refract (0)

    let elemGeo = sLens[elemIdx * 2u];
    let elemIOR = sLens[elemIdx * 2u + 1u];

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
      let prevIOR = sLens[(elemIdx - 1u) * 2u + 1u];
      nBefore = prevIOR[channel];
      nBeforeG = prevIOR.y;
    }
    let nAfter = elemIOR[channel];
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
      if (thinFilm) {
        let nCoat = max(sqrt(nBeforeG * elemIOR.y), COAT_MIN_INDEX);
        let d1 = elemIOR.w / (4.0 * nCoat);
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
fn cheb(x: f32) -> array<f32, 6> {
  var t: array<f32, 6>;
  t[0] = 1.0;
  t[1] = x;
  for (var i = 2; i < 6; i++) {
    t[i] = 2.0 * x * t[i - 1] - t[i - 2];
  }
  return t;
}

// Outputs: [sensor x, sensor y, aperture x, aperture y, tau]  (tau is stored as log(tau))
fn evalZone(zoneIdx: u32, channel: u32, q: vec2f, deg: u32) -> array<f32, 5> {
  let tu = cheb(clamp(q.x, -1.0, 1.0));
  let tv = cheb(clamp(q.y, -1.0, 1.0));
  let dg = clamp(deg, 1u, 5u);
  let base = ((zoneIdx * 3u + channel) * 5u + (dg - 1u)) * FIT_STRIDE;

  var out: array<f32, 5>;
  var coefIdx = 0u;
  for (var D = 0u; D <= dg; D++) {
    for (var b = 0u; b <= D; b++) {
      let basis = tu[D - b] * tv[b];
      for (var o = 0u; o < 5u; o++) {
        out[o] += coefs[base + o * 21u + coefIdx] * basis;
      }
      coefIdx++;
    }
  }
  out[4] = exp(min(out[4], coefs[base + 105u]));
  return out;
}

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

// ---- Entry: Hullin 2011 grid vertices ---------------------------------------
// One thread per (ghost slot, channel, grid vertex). Two ways of integrating a finite sun:
//  * mode 0: the light direction is jittered per pass (P.f.y = sample index), one full
//    trace + raster per pass;
//  * mode 1 (single pass): the vertex is traced for the centre of the sun and for two
//    directions one sun radius away along orthogonal tangents. The differences are the
//    derivatives of every output with respect to the point on the sun disk; the rasterizer
//    then offsets the output rays by them.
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

  if (idx >= vertsPerGrid * numGhosts * 3u) {
    return;
  }

  let vIdx = idx % vertsPerGrid;
  let rem = idx / vertsPerGrid;
  let channel = rem % 3u;
  let ghostSlot = rem / 3u;
  let ghostIdx = ghostList[ghostSlot];

  let outBase = ((ghostSlot * 3u + channel) * vertsPerGrid + vIdx) * VERT_VEC4;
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

  let res = trace(ghostIdx, channel, origin, L, false);
  if (!res.ok) {
    return;
  }

  // A cell is split into two triangles, each of which carries half of the cell's pupil area
  let triPupilArea = 0.5 * (bb.y - bb.x) * (bb.w - bb.z) / f32(gridN * gridN);
  verts[outBase]      = vec4f(res.s, res.a);
  verts[outBase + 1u] = vec4f(res.rho, res.tau, 1.0, triPupilArea);

  if (singlePass) {
    let T1 = diskFrameT1(L);
    let T2 = cross(L, T1);
    let r1 = trace(ghostIdx, channel, origin, normalize(L + T1 * P.a.w), false);
    let r2 = trace(ghostIdx, channel, origin, normalize(L + T2 * P.a.w), false);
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

// ---- Scatter one triangle into the fixed-point buffer ---------------------------
// q: corners in pixels, ap: aperture coordinates, rho: normalised radius at the corners.
// energy is the total energy of the triangle (tau * pupil area * multiplier). Fragments are
// clipped by the interpolated rho and by the iris; triangles under one pixel are splatted at
// their centroid.
fn scatterTri(q0: vec2f, q1: vec2f, q2: vec2f, ap0: vec2f, ap1: vec2f, ap2: vec2f,
              rho0: f32, rho1: f32, rho2: f32, energy: f32, channel: u32) {
  let W = P.c.z;
  let H = P.c.w;
  let Wi = i32(W);
  let Hi = i32(H);

  let det = (q1.x - q0.x) * (q2.y - q0.y) - (q1.y - q0.y) * (q2.x - q0.x);
  let triArea = abs(det) * 0.5;

  let bbMin = min(q0, min(q1, q2));
  let bbMax = max(q0, max(q1, q2));

  if (bbMax.x < 0.0 || bbMax.y < 0.0 || bbMin.x >= W || bbMin.y >= H) {
    return;
  }
  if (bbMax.x - bbMin.x > 2.0 * W || bbMax.y - bbMin.y > 2.0 * H) {
    return;
  }

  // Sub-pixel triangle: splat all energy at the centroid
  if (triArea < 1.0) {
    let centroid = (q0 + q1 + q2) / 3.0;
    let ix = i32(floor(centroid.x));
    let iy = i32(floor(centroid.y));
    let rho = (rho0 + rho1 + rho2) / 3.0;
    let ap = (ap0 + ap1 + ap2) / 3.0;

    if (ix < 0 || iy < 0 || ix >= Wi || iy >= Hi || rho > 1.0 || !irisOK(ap)) {
      return;
    }
    splat(u32((iy * Wi + ix) * 3) + channel, u32(energy * 1.0e8 + 0.5));
    return;
  }

  let x0 = max(i32(floor(bbMin.x)), 0);
  let x1 = min(i32(ceil(bbMax.x)), Wi - 1);
  let y0 = max(i32(floor(bbMin.y)), 0);
  let y1 = min(i32(ceil(bbMax.y)), Hi - 1);
  let density = energy / triArea;
  let fixedDensity = density * 1.0e8;

  for (var y = y0; y <= y1; y++) {
    for (var x = x0; x <= x1; x++) {
      let p = vec2f(f32(x) + 0.5, f32(y) + 0.5);
      let w0 = ((q1.x - p.x) * (q2.y - p.y) - (q1.y - p.y) * (q2.x - p.x)) / det;
      let w1 = ((q2.x - p.x) * (q0.y - p.y) - (q2.y - p.y) * (q0.x - p.x)) / det;
      let w2 = 1.0 - w0 - w1;
      if (w0 < 0.0 || w1 < 0.0 || w2 < 0.0) {
        continue;
      }

      let ap  = w0 * ap0 + w1 * ap1 + w2 * ap2;
      let rho = w0 * rho0 + w1 * rho1 + w2 * rho2;
      if (rho > 1.0 || !irisOK(ap)) {
        continue;
      }
      splat(u32((y * Wi + x) * 3) + channel, u32(fixedDensity + 0.5));
    }
  }
}

// ---- Entry: software rasterizer for the Hullin grid --------------------------
@compute @workgroup_size(64)
fn rs(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let gridN = u32(P.b.y);
  let vertsPerSide = gridN + 1u;
  let vertsPerGrid = vertsPerSide * vertsPerSide;
  let numGhosts = u32(P.d.z);
  let idx = gid.y * nw.x * 64u + gid.x;

  if (idx >= gridN * gridN * 2u * numGhosts * 3u) {
    return;
  }

  let triIdx = idx % 2u;
  let r1 = idx / 2u;
  let cellIdx = r1 % (gridN * gridN);
  let r2 = r1 / (gridN * gridN);
  let channel = r2 % 3u;
  let ghostSlot = r2 / 3u;

  let ci = cellIdx % gridN;
  let cj = cellIdx / gridN;
  let ia = cj * vertsPerSide + ci;
  var ib = cj * vertsPerSide + ci + 1u;
  var ic = (cj + 1u) * vertsPerSide + ci + 1u;
  if (triIdx == 1u) {
    ib = ic;
    ic = (cj + 1u) * vertsPerSide + ci;
  }

  let base = (ghostSlot * 3u + channel) * vertsPerGrid;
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
    return;
  }

  let W = P.c.z;
  let H = P.c.w;
  let K = P.d.x;
  let q0 = vec2f(W * 0.5 - a0.x * K, H * 0.5 + a0.y * K);
  let q1 = vec2f(W * 0.5 - a1.x * K, H * 0.5 + a1.y * K);
  let q2 = vec2f(W * 0.5 - a2.x * K, H * 0.5 + a2.y * K);
  let energy = (b0.y + b1.y + b2.y) / 3.0 * b0.w * P.e.w;

  if (P.g.z < 0.5) {
    scatterTri(q0, q1, q2, a0.zw, a1.zw, a2.zw, b0.x, b1.x, b2.x, energy, channel);
    return;
  }

  // ---- Single-pass sun disk ---------------------------------------------------
  // For a point u on the sun disk (|u| <= 1) every output is linear in u:
  //   out(u) = out + d(out)/du * u.x + d(out)/dv * u.y
  // so the beam triangle is shifted by J u (in pixels) and its rho / aperture coordinates
  // change accordingly. The sun image of a ghost is the average over all u, which is
  // evaluated by sampling u:
  //  * small triangles: scatter nSun shifted copies (each carrying 1/nSun of the energy);
  //  * large triangles: gather per pixel. Pixels deep inside the triangle see the whole sun
  //    disk and take the full density with a single atomic add; only the rim is sampled.
  let nSun = max(1u, u32(P.g.w));
  let invN = 1.0 / f32(nSun);
  let seed = u32(P.d.y);
  let sa = verts[va + 2u];
  let sb = verts[vb + 2u];
  let sc = verts[vc + 2u];
  let fa = verts[va + 3u];
  let fb = verts[vb + 3u];
  let fc = verts[vc + 3u];
  let ga = verts[va + 4u];
  let gb = verts[vb + 4u];
  let gc = verts[vc + 4u];

  // pixel-space columns of J per vertex (sensor x is mirrored, y is flipped)
  let J1a = vec2f(-sa.x, sa.y) * K;
  let J1b = vec2f(-sb.x, sb.y) * K;
  let J1c = vec2f(-sc.x, sc.y) * K;
  let J2a = vec2f(-sa.z, sa.w) * K;
  let J2b = vec2f(-sb.z, sb.w) * K;
  let J2c = vec2f(-sc.z, sc.w) * K;

  let bbMin = min(q0, min(q1, q2));
  let bbMax = max(q0, max(q1, q2));
  let size = max(bbMax.x - bbMin.x, bbMax.y - bbMin.y);
  let c1 = (J1a + J1b + J1c) / 3.0;
  let c2 = (J2a + J2b + J2c) / 3.0;
  let reach = sqrt(dot(c1, c1) + dot(c2, c2));   // bound of |J u| for |u| <= 1
  let det = (q1.x - q0.x) * (q2.y - q0.y) - (q1.y - q0.y) * (q2.x - q0.x);
  let triArea = abs(det) * 0.5;

  if (bbMax.x + reach < 0.0 || bbMax.y + reach < 0.0 || bbMin.x - reach >= W || bbMin.y - reach >= H) {
    return;
  }

  if (size <= 3.0 * reach + 4.0 || triArea < 1.0) {
    // ---- scatter nSun shifted copies; per-triangle rotation decorrelates neighbours
    let rot = vec2f(rnd(idx * 2u + seed * 7919u + 1u), rnd(idx * 2u + seed * 7919u + 2u));
    for (var k = 0u; k < nSun; k++) {
      let xi = fract(r2Sequence(seed * nSun + k) + rot);
      let u = unitDisk(xi.x, xi.y);
      scatterTri(
        q0 + J1a * u.x + J2a * u.y, q1 + J1b * u.x + J2b * u.y, q2 + J1c * u.x + J2c * u.y,
        a0.zw + fa.xy * u.x + fa.zw * u.y, a1.zw + fb.xy * u.x + fb.zw * u.y, a2.zw + fc.xy * u.x + fc.zw * u.y,
        b0.x + ga.x * u.x + ga.y * u.y, b1.x + gb.x * u.x + gb.y * u.y, b2.x + gc.x * u.x + gc.y * u.y,
        energy * invN, channel);
    }
    return;
  }

  // ---- gather
  let Wi = i32(W);
  let Hi = i32(H);
  let density = energy / triArea;

  // gradients of the barycentric weights with respect to the pixel position
  let gw0 = vec2f(q1.y - q2.y, q2.x - q1.x) / det;
  let gw1 = vec2f(q2.y - q0.y, q0.x - q2.x) / det;
  let gw2 = -gw0 - gw1;
  // change of each weight for a sun offset u: w_i(p - J u) = w_i(p) - Wj_i . u
  let Wj0 = vec2f(dot(gw0, c1), dot(gw0, c2));
  let Wj1 = vec2f(dot(gw1, c1), dot(gw1, c2));
  let Wj2 = vec2f(dot(gw2, c1), dot(gw2, c2));
  // rho(p, u): rho at the shifted position plus the sun derivative of the vertices
  let gRho = b0.x * gw0 + b1.x * gw1 + b2.x * gw2;
  let dRho = vec2f(ga.x + gb.x + gc.x, ga.y + gb.y + gc.y) / 3.0;
  let rhoU = vec2f(dRho.x - dot(gRho, c1), dRho.y - dot(gRho, c2));
  // aperture(p, u), same construction
  let gApX = a0.z * gw0 + a1.z * gw1 + a2.z * gw2;
  let gApY = a0.w * gw0 + a1.w * gw1 + a2.w * gw2;
  let dAp1 = (fa.xy + fb.xy + fc.xy) / 3.0;
  let dAp2 = (fa.zw + fb.zw + fc.zw) / 3.0;
  let apUx = vec2f(dAp1.x - dot(gApX, c1), dAp2.x - dot(gApX, c2));
  let apUy = vec2f(dAp1.y - dot(gApY, c1), dAp2.y - dot(gApY, c2));

  // margins for "inside for every u"
  let mW = vec3f(length(Wj0), length(Wj1), length(Wj2));
  let mRho = length(rhoU);
  let mAp = sqrt(dot(apUx, apUx) + dot(apUy, apUy));
  let nb = P.c.y;
  let irisIn = select(P.c.x, P.c.x * cos(3.14159265 / nb), nb >= 3.0);

  let x0 = max(i32(floor(bbMin.x - reach)), 0);
  let x1 = min(i32(ceil(bbMax.x + reach)), Wi - 1);
  let y0 = max(i32(floor(bbMin.y - reach)), 0);
  let y1 = min(i32(ceil(bbMax.y + reach)), Hi - 1);

  for (var y = y0; y <= y1; y++) {
    for (var x = x0; x <= x1; x++) {
      let p = vec2f(f32(x) + 0.5, f32(y) + 0.5);
      let w0 = ((q1.x - p.x) * (q2.y - p.y) - (q1.y - p.y) * (q2.x - p.x)) / det;
      let w1 = ((q2.x - p.x) * (q0.y - p.y) - (q2.y - p.y) * (q0.x - p.x)) / det;
      let w2 = 1.0 - w0 - w1;
      let w = vec3f(w0, w1, w2);

      // certainly outside for every u
      if (any(w + mW < vec3f(0.0))) {
        continue;
      }

      let ap = w0 * a0.zw + w1 * a1.zw + w2 * a2.zw;
      let rho = w0 * b0.x + w1 * b1.x + w2 * b2.x;
      var coverage = 1.0;

      // certainly inside for every u?
      let inside = all(w - mW >= vec3f(0.0)) && rho + mRho <= 1.0 && length(ap) + mAp <= irisIn;
      if (!inside) {
        let pix = u32(y * Wi + x);
        let rot = vec2f(rnd(pix * 2654435u + seed * 31u + 3u), rnd(pix * 40503u + seed * 57u + 5u));
        var hits = 0.0;
        for (var k = 0u; k < nSun; k++) {
          let xi = fract(r2Sequence(seed * nSun + k) + rot);
          let u = unitDisk(xi.x, xi.y);
          let wu = w - vec3f(dot(Wj0, u), dot(Wj1, u), dot(Wj2, u));
          if (any(wu < vec3f(0.0))) {
            continue;
          }
          let rhoK = rho + dot(rhoU, u);
          let apK = ap + vec2f(dot(apUx, u), dot(apUy, u));
          if (rhoK > 1.0 || !irisOK(apK)) {
            continue;
          }
          hits += 1.0;
        }
        coverage = hits * invN;
      }
      if (coverage > 0.0) {
        splat(u32((y * Wi + x) * 3) + channel, u32(density * coverage * 1.0e8 + 0.5));
      }
    }
  }
}

// ---- Entry: quasi-Monte Carlo ray splatting (exact trace or polynomial) ------
// numSamples is a multiple of 64, so all threads of a workgroup share one
// (ghost, channel) pair and can share the ghost's step list in workgroup memory.
@compute @workgroup_size(64)
fn cs(@builtin(global_invocation_id) gid: vec3u,
      @builtin(num_workgroups) nw: vec3u,
      @builtin(workgroup_id) wid: vec3u,
      @builtin(local_invocation_index) li: u32) {
  let numSamples = u32(P.b.z);
  let numGhosts = u32(P.d.z);

  let wgFirst = (wid.y * nw.x + wid.x) * 64u;
  let wgSlot = min(wgFirst / numSamples / 3u, max(numGhosts, 1u) - 1u);
  let wgGhost = ghostList[wgSlot];
  loadSharedLens(li);
  sSteps[li] = steps[wgGhost * STEP_STRIDE + li];
  workgroupBarrier();

  let idx = gid.y * nw.x * 64u + gid.x;
  if (idx >= numSamples * numGhosts * 3u) {
    return;
  }

  let sampleIdx = idx % numSamples;
  let channel = (idx / numSamples) % 3u;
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
  if (dot(p, p) > P.b.w * P.b.w) {
    return;
  }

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

  splat(u32((iy * W + ix) * 3) + channel, u32(energy * 1.0e8 + 0.5));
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
  let cur = vec3f(f32(atomicLoad(&acc[idx * 3u])), f32(atomicLoad(&acc[idx * 3u + 1u])), f32(atomicLoad(&acc[idx * 3u + 2u]))) * 1.0e-8;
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
  let channel = r2 % 3u;
  let ghostSlot = r2 / 3u;

  let ci = cellIdx % gridN;
  let cj = cellIdx / gridN;
  let ia = cj * vertsPerSide + ci;
  var ib = cj * vertsPerSide + ci + 1u;
  var ic = (cj + 1u) * vertsPerSide + ci + 1u;
  if (triIdx == 1u) {
    ib = ic;
    ic = (cj + 1u) * vertsPerSide + ci;
  }

  let base = (ghostSlot * 3u + channel) * vertsPerGrid;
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
  let triArea = abs(det) * 0.5;
  if (triArea < 1.0e-6) {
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
  let centroid = (q0 + q1 + q2) / 3.0;
  var scale = 1.0;
  if (triArea < 1.0) {
    scale = min(inverseSqrt(triArea), 1000.0);
  }

  var qs = array<vec2f, 3>(q0, q1, q2);
  var aps = array<vec2f, 3>(a0.zw, a1.zw, a2.zw);
  var rhos = array<f32, 3>(b0.x, b1.x, b2.x);
  var taus = array<f32, 3>(b0.y, b1.y, b2.y);

  let qv = centroid + (qs[corner] - centroid) * scale;
  out.pos = vec4f(qv.x / W * 2.0 - 1.0, 1.0 - qv.y / H * 2.0, 0.5, 1.0);
  out.ap = aps[corner];
  out.rho = rhos[corner];
  out.tau = taus[corner];
  out.gain = b0.w / (triArea * scale * scale) * P.e.w * 1.0e8;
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
  splat((iy * Wi + ix) * 3u + in.chan, u32(in.tau * in.gain + 0.5));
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

fn fetchA(x: i32, y: i32) -> vec3f {
  let w = i32(U[4].x);
  let h = i32(U[4].y);
  if (x < 0 || y < 0 || x >= w || y >= h) {
    return vec3f(0.0);
  }
  return A[u32(y * w + x)].xyz;
}

fn fetchB(x: i32, y: i32) -> vec3f {
  let w = i32(U[4].x);
  let h = i32(U[4].y);
  if (x < 0 || y < 0 || x >= w || y >= h) {
    return vec3f(0.0);
  }
  return B[u32(y * w + x)].xyz;
}

// Sky is black; only the sun disk is drawn
fn scene(dir: vec3f) -> vec3f {
  var col = vec3f(0.0);
  if (dir.y >= 0.0 && dot(dir, U[3].xyz) > U[3].w) {
    col = vec3f(60.0, 55.0, 45.0);
  }
  return col;
}

@fragment
fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let k = U[4].z;
  let focal = U[4].w;
  let xm =  (pos.x - U[4].x * 0.5) / k;
  let ym = -(pos.y - U[4].y * 0.5) / k;
  let dir = normalize(U[0].xyz * (xm / focal) + U[1].xyz * (ym / focal) + U[2].xyz);

  // Optional inverse-distance-squared blur ("denoise")
  let x = i32(pos.x);
  let y = i32(pos.y);
  let radius = i32(U[5].z);

  var a = vec3f(0.0);
  var b = vec3f(0.0);
  var weightSum = 0.0;
  for (var j = -radius; j <= radius; j++) {
    for (var i = -radius; i <= radius; i++) {
      let w = 1.0 / (1.0 + f32(i * i + j * j));
      a += w * fetchA(x + i, y + j);
      b += w * fetchB(x + i, y + j);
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