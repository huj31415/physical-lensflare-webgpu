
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
@group(0) @binding(3) var<storage, read> ghostList: array<u32>;

struct HwVertex {
  @builtin(position) pos: vec4f,
  @location(0) ap: vec2f,
  @location(1) rho: f32,
  @location(2) tau: f32,
  @location(3) @interpolate(flat) gain: f32,
  @location(4) @interpolate(flat) colour: vec3f,
}

// One vertex invocation per triangle corner: vertex_index -> (entry of the ghost list, cell, triangle, corner)
@vertex
fn hwVs(@builtin(vertex_index) vi: u32) -> HwVertex {
  var out: HwVertex;
  out.pos = vec4f(2.0, 2.0, 0.5, 1.0); // outside clip space = culled
  out.ap = vec2f(0.0);
  out.rho = 2.0;
  out.tau = 0.0;
  out.gain = 0.0;
  out.colour = vec3f(0.0);

  let gridN = u32(P.b.y);
  let vertsPerSide = gridN + 1u;
  let vertsPerGrid = vertsPerSide * vertsPerSide;

  let corner = vi % 3u;
  let triId = vi / 3u;
  let triIdx = triId % 2u;
  let r1 = triId / 2u;
  let cellIdx = r1 % (gridN * gridN);
  let r2 = r1 / (gridN * gridN);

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
  out.colour = unpackColour(ghostList[u32(P.d.z) * 2u + r2]);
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
  splatColour(iy * Wi + ix, in.colour, in.tau * in.gain);
  return vec4f(0.0);
}
`;

// ---------------------------------------------------------------------------
// Display pass
//   U[0].xyz right, U[1].xyz up, U[2].xyz forward
//   U[3]: xyz sun direction, w sun disk cosine threshold
//   U[4]: x width, y height, z pixel scale, w focal length
//   U[5]: x exposure, y view (0 selected, 1 reference, 2 diff), z blur radius, w background scene (0 black, 1 sky and ground)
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

// U[5].w: background scene (1 = procedural sky + sun + fogged checkerboard ground, 0 = black sky with only the sun disk)
fn scene(dir: vec3f) -> vec3f {
  let sunDir = U[3].xyz;
  let cosSun = dot(dir, sunDir);
  var col = vec3f(0.0);
  let full = U[5].w > 0.5;

  if (dir.y >= 0.0) {
    if (full) {
      // Sky gradient + solar glow
      col = mix(vec3f(0.62, 0.74, 0.95), vec3f(0.14, 0.30, 0.68), sqrt(dir.y)) + vec3f(1.0, 0.8, 0.5) * pow(max(cosSun, 0.0), 64.0) * 0.3;
    }
    if (cosSun > U[3].w) {
      col = vec3f(60.0, 55.0, 45.0);
    }
  } else if (full) {
    // Intersect ground plane at y = 0
    let t = -U[6].y / dir.y;
    let hitXZ = U[6].xz + dir.xz * t;
    let checker = f32((i32(floor(hitXZ.x)) + i32(floor(hitXZ.y))) & 1);
    col = mix(vec3f(0.22, 0.25, 0.19), vec3f(0.36, 0.40, 0.30), checker);
    col = mix(vec3f(0.70, 0.78, 0.90), col, exp(-t * 0.02)); // Distance fog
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