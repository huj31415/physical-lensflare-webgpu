// ===========================================================================
// exportRaster.js — GLSL 4.30 compute port of the sparse-grid gather rasterizer (shaders.js:
// gv, nodeBuild, primBuild, binScan, binFill, gather) for shader packs, plus the
// pass stubs, a shaders.properties snippet and a store-only zip writer for the bundle.
// The passes read the exported data texture (exportFit.js) instead of the lab's buffers.
// ===========================================================================

const flareLevelSize = (N, l) => (N + (1 << l) - 1) >> l;
function flareNumLevels(N) {
  let l = 0;
  while (flareLevelSize(N, l) > 1) l++;
  return l;
}
function flareNodesPerGrid(N) {
  let o = 0;
  for (let k = 1; k <= flareNumLevels(N); k++) o += flareLevelSize(N, k) ** 2;
  return o;
}
// workgroups (x, y) for a 1D index of `threads` threads in groups of 64 (the lab's layout)
function flareWg64(threads) {
  const n = Math.max(1, Math.ceil(threads / 64));
  const gx = Math.min(n, 65535);
  return [gx, Math.ceil(n / gx)];
}

// ---- What a lens needs at most ---------------------------------------------------------------
const FLARE_MAX_BUFFER = 2 ** 27;   // bytes; the largest storage block every OpenGL 4.3 driver has to support
const FLARE_TRI_VEC4 = 10;          // vec4 per primitive record (TRI_VEC4 of the shader)
// The view the buffers are sized for: Minecraft's widest field of view setting (vertical, degrees) at 1080p. A wide view and
// a small screen make the ghosts brighter, so more of them pass the brightness cutoff. (Sizing for 70 degrees saves up to a
// third, but at 90 the faint ghosts that then have to be skipped add up to 15 display levels.)
const FLARE_SIZE_VIEW = { width: Math.round(1080 * EXPORT_ASPECT), height: 1080, fov: 110 };

const flareSunMode = s => (s.sunScale > 0 ? s.sunMode | 0 : 0);

// For every zone, the most triangles per colour channel that its ghost has between this zone and the next (0: the zone is
// not valid): those with a corner inside the outline. A splat stands for at least one of them, so this bounds the
// primitives for every sun size.
function flareZoneTriangles(M, s) {
  const N = s.grid | 0, n1 = N + 1, NZ = M.NUM_ZONES, out = new Float32Array(M.NUM_GHOSTS * NZ);
  const all = flareSunMode(s) === 1;   // offset evaluations: the sun can also move a triangle into the outline
  const outline = zone => {
    const rho = new Float32Array(n1 * n1);
    for (let j = 0; j <= N; j++) for (let i = 0; i <= N; i++) rho[j * n1 + i] = maskAtCPU(M, zone, 2 * i / N - 1, 2 * j / N - 1);
    return rho;
  };
  const valid = zone => M.zones[zone * 8 + 4] >= 0.5;
  const inside = new Uint8Array(n1 * n1);
  for (let g = 0; g < M.NUM_GHOSTS; g++) {
    let next = null;
    for (let m = NZ - 1; m >= 0; m--) {
      const zone = g * NZ + m, cur = valid(zone) ? (all ? [] : outline(zone)) : null;
      if (cur) out[zone] = 1;
      if (cur && next) {
        let most = all ? 2 * N * N : 1;
        for (let k = 0; k <= 8 && !all; k++) {   // the outline is blended between the zones
          for (let v = 0; v < inside.length; v++) inside[v] = cur[v] + (next[v] - cur[v]) * k / 8 <= 1.02 ? 1 : 0;
          let count = 0;
          for (let j = 0; j < N; j++) {
            for (let i = 0; i < N; i++) {
              const v = j * n1 + i;
              count += inside[v] || inside[v + n1 + 1] ? 2 : inside[v + 1] + inside[v + n1];
            }
          }
          most = Math.max(most, count);
        }
        out[zone] = Math.ceil(most / 8) * 8;   // (exact in f16 too)
      }
      next = cur;
    }
  }
  return out;
}

// The most ghosts, images (a grid per ghost and wave) and triangles of any light angle, with the exported brightness cutoff
// and intensity. extra: with the extra wavelengths of dispersive ghosts (waves.js)
function flareNeeds(M, s, zoneTris, extra) {
  const waveOpts = { max: extra ? s.waveMax : 3, limit: s.waveGap, sunScale: s.sunScale, exposure: s.exposure };
  const pxPerMm = FLARE_SIZE_VIEW.height / 2 / Math.tan(FLARE_SIZE_VIEW.fov * Math.PI / 360) / M.FOCAL_LENGTH;
  const sensorR = 0.5 * Math.hypot(FLARE_SIZE_VIEW.width, FLARE_SIZE_VIEW.height) / pxPerMm;
  const minScore = s.visLevel > 0 ? -Math.log(1 - s.visLevel) / s.exposure * pxPerMm * pxPerMm : 0;
  const NZ = M.NUM_ZONES, Z = M.zones, events = [];
  for (let g = 0; g < M.NUM_GHOSTS; g++) {
    const nw = ghostWaves(M, g, waveOpts);
    for (let m = 0; m < NZ - 1; m++) {   // the conditions of ghostVisible() in the cull pass
      const z = g * NZ + m, a = z * 8, b = a + 8;
      if (!zoneTris[z] || !zoneTris[z + 1] || Z[b + 7] <= Z[a + 7]) continue;
      if (0.9 * Math.min(Z[a + 5], Z[b + 5]) - 1 > sensorR || Math.max(Z[a + 6], Z[b + 6]) < minScore) continue;
      const tris = zoneTris[z] * nw;
      events.push([Z[a + 7], 1, nw, tris], [Z[b + 7], -1, -nw, -tris]);
    }
  }
  events.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let ghosts = 0, most = 1, grids = 0, tris = 0, slots = M.NCH, prims = 8 * M.NCH;
  for (const [, dg, dw, dt] of events) {
    ghosts += dg;
    grids += dw;
    tris += dt;
    most = Math.max(most, ghosts);
    slots = Math.max(slots, grids);
    prims = Math.max(prims, tris);
  }
  const vertBytes = ((s.grid | 0) + 1) ** 2 * VERT_VEC4 * 16;
  return {
    ghosts: most,
    slots: Math.min(slots, Math.floor(FLARE_MAX_BUFFER / vertBytes)),
    prims: Math.min(prims, Math.floor(FLARE_MAX_BUFFER / (FLARE_TRI_VEC4 * 16))),
  };
}

// s: { grid, sunMode, sunScale, irisOpen, blades, bladeRound, exposure, visLevel, maxWidth, maxHeight, resDiv, upsample }
// needs: flareNeeds() of the lens; maxSlots: the most images at once of any lens in the pack (the layout of FLARE_SSBO_CTL,
// and so the indirect.<pass> lines, are the same for all of them)
function flareRasterConfig(M, s, needs, maxSlots = needs.slots) {
  const N = s.grid | 0, G = needs.slots;
  const sunMode = flareSunMode(s);
  const sun = sunMode > 0;
  const maxW = s.maxWidth || 3840, maxH = s.maxHeight || 2160;
  // the flare image has 1/div of the screen resolution (the lab's ghost buffer); the game upsamples it
  const div = Math.max(1, s.resDiv | 0 || 1), upsample = s.upsample ?? 4;
  const gW = Math.ceil(maxW / div), gH = Math.ceil(maxH / div);
  const maxTiles = Math.ceil(gW / GATHER_TILE) * Math.ceil(gH / GATHER_TILE);
  const numTris = G * N * N * 2;
  const primCap = needs.prims;
  const tileListCap = 1 << 22;
  // work items of the gather: every tile has one (the image is written everywhere), a long list one per GATHER_CHUNK
  const itemCap = maxTiles + Math.ceil(tileListCap / GATHER_CHUNK);
  const partCap = 2048;   // chunks of split tiles whose partial sums can be stored; tiles beyond that are not split
  const ctlList = 1, ctlColour = ctlList + maxSlots, ctlGain = ctlColour + maxSlots, ctlArgs = 4 * Math.ceil((1 + 3 * maxSlots) / 4), ctlTC = ctlArgs + 8, ctlTO = ctlTC + 2 * maxTiles + 1;
  const ctlPart = ctlTO + maxTiles + 1, ctlItems = ctlPart + maxTiles, ctlMerge = ctlItems + itemCap;
  const ctlSize = ctlMerge + maxTiles;
  const buffers = [
    ['FLARE_SSBO_CTL', 'image count, list of images (ghost and wavelength), their colours and brightness factors, indirect dispatch sizes, tile counters, tile offsets, gather work items (uint)', ctlSize * 4],
    ['FLARE_SSBO_VERTS', 'grid vertices (5 vec4 each)', G * (N + 1) ** 2 * VERT_VEC4 * 16],
    ['FLARE_SSBO_NODES', 'sun-blur energy pyramid (2 vec4 per node)', sun ? G * flareNodesPerGrid(N) * 32 : 16],
    ['FLARE_SSBO_PRIMS', `primitive records (${FLARE_TRI_VEC4} vec4 each)`, primCap * FLARE_TRI_VEC4 * 16],
    ['FLARE_SSBO_TILES', 'primitive ids per tile (uint)', tileListCap * 4],
    ['FLARE_SSBO_PARTS', 'partial sums of the tiles that several workgroups gather (256 vec4 per chunk)', partCap * GATHER_TILE * GATHER_TILE * 16],
  ];
  const passes = [
    ['cull', 'FLARE_PASS_CULL', [1, 1], 'pick the visible ghosts and their wavelengths, clear the tile counters'],
    ['vertices', 'FLARE_PASS_GV', flareWg64(G * (N + 1) ** 2), 'grid vertices: polynomial fit, or traced with FLARE_TRACED'],
  ];
  if (sun) {
    passes.push(['pyramid', 'FLARE_PASS_PYRAMID', [G, 1], 'sun-blur energy pyramid (one workgroup per grid), then which cells are drawn as triangles']);
  }
  passes.push(
    ['primitives', 'FLARE_PASS_PRIMS', flareWg64(numTris), 'triangle / splat records, primitives per tile'],
    ['bin scan', 'FLARE_PASS_BINSCAN', [1, 1], 'prefix sum of the tile counts'],
    ['bin fill', 'FLARE_PASS_BINFILL', flareWg64(primCap), 'tile lists'],
    // indirect: [byte offset of the dispatch size in FLARE_SSBO_CTL]
    ['gather', 'FLARE_PASS_GATHER', null, `one workgroup per 16 x 16 tile, several where the list is long, writes the flare image${div > 1 ? ` (1/${div} resolution)` : ''}`, ctlArgs * 4],
    ['merge', 'FLARE_PASS_MERGE', null, 'adds up the tiles that several workgroups gathered', (ctlArgs + 4) * 4],
  );
  return { N, slots: G, ghosts: needs.ghosts, sunMode, sun, traced: !!s.traced, maxW, maxH, div, upsample, maxTiles, numTris, primCap, tileListCap, itemCap, partCap, ctlList, ctlColour, ctlGain, ctlArgs, ctlTC, ctlTO, ctlPart, ctlItems, ctlMerge, buffers, passes, s };
}

// #if ... #elif ... #endif over the variants (see buildFlarePack): text(cfg, variant) of each, lines with their line ends
const flareIfs = (variants, text) => `${variants.map((v, i) => `#${i ? 'elif' : 'if'} ${v.cond}\n${text(v.cfg, v)}`).join('')}#endif`;

function flareRasterGlsl(variants) {
  const cfg = variants[0].cfg;
  return `// ===========================================================================
// Lens flare: sparse-grid gather rasterizer (GLSL 4.30 compute), ported from the Lens flare
// ghost lab. Include from the pass stubs, which define one FLARE_PASS_* each. Needs
// flare_data.glsl and its data texture.
//
// Every frame, in order (a memory barrier between passes):
//   cull -> vertices -> [pyramid: sun blur only] -> primitives (with tile
//   counts) -> bin scan -> bin fill -> gather -> merge
// gather and merge are indirect dispatches (indirect.<pass> in shaders.properties): bin scan writes their sizes.
// They write every pixel of FLARE_IMAGE (rgba16f, screen size / FLARE_RES_DIV, rounded up): the
// flare in linear units per screen pixel, already multiplied by FLARE_INTENSITY and the horizon
// fade. Read it with flareUpsample() (flare_upsample.glsl) when FLARE_RES_DIV > 1. The lab displays
// 1 - exp(-(scene + flare)); add it to your HDR colour before tonemapping.
//
// Settings: settings.glsl. Lens data: flare_data.glsl (LENS_ID picks the lens). Grid ${cfg.N} x ${cfg.N}, sun blur mode ${cfg.sunMode}.
// ===========================================================================
#ifndef FLARE_RASTER_GLSL
#define FLARE_RASTER_GLSL

// ---- Fixed by the export (dispatch sizes and buffer sizes depend on them: export again to change)
#define FLARE_GRID ${cfg.N}u              // grid cells per side
#define FLARE_SUN_MODE ${cfg.sunMode}           // 0 = point sun, 1 = blur from offset evaluations, 2 = fitted blur
#define FLARE_RES_DIV ${cfg.div}             // flare image resolution: screen size / this (1 = full)
#define FLARE_MAX_WIDTH ${cfg.maxW}u        // largest supported screen; above it the flare is skipped
#define FLARE_MAX_HEIGHT ${cfg.maxH}u
#define FLARE_MAX_TILES ${cfg.maxTiles}u
#define FLARE_TILE_LIST_CAP ${cfg.tileListCap}u
#define FLARE_CTL_LIST ${cfg.ctlList}u       // images: ghost | wave << 16
#define FLARE_CTL_COLOUR ${cfg.ctlColour}u    // per image: colour (24 bits)
#define FLARE_CTL_GAIN ${cfg.ctlGain}u      // per image: factor on the brightness of its vertices (float bits)
#define FLARE_CTL_ARGS ${cfg.ctlArgs}u        // workgroups of the gather (3 uints, 1 unused) and of the merge (3)
#define FLARE_CTL_TC ${cfg.ctlTC}u
#define FLARE_CTL_TO ${cfg.ctlTO}u
#define FLARE_CTL_PART ${cfg.ctlPart}u      // per tile: first slot of its partial sums (FLARE_NONE: not split)
#define FLARE_CTL_ITEMS ${cfg.ctlItems}u     // gather work items: tile | chunk << 16
#define FLARE_CTL_MERGE ${cfg.ctlMerge}u     // merge work items: the split tiles
#define FLARE_ITEM_CAP ${cfg.itemCap}u
#define FLARE_PART_CAP ${cfg.partCap}u

#include "/lib/flare/flare_data.glsl"   // (includes settings.glsl)

// The most images (a ghost at one wavelength) drawn at once and the most primitives: what the lens needs at ${FLARE_SIZE_VIEW.fov} degrees field of view and ${FLARE_SIZE_VIEW.height}p with the
// exported FLARE_INTENSITY and FLARE_VIS_LEVEL. When more is visible, the cull pass
// gives up extra wavelengths, then raises the cutoff until it fits.
${flareIfs(variants, c => `#define FLARE_MAX_SLOTS ${c.slots}u
#define FLARE_PRIM_CAP ${c.primCap}u
`)}

#define FLARE_IRIS_RADIUS (FLARE_IRIS_OPEN * FLARE_IRIS_MAX_RADIUS)   // mm

#if FLARE_TRACED && FLARE_TEXTURE_F16
#error "FLARE_TRACED needs the f32 data texture (lens positions and indices lose too much precision in f16)"
#endif

layout(std430, binding = FLARE_SSBO_CTL) buffer FlareCtlBuffer { uint ctl[]; };
layout(std430, binding = FLARE_SSBO_VERTS) buffer FlareVertBuffer { vec4 verts[]; };
#ifdef FLARE_PASS_PYRAMID
#define FLARE_COHERENT coherent   // the pyramid pass reads nodes written by other threads of its workgroup
#else
#define FLARE_COHERENT
#endif
layout(std430, binding = FLARE_SSBO_NODES) FLARE_COHERENT buffer FlareNodeBuffer { vec4 nodes[]; };
layout(std430, binding = FLARE_SSBO_PRIMS) buffer FlarePrimBuffer { vec4 prims[]; };
layout(std430, binding = FLARE_SSBO_TILES) buffer FlareTileBuffer { uint tileList[]; };
layout(std430, binding = FLARE_SSBO_PARTS) buffer FlarePartBuffer { vec4 parts[]; };

uniform vec3 sunPosition;        // view space
uniform vec3 upPosition;         // view space
uniform mat4 gbufferProjection;
uniform float viewWidth;
uniform float viewHeight;

#define WG_BARRIER memoryBarrierShared(); barrier();

const uint TILE = 16u;
const uint GATHER_BATCH = 64u;
// Primitives per gather workgroup (a multiple of GATHER_BATCH). Small ghosts pile up thousands of primitives in a
// few tiles; a single workgroup would work through such a list alone while the rest of the GPU waits.
const uint GATHER_CHUNK = ${GATHER_CHUNK}u;
const uint FLARE_NONE = 0xFFFFFFFFu;
const uint TRI_VEC4 = ${FLARE_TRI_VEC4}u;
const uint VERT_VEC4 = ${VERT_VEC4}u;
const float SLIVER_T = 0.5;      // a triangle is a sliver when its blur reaches past this x its height (smaller: more triangles blurred as a whole)
const float MAX_SMOOTH_SHIFT = 1.5; // the smooth density changes the energy of a triangle by this factor at most, see buildTri
const float LATTICE_MAX_PEAK = 0.004; // brightest blurred triangle that the gather pass evaluates on a lattice, see buildTri, originally 0.002
const float MIN_THICKNESS = 1.0; // slivers are given this height (pixels), see buildTri
// Splat a cell / pyramid node when its radius is at most this x its blur radius. Larger is a little faster, but moves
// light by up to that radius: at 1 the bright rim of a ghost breaks up into coloured beads that turn with the sun
const float SUN_LOD_K = 0.25;
const float SPLAT_RIM = ${glslFloat(SPLAT_RIM)};    // splat soft-rim width, in point spacings
const bool SUN = FLARE_SUN_MODE > 0;

// ---- Per-frame parameters, derived from the game's uniforms
vec3 fL;          // light direction, lens space
float fSunR;      // sun angular radius (rad)
float fW, fH;     // flare image size (pixels)
float fK;         // sensor mm -> flare image pixels, from the game's field of view
float fFade;      // horizon fade
float fEnergy;    // energy multiplier (includes the flare pixel -> screen pixel scale)

void flareSetup() {
  vec3 sv = normalize(sunPosition);
  fL = -sv;   // lens space: x, y mirrored, z towards the sensor
  fSunR = FLARE_SUN_ANGULAR_RADIUS * FLARE_SUN_SCALE;
  // the flare image has FLARE_RES_DIV x FLARE_RES_DIV screen pixels per pixel
  fW = ceil(viewWidth / float(FLARE_RES_DIV));
  fH = ceil(viewHeight / float(FLARE_RES_DIV));
  // same angular scale as the game's projection, so the ghosts line up with the sun
  fK = gbufferProjection[0][0] * viewWidth * 0.5 / FLARE_FOCAL_LENGTH / float(FLARE_RES_DIV);
  fFade = smoothstep(-0.03, 0.03, dot(sv, normalize(upPosition)));
  // flux per flare pixel -> per screen pixel
  fEnergy = fFade * FLARE_INTENSITY / float(FLARE_RES_DIV * FLARE_RES_DIV);
}

uvec2 numTiles() {
  return uvec2((uint(fW) + TILE - 1u) / TILE, (uint(fH) + TILE - 1u) / TILE);
}

bool screenOK() {
  uvec2 nt = numTiles();
  return nt.x * nt.y <= FLARE_MAX_TILES;
}

uint flatIndex() {
  return gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 64u + gl_GlobalInvocationID.x;
}

bool irisOK(vec2 a) {
  return flareIrisOK(a, FLARE_IRIS_RADIUS);
}

// Distance to the iris edge in aperture units (positive inside) and its gradient
vec3 irisSdf(vec2 a) {
  return flareIrisSdf(a, FLARE_IRIS_RADIUS);
}

// First tangent of the frame used to offset a unit direction inside a cone; the second is cross(L, T1)
vec3 diskFrameT1(vec3 L) {
  vec3 upRef = abs(L.y) > 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
  return normalize(cross(L, upRef));
}

vec2 toPixel(vec2 s) {
  return vec2(fW * 0.5 - s.x * fK, fH * 0.5 + s.y * fK);
}

// ---- Polynomial vertex -------------------------------------------------------------------
struct TraceResult {
  bool ok;
  vec2 s;      // sensor hit (mm)
  vec2 a;      // iris plane crossing (mm)
  float rho;   // <= 1 when the ray passes every element
  float tau;   // transmitted fraction
};

TraceResult polyTrace(uint ghostIdx, uint wave, vec2 origin, vec3 L) {
  TraceResult res = TraceResult(false, vec2(0.0), vec2(0.0), 0.0, 0.0);
  FlareZone zi = flareLookup(int(ghostIdx), L);
  if (!zi.ok) {
    return res;
  }
  vec2 p = flareRot(origin, zi.cosPhi, -zi.sinPhi);
  vec4 bb = zi.box;
  vec2 qn = vec2((2.0 * p.x - bb.x - bb.y) / (bb.y - bb.x), (2.0 * p.y - bb.z - bb.w) / (bb.w - bb.z));
  flarePolyWave(zi, int(wave), qn, res.s, res.a, res.tau, res.rho);
  res.ok = true;
  return res;
}

// ---- Sun-blur energy pyramid ---------------------------------------------------------------
struct Node {
  vec2 c;
  float e;
  float r;
  vec4 J;
};

Node zeroNode() {
  return Node(vec2(0.0), 0.0, 0.0, vec4(0.0));
}

uint levelSize(uint N, uint l) {
  return (N + (1u << l) - 1u) >> l;
}

uint numLevels(uint N) {
  uint l = 0u;
  while (levelSize(N, l) > 1u) {
    l++;
  }
  return l;
}

// nodes of levels >= 1 before level l
uint levelOffset(uint N, uint l) {
  uint o = 0u;
  for (uint k = 1u; k < l; k++) {
    uint n = levelSize(N, k);
    o += n * n;
  }
  return o;
}

uint nodesPerGrid(uint N) {
  return levelOffset(N, numLevels(N) + 1u);
}

// smallest semi-axis of the ellipse {J u, |u| <= 1}
float minAxis(vec4 J) {
  float a = dot(J.xy, J.xy) + dot(J.zw, J.zw);
  float d = J.x * J.w - J.y * J.z;
  return sqrt(max(0.5 * (a - sqrt(max(a * a - 4.0 * d * d, 0.0))), 0.0));
}

Node leafNode(uint base, uint vps, uint ci, uint cj) {
  Node nd = zeroNode();
  uint i0 = base + cj * vps + ci;
  uint idx[4] = uint[4](i0, i0 + 1u, i0 + vps + 1u, i0 + vps);
  vec2 q[4];
  float w[4];
  bool ok[4];
  float area = 0.0;
  vec4 ds = vec4(0.0);
  float nds = 0.0;
  for (uint k = 0u; k < 4u; k++) {
    uint o = idx[k] * VERT_VEC4;
    vec4 v1 = verts[o + 1u];
    ok[k] = v1.z > 0.5;
    q[k] = vec2(0.0);
    w[k] = 0.0;
    if (ok[k]) {
      vec4 v0 = verts[o];
      q[k] = toPixel(v0.xy);
      w[k] = (v1.x <= 1.0 && irisOK(v0.zw)) ? max(v1.y, 0.0) : 0.0;
      area = v1.w;
      ds += verts[o + 2u];
      nds += 1.0;
    }
  }
  vec2 ce = vec2(0.0);
  vec2 lo = vec2(1.0e9);
  vec2 hi = vec2(-1.0e9);
  for (uint tri = 0u; tri < 2u; tri++) {
    uint ib = 1u + tri;
    uint ic = 2u + tri;
    if (!(ok[0] && ok[ib] && ok[ic])) {
      continue;
    }
    float ws = w[0] + w[ib] + w[ic];
    float et = area * fEnergy * ws / 3.0;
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
    nd.J = vec4(-ds.x, ds.y, -ds.z, ds.w) * fK;
  }
  return nd;
}

Node loadNode(uint k) {
  vec4 a = nodes[k * 2u];
  return Node(a.xy, a.z, a.w, nodes[k * 2u + 1u]);
}

// ---- Primitive records (TRI_VEC4 vec4, pixel space; a plane is (d/dx, d/dy, value at 0)) -----
//   area triangles (mode 0)
//     r0: bounding box (incl. sun reach)   r1: w0 plane, w1.dx      r2: w1.dy, w1.c, colour, mode
//     r3: rho plane, density scale         r4: tau plane, unclipped (without sun blur)
//     r5: plane of the distance to the iris edge, clip free (for every sun offset)
//     (sun) r6: m0, m1, m2, blur minor semi-axis (boundary triangles)   r7: Wj0, Wj1
//           r8: d(rho)/du, d(iris distance)/du   r9: tau at the corners, -
//   point splats (mode 1)
//     r0: bounding box   r1: centroid, energy, ellipse area (0 = tent filter)
//     r2: rim width (pixels), -, colour, mode   r3: rho, ap, soft edge width (u units)
//     r4: J^-1 (rows)    r8: d(rho)/du, d(ap.x)/du   r9: d(ap.y)/du, -, -
struct Tri {
  bool ok;
  vec4 r[10];
};

Tri makeTri() {
  Tri t;
  t.ok = false;
  for (int k = 0; k < 10; k++) {
    t.r[k] = vec4(0.0);
  }
  return t;
}

// plane through three values at the triangle corners, from the barycentric planes
vec3 attrPlane(vec3 v, vec3 e0, vec3 e1) {
  vec3 e2 = vec3(-e0.x - e1.x, -e0.y - e1.y, 1.0 - e0.z - e1.z);
  return v.x * e0 + v.y * e1 + v.z * e2;
}

// Soft rim of a splat: 1 inside, 0 outside, a smooth step of width ew (in |u|) across the edge
float rimProfile(float d, float ew) {
  float t = clamp((1.0 - d) / ew + 0.5, 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

// Ellipse c + J u (|u| <= 1, J columns c1, c2 in pixels) as a point-splat record
bool pointRecord(inout Tri t, vec2 c, float energy, vec2 c1, vec2 c2, float spacing) {
  float detJ = c1.x * c2.y - c1.y * c2.x;
  float ell = 3.14159265 * abs(detJ);
  vec2 ext = vec2(1.0);
  float ew = 1.0;
  if (SUN && ell >= 1.0) {
    t.r[4] = vec4(c2.y, -c2.x, -c1.y, c1.x) / detJ;
    ew = min(SPLAT_RIM * max(spacing, 1.0) / max(minAxis(vec4(c1, c2)), 1.0e-3), 2.0);
    ext = vec2(length(vec2(c1.x, c2.x)), length(vec2(c1.y, c2.y))) * (1.0 + 0.5 * ew);
  } else {
    ell = 0.0;
  }
  // the soft rim integrates to more than the disk: normalise so the splat carries its energy
  float ra = 1.0 - 0.5 * ew;
  float rb = 1.0 + 0.5 * ew;
  float r0 = max(ra, 0.0);
  float rimArea = r0 * r0;
  float dr = (rb - r0) / 16.0;
  for (uint k = 0u; k < 16u; k++) {
    float r = r0 + (float(k) + 0.5) * dr;
    rimArea += rimProfile(r, ew) * 2.0 * r * dr;
  }
  t.r[1] = vec4(c, energy / (ell > 0.0 ? rimArea : 1.0), ell);
  t.r[2] = vec4(ell > 0.0 ? ew * minAxis(vec4(c1, c2)) : 0.0, 0.0, t.r[2].z, 1.0);
  t.r[3].w = ew;
  vec2 lo = c - ext;
  vec2 hi = c + ext;
  t.r[0] = vec4(lo, hi);
  return !(hi.x < 0.0 || hi.y < 0.0 || lo.x >= fW || lo.y >= fH);
}

// Point-splat record for a pyramid node (its clipping is already in the energy)
bool nodeRecord(inout Tri t, Node nd, uint colour) {
  t.r[2].z = float(colour);
  t.r[3] = vec4(-1.0e9, 0.0, 0.0, 0.0);
  return pointRecord(t, nd.c, nd.e, nd.J.xy, nd.J.zw, 2.0 * nd.r);
}

// mean area, relative to the triangle, of a triangle whose blurred edges are shifted by a sun offset
float wedgeGain(float G) {
  if (G <= 1.0) {
    return 1.0 + 0.25 * G * G;
  }
  float c = 1.0 / G;
  float s = sqrt(max(1.0 - c * c, 0.0));
  float a = asin(c) + 1.5707963;
  float i0 = c * s + a;
  float i1 = -(2.0 / 3.0) * s * s * s;
  float i2 = 0.25 * (c * (2.0 * c * c - 1.0) * s + a);
  return (i0 - 2.0 * G * i1 + G * G * i2) * 0.318309886;
}

// How every cell is drawn, found once by the pyramid pass and kept in the spare w of the fifth record of
// its first vertex (the primitives pass reads the code of a cell and its neighbours):
//   0 = not at all; bit 0 = as triangles, bits 1, 2: the first / second one is a boundary triangle;
//   8 (l + 1) = as part of the splat of its pyramid node of level l (0 = the cell itself)
uint cellCode(uint base, uint vps, uint ci, uint cj) {
  return uint(verts[(base + cj * vps + ci) * VERT_VEC4 + 4u].w + 0.5);
}

#ifdef FLARE_PASS_PYRAMID
shared uint sCellTri[(FLARE_GRID * FLARE_GRID + 31u) / 32u];   // one bit per cell: drawn as triangles

// The code of a cell, without bits 1 and 2: the first pyramid node (from the top) that is small compared
// with its blur represents all cells below it
uint findCellCode(uint gs, uint base, uint vps, uint N, uint ci, uint cj) {
  uint npg = nodesPerGrid(N);
  for (uint l = numLevels(N); l >= 1u; l--) {
    uint n = levelSize(N, l);
    Node nd = loadNode(gs * npg + levelOffset(N, l) + (cj >> l) * n + (ci >> l));
    if (nd.e <= 0.0) {
      return 0u;
    }
    if (nd.r <= SUN_LOD_K * minAxis(nd.J)) {
      return 8u * (l + 1u);
    }
  }
  Node leaf = leafNode(base, vps, ci, cj);
  return leaf.e > 0.0 && leaf.r <= SUN_LOD_K * minAxis(leaf.J) ? 8u : 1u;
}

// Sun blur classification of one triangle of cell (ci, cj): is it a boundary triangle (an edge
// that no triangle continues, or thinner than its blur)?
bool triBoundary(uint base, uint vps, uint N, uint ci, uint cj, uint tri) {
  uint ia = cj * vps + ci;
  uint ib = ia + 1u;
  uint ic = ia + vps + 1u;
  if (tri == 1u) {
    ib = ic;
    ic = ia + vps;
  }
  uint oa = (base + ia) * VERT_VEC4;
  uint ob = (base + ib) * VERT_VEC4;
  uint oc = (base + ic) * VERT_VEC4;
  vec2 qs[3] = vec2[3](toPixel(verts[oa].xy), toPixel(verts[ob].xy), toPixel(verts[oc].xy));
  vec4 sj = (verts[oa + 2u] + verts[ob + 2u] + verts[oc + 2u]) / 3.0;
  vec2 c1 = vec2(-sj.x, sj.y) * fK;
  vec2 c2 = vec2(-sj.z, sj.w) * fK;
  float det = (qs[1].x - qs[0].x) * (qs[2].y - qs[0].y) - (qs[1].y - qs[0].y) * (qs[2].x - qs[0].x);
  if (abs(det) < 1.0e-6) {
    return true;
  }
  {
    vec2 g0 = vec2(qs[1].y - qs[2].y, qs[2].x - qs[1].x) / det;
    vec2 g1 = vec2(qs[2].y - qs[0].y, qs[0].x - qs[2].x) / det;
    vec2 g2 = -g0 - g1;
    vec2 W0 = vec2(dot(g0, c1), dot(g0, c2));
    vec2 W1 = vec2(dot(g1, c1), dot(g1, c2));
    vec2 W2 = vec2(dot(g2, c1), dot(g2, c2));
    if (max(dot(W0, W0), max(dot(W1, W1), dot(W2, W2))) > SLIVER_T * SLIVER_T) {
      return true;
    }
  }
  int i = int(ci);
  int j = int(cj);
  ivec2 nbCell[3];
  ivec2 nbOpp[3];
  if (tri == 0u) {
    nbCell = ivec2[3](ivec2(i + 1, j), ivec2(i, j), ivec2(i, j - 1));
    nbOpp = ivec2[3](ivec2(i + 2, j + 1), ivec2(i, j + 1), ivec2(i, j - 1));
  } else {
    nbCell = ivec2[3](ivec2(i, j + 1), ivec2(i - 1, j), ivec2(i, j));
    nbOpp = ivec2[3](ivec2(i + 1, j + 2), ivec2(i - 1, j), ivec2(i + 1, j));
  }
  int Ni = int(N);
  for (uint k = 0u; k < 3u; k++) {
    ivec2 nc = nbCell[k];
    ivec2 nv = nbOpp[k];
    bool inner = nc.x >= 0 && nc.y >= 0 && nc.x < Ni && nc.y < Ni;
    if (inner) {
      inner = nv.x >= 0 && nv.y >= 0 && nv.x <= Ni && nv.y <= Ni;
    }
    uint vo = 0u;
    if (inner) {
      vo = (base + uint(nv.y) * vps + uint(nv.x)) * VERT_VEC4;
      inner = verts[vo + 1u].z > 0.5;
    }
    if (inner) {
      // folded when both opposite vertices lie on the same side of the shared edge
      vec2 ea = qs[(k + 1u) % 3u];
      vec2 eb = qs[(k + 2u) % 3u];
      vec2 qn = toPixel(verts[vo].xy);
      vec2 e = eb - ea;
      float sOwn = e.x * (qs[k].y - ea.y) - e.y * (qs[k].x - ea.x);
      float sNb = e.x * (qn.y - ea.y) - e.y * (qn.x - ea.x);
      inner = sOwn * sNb < 0.0;
    }
    if (inner && (nc.x != i || nc.y != j)) {
      uint cell = uint(nc.y) * N + uint(nc.x);
      inner = (sCellTri[cell >> 5u] & (1u << (cell & 31u))) != 0u;
    }
    if (!inner) {
      return true;
    }
  }
  return false;
}
#endif

// Smooth density. The grid gives every triangle the same pupil area, so the image density is constant per triangle (its
// pupil area / its image area) and steps from triangle to triangle: a visible grid wherever it changes quickly. Instead
// every vertex gets a density, the pupil area of the triangles around it / their image area, and the triangles interpolate
// that: no steps at any edge, and the energy of the whole grid stays exactly the same. (A slope per triangle, from its
// neighbours, left dark notches along the bright rims where a ghost folds over.)
// vertexDensity: per unit of a triangle's pupil area; the pyramid pass stores it in the spare z of a vertex's fifth record.
float vertexDensity(uint base, uint vps, uint N, int i, int j) {
  const ivec2 ring[6] = ivec2[6](ivec2(1, 0), ivec2(1, 1), ivec2(0, 1), ivec2(-1, 0), ivec2(-1, -1), ivec2(0, -1));
  int Ni = int(N);
  vec2 q = toPixel(verts[(base + uint(j) * vps + uint(i)) * VERT_VEC4].xy);
  vec3 first = vec3(0.0);   // edge to the neighbour, 1 if that was traced
  vec3 last = vec3(0.0);
  float count = 0.0;
  float area = 0.0;
  for (int k = 0; k < 7; k++) {
    vec3 cur = first;
    if (k < 6) {
      ivec2 n = ivec2(i, j) + ring[k];
      cur = vec3(0.0);
      if (n.x >= 0 && n.y >= 0 && n.x <= Ni && n.y <= Ni) {
        uint o = (base + uint(n.y) * vps + uint(n.x)) * VERT_VEC4;
        cur = vec3(toPixel(verts[o].xy) - q, verts[o + 1u].z > 0.5 ? 1.0 : 0.0);
      }
      if (k == 0) {
        first = cur;
      }
    }
    if (k > 0 && last.z * cur.z > 0.5) {
      count += 1.0;
      area += 0.5 * abs(last.x * cur.y - last.y * cur.x);
    }
    last = cur;
  }
  return count / max(area, 1.0e-6);
}

// triId -> (image, cell, triangle)
Tri buildTri(uint triId) {
  Tri t = makeTri();

  uint gridN = FLARE_GRID;
  uint vertsPerSide = gridN + 1u;
  uint vertsPerGrid = vertsPerSide * vertsPerSide;
  uint triIdx = triId % 2u;
  uint r1 = triId / 2u;
  uint cellIdx = r1 % (gridN * gridN);
  uint r2 = r1 / (gridN * gridN);
  uint colour = ctl[FLARE_CTL_COLOUR + r2];

  uint ci = cellIdx % gridN;
  uint cj = cellIdx / gridN;
  uint ia = cj * vertsPerSide + ci;
  uint ib = cj * vertsPerSide + ci + 1u;
  uint ic = (cj + 1u) * vertsPerSide + ci + 1u;
  if (triIdx == 1u) {
    ib = ic;
    ic = (cj + 1u) * vertsPerSide + ci;
  }
  uint base = r2 * vertsPerGrid;

  // Sun blur level of detail (findCellCode): a splat is emitted once, by the first triangle of its node
  uint code = SUN ? cellCode(base, vertsPerSide, ci, cj) : 1u;
  if ((code & 1u) == 0u) {
    if (code == 0u || triIdx != 0u) {
      return t;
    }
    uint l = (code >> 3u) - 1u;
    uint mask = (1u << l) - 1u;
    if ((ci & mask) != 0u || (cj & mask) != 0u) {
      return t;
    }
    Node nd;
    if (l == 0u) {
      nd = leafNode(base, vertsPerSide, ci, cj);
    } else {
      nd = loadNode(r2 * nodesPerGrid(gridN) + levelOffset(gridN, l) + (cj >> l) * levelSize(gridN, l) + (ci >> l));
    }
    t.ok = nodeRecord(t, nd, colour);
    return t;
  }

  uint va = (base + ia) * VERT_VEC4;
  uint vb = (base + ib) * VERT_VEC4;
  uint vc = (base + ic) * VERT_VEC4;
  vec4 a0 = verts[va];
  vec4 b0 = verts[va + 1u];
  vec4 a1 = verts[vb];
  vec4 b1 = verts[vb + 1u];
  vec4 a2 = verts[vc];
  vec4 b2 = verts[vc + 1u];
  if (b0.z < 0.5 || b1.z < 0.5 || b2.z < 0.5) {
    return t;
  }
  vec3 tauV = vec3(b0.y, b1.y, b2.y);
  if (max(tauV.x, max(tauV.y, tauV.z)) <= 0.0) {
    return t;
  }

  float W = fW;
  float H = fH;
  float K = fK;
  vec2 q0 = toPixel(a0.xy);
  vec2 q1 = toPixel(a1.xy);
  vec2 q2 = toPixel(a2.xy);
  float det = (q1.x - q0.x) * (q2.y - q0.y) - (q1.y - q0.y) * (q2.x - q0.x);
  float triArea = abs(det) * 0.5;
  // transmittance x smooth density, relative to the density of the triangle itself
#if FLARE_SUN_MODE > 0
  tauV *= triArea * vec3(verts[va + 4u].z, verts[vb + 4u].z, verts[vc + 4u].z);
#else
  {
    int i = int(ci);
    int j = int(cj);
    float dMid = vertexDensity(base, vertsPerSide, gridN, i + 1, j + 1);
    float dSide = triIdx == 1u ? vertexDensity(base, vertsPerSide, gridN, i, j + 1) : vertexDensity(base, vertsPerSide, gridN, i + 1, j);
    tauV *= triArea * vec3(vertexDensity(base, vertsPerSide, gridN, i, j), triIdx == 1u ? vec2(dMid, dSide) : vec2(dSide, dMid));
  }
#endif
  // Where the ghost focuses (tiny triangles next to huge ones) that would carry the light of the focus away into the
  // large triangles: the energy of a triangle may change by this factor at most
  {
    float e0 = b0.y + b1.y + b2.y;
    float e = tauV.x + tauV.y + tauV.z;
    tauV *= clamp(e, e0 / MAX_SMOOTH_SHIFT, e0 * MAX_SMOOTH_SHIFT) / max(e, 1.0e-20);
  }
  // A sliver (the mesh folds over along the ghost's caustic: the triangles there are long and have no area, down
  // to exactly none) holds its energy in almost no area. Its density E / area then is huge and the planes divided
  // by det blow up, so a pixel centre that happens to fall inside, or the translated triangle of the sun blur
  // evaluated in float, gives a spike a thousand times brighter than the ghost. Give it a minimum thickness:
  // the vertex opposite its longest edge moves away from that edge, the energy stays.
  {
    float d01 = dot(q1 - q0, q1 - q0);
    float d12 = dot(q2 - q1, q2 - q1);
    float d20 = dot(q0 - q2, q0 - q2);
    float dm = max(d01, max(d12, d20));
    if (dm >= 9.0 && 4.0 * triArea * triArea < MIN_THICKNESS * MIN_THICKNESS * dm) {
      vec2 pa = q0;
      vec2 pb = q1;
      vec2 pc = q2;
      uint apexIdx = 2u;   // the vertex opposite the longest edge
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
      vec2 dir = (pb - pa) / sqrt(dm);
      vec2 nrm = vec2(-dir.y, dir.x);
      if (dot(pc - pa, nrm) < 0.0) {
        nrm = -nrm;
      }
      vec2 apex = pa + dir * dot(pc - pa, dir) + nrm * MIN_THICKNESS;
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
  vec2 bbMin = min(q0, min(q1, q2));
  vec2 bbMax = max(q0, max(q1, q2));
  if (bbMax.x - bbMin.x > 2.0 * W || bbMax.y - bbMin.y > 2.0 * H) {
    return t;
  }

  // Sun-disk derivatives (pixel space; sensor x is mirrored, y flipped), averaged over the triangle
  bool sun = SUN;
  vec2 c1 = vec2(0.0);
  vec2 c2 = vec2(0.0);
  vec2 dRho = vec2(0.0);
  vec2 dAp1 = vec2(0.0);
  vec2 dAp2 = vec2(0.0);
  if (sun) {
    vec4 sd = (verts[va + 2u] + verts[vb + 2u] + verts[vc + 2u]) / 3.0;
    c1 = vec2(-sd.x, sd.y) * K;
    c2 = vec2(-sd.z, sd.w) * K;
    vec4 f = (verts[va + 3u] + verts[vb + 3u] + verts[vc + 3u]) / 3.0;
    dAp1 = f.xy;
    dAp2 = f.zw;
    dRho = ((verts[va + 4u] + verts[vb + 4u] + verts[vc + 4u]) / 3.0).xy;
  }
  float reach = sqrt(dot(c1, c1) + dot(c2, c2));   // bound of |J u| for |u| <= 1

  // Every corner (hence the whole triangle) is outside the lens for every sun offset
  vec3 rhoV = vec3(b0.x, b1.x, b2.x);
  if (min(rhoV.x, min(rhoV.y, rhoV.z)) - length(dRho) > 1.0) {
    return t;
  }

  float edge = max(max(length(q1 - q0), length(q2 - q1)), length(q0 - q2));
  bool pointMode = triArea < 1.0 && edge < 3.0;   // a long sliver is not a point
  vec2 lo;
  vec2 hi;

  if (pointMode) {
    // tent filter at the centroid, or (sun) the ellipse c + J u, |u| <= 1
    vec3 third = vec3(1.0 / 3.0);
    t.r[2].z = float(colour);
    t.r[3] = vec4(dot(rhoV, third), (a0.zw + a1.zw + a2.zw) / 3.0, 0.0);
    if (!pointRecord(t, (q0 + q1 + q2) / 3.0, dot(tauV, third) * b0.w * fEnergy, c1, c2, edge)) {
      return t;
    }
    lo = t.r[0].xy;
    hi = t.r[0].zw;
  } else {
    // barycentric planes w_i(p) = g_i . p + h_i
    vec2 g0 = vec2(q1.y - q2.y, q2.x - q1.x) / det;
    vec2 g1 = vec2(q2.y - q0.y, q0.x - q2.x) / det;
    vec3 e0 = vec3(g0, (q1.x * q2.y - q1.y * q2.x) / det);
    vec3 e1 = vec3(g1, (q2.x * q0.y - q2.y * q0.x) / det);
    vec3 rhoP = attrPlane(rhoV, e0, e1);
    vec3 tauP = attrPlane(tauV, e0, e1);
    // distance to the iris edge (positive inside), interpolated between the corners like rho. (Not taken from the
    // interpolated aperture position at a pixel: next to a fold of the ghost that position runs far out of the stop
    // within the blur radius, and the nearest edge there is another one)
    vec3 s0 = irisSdf(a0.zw);
    vec3 s1 = irisSdf(a1.zw);
    vec3 s2 = irisSdf(a2.zw);
    vec3 irisV = vec3(s0.x, s1.x, s2.x);
    vec3 irisP = attrPlane(irisV, e0, e1);
    t.r[1] = vec4(e0, e1.x);
    t.r[2] = vec4(e1.y, e1.z, float(colour), 0.0);
    t.r[3] = vec4(rhoP, b0.w * fEnergy / triArea);
    t.r[5] = vec4(irisP, 0.0);
    // no clipping anywhere in the triangle
    bool unclipped = max(rhoV.x, max(rhoV.y, rhoV.z)) <= 1.0 && min(irisV.x, min(irisV.y, irisV.z)) >= 0.0;
    t.r[4] = vec4(tauP, unclipped ? 1.0 : 0.0);
    lo = bbMin;
    hi = bbMax;
    if (sun) {
      // w_i(p - J u) = w_i(p) - Wj_i . u ; attr(p - J u) + dAttr . u = attr(p) + (dAttr - grad . J) . u
      vec2 Wj0 = vec2(dot(g0, c1), dot(g0, c2));
      vec2 Wj1 = vec2(dot(g1, c1), dot(g1, c2));
      t.r[7] = vec4(Wj0, Wj1);
      vec2 rhoU = dRho - vec2(dot(rhoP.xy, c1), dot(rhoP.xy, c2));
      vec2 irisN = (s0.yz + s1.yz + s2.yz) / 3.0;
      vec2 irisU = vec2(dot(irisN, dAp1), dot(irisN, dAp2)) - vec2(dot(irisP.xy, c1), dot(irisP.xy, c2));
      t.r[8] = vec4(rhoU, irisU);
      // no clipping for any sun offset anywhere in the triangle
      bool clipFree = max(rhoV.x, max(rhoV.y, rhoV.z)) + length(rhoU) <= 1.0
          && min(irisV.x, min(irisV.y, irisV.z)) >= length(irisU);

      // Boundary triangles blur all three edges (a translation); others blur the edges they
      // share with a boundary triangle, so both sides of every edge move together
      int i = int(ci);
      int j = int(cj);
      ivec2 nbCell[3];
      if (triIdx == 0u) {
        nbCell = ivec2[3](ivec2(i + 1, j), ivec2(i, j), ivec2(i, j - 1));
      } else {
        nbCell = ivec2[3](ivec2(i, j + 1), ivec2(i - 1, j), ivec2(i, j));
      }
      vec2 Ws[3] = vec2[3](Wj0, Wj1, -Wj0 - Wj1);
      vec3 mAll = vec3(length(Ws[0]), length(Ws[1]), length(Ws[2]));
      vec3 m = vec3(0.0);
      bool boundary = (code & (2u << triIdx)) != 0u;
      if (boundary) {
        // small, unclipped for every sun offset: draw it as a soft splat
        vec2 cen = (q0 + q1 + q2) / 3.0;
        float rad = sqrt(max(dot(q0 - cen, q0 - cen), max(dot(q1 - cen, q1 - cen), dot(q2 - cen, q2 - cen))));
        if (clipFree && rad <= SUN_LOD_K * minAxis(vec4(c1, c2))) {
          Tri sp = makeTri();
          sp.r[2].z = float(colour);
          sp.r[3] = vec4(-1.0e9, 0.0, 0.0, 0.0);
          if (pointRecord(sp, cen, dot(tauV, vec3(1.0 / 3.0)) * b0.w * fEnergy, c1, c2, 2.0 * rad)) {
            sp.ok = true;
          }
          return sp;
        }
      }
      if (boundary) {
        m = mAll;
      } else {
        for (uint k = 0u; k < 3u; k++) {
          ivec2 nc = nbCell[k];
          if ((cellCode(base, vertsPerSide, uint(nc.x), uint(nc.y)) & (4u >> triIdx)) != 0u) {
            m[k] = mAll[k];
          }
        }
      }
      if (boundary) {
        lo = bbMin - vec2(reach);
        hi = bbMax + vec2(reach);
      } else if (any(greaterThan(m, vec3(0.0)))) {
        // shifting some edges scales the triangle's mean energy by wedgeGain(|g|): divide it out
        vec2 gsum = vec2(0.0);
        for (uint k = 0u; k < 3u; k++) {
          if (m[k] > 0.0) {
            gsum += Ws[k];
          }
        }
        t.r[3].w /= wedgeGain(length(gsum));
        // corners of {w >= -m}: every pixel the shifted triangle can reach
        vec2 v0 = q0 * (1.0 + m.y + m.z) - m.y * q1 - m.z * q2;
        vec2 v1 = q1 * (1.0 + m.x + m.z) - m.x * q0 - m.z * q2;
        vec2 v2 = q2 * (1.0 + m.x + m.y) - m.x * q0 - m.y * q1;
        lo = min(v0, min(v1, v2));
        hi = max(v0, max(v1, v2));
      }
      // Only dim ones though (r6.w = 0: every pixel is evaluated): the blurred image of a triangle ends steeply, which
      // the lattice of the gather pass cannot follow, and the edges of the triangles along a bright rim line up to a
      // visible staircase. peak: what the triangle adds to a pixel at most (the image is for a display 1 - exp(-x))
      float peak = max(tauV.x, max(tauV.y, tauV.z)) * t.r[3].w * min(1.0, triArea / max(3.14159265 * abs(c1.x * c2.y - c1.y * c2.x), 1.0e-6));
      t.r[6] = vec4(m, boundary && peak <= LATTICE_MAX_PEAK ? minAxis(vec4(c1, c2)) : 0.0);
      t.r[9] = vec4(tauV, 0.0);
      t.r[5].w = clipFree ? 1.0 : 0.0;
      if (min(rhoV.x, min(rhoV.y, rhoV.z)) - length(rhoU) > 1.0
          || max(irisV.x, max(irisV.y, irisV.z)) + length(irisU) < 0.0) {
        return t;
      }
    }
  }
  if (pointMode && sun) {
    t.r[8] = vec4(dRho, dAp1.x, dAp2.x);
    t.r[9] = vec4(dAp1.y, dAp2.y, 0.0, 0.0);
  }

  if (hi.x < 0.0 || hi.y < 0.0 || lo.x >= W || lo.y >= H) {
    return t;
  }
  t.r[0] = vec4(lo, hi);
  t.ok = true;
  return t;
}

uint primCount() {
  uvec2 nt = numTiles();
  return min(ctl[FLARE_CTL_TC + 2u * nt.x * nt.y], FLARE_PRIM_CAP);
}

ivec4 primTileRange(uint p) {
  vec4 bb = prims[p * TRI_VEC4];
  ivec2 nt = ivec2(numTiles());
  ivec2 lo = clamp(ivec2(floor(bb.xy / float(TILE))), ivec2(0), nt - ivec2(1));
  ivec2 hi = clamp(ivec2(floor(bb.zw / float(TILE))), ivec2(0), nt - ivec2(1));
  return ivec4(lo, hi);
}

// Conservative triangle / tile overlap: every edge, pushed out by the sun reach, must reach the
// tile. The edge planes are read once per primitive (overlapSetup), not once per tile.
struct OverlapTest {
  bool point;
  bool ellipse;   // a splat with a blur ellipse: its support is the ellipse, not its box
  vec2 c;
  vec4 Ji;
  float rimOut;
  vec3 e0;
  vec3 e1;
  vec3 e2;
  vec3 ms;
};

OverlapTest overlapSetup(uint p) {
  uint o = p * TRI_VEC4;
  vec4 r1 = prims[o + 1u];
  vec4 r2 = prims[o + 2u];
  OverlapTest t;
  t.point = r2.w > 0.5;   // point-like: the bounding box test is enough
  t.ellipse = t.point && r1.w > 0.0;
  t.c = r1.xy;
  t.Ji = vec4(0.0);
  t.rimOut = 0.0;
  if (t.ellipse) {
    t.Ji = prims[o + 4u];                    // maps pixels to the unit sun disk
    t.rimOut = 1.0 + 0.5 * prims[o + 3u].w;   // the soft rim reaches this far in |u|
  }
  t.e0 = r1.xyz;
  t.e1 = vec3(r1.w, r2.xy);
  t.e2 = vec3(-t.e0.x - t.e1.x, -t.e0.y - t.e1.y, 1.0 - t.e0.z - t.e1.z);
  t.ms = vec3(0.0);   // 0 without sun blur
  if (!t.point && SUN) {
    t.ms = prims[o + 6u].xyz;
  }
  return t;
}

bool tileOverlaps(OverlapTest t, int tx, int ty) {
  float half_ = float(TILE) * 0.5;
  vec2 centre = vec2(float(tx), float(ty)) * float(TILE) + vec2(half_);
  if (t.point) {
    if (!t.ellipse) {
      return true;
    }
    // the tile (a square of half-width half_) against the ellipse, in the unit-disk frame
    vec2 d = centre - t.c;
    vec2 u0 = vec2(dot(t.Ji.xy, d), dot(t.Ji.zw, d));
    float reach = length(vec2(abs(t.Ji.x) + abs(t.Ji.y), abs(t.Ji.z) + abs(t.Ji.w))) * half_;
    return length(u0) - reach <= t.rimOut;
  }
  return dot(t.e0.xy, centre) + t.e0.z + (abs(t.e0.x) + abs(t.e0.y)) * half_ + t.ms.x >= 0.0
      && dot(t.e1.xy, centre) + t.e1.z + (abs(t.e1.x) + abs(t.e1.y)) * half_ + t.ms.y >= 0.0
      && dot(t.e2.xy, centre) + t.e2.z + (abs(t.e2.x) + abs(t.e2.y)) * half_ + t.ms.z >= 0.0;
}

uint numTris() {
  return FLARE_GRID * FLARE_GRID * 2u * ctl[0];
}

// ============================================================================================
// Passes
// ============================================================================================
#ifdef FLARE_PASS_CULL
// Visible ghosts (zone valid, can reach the image, bright enough), the images they are drawn as, and cleared tile counters
layout(local_size_x = 256) in;
shared uint sTris[FLARE_NUM_GHOSTS];     // per ghost: most triangles per image at this light angle, 0 = not visible
shared float sScore[FLARE_NUM_GHOSTS];   // its brightness
shared float sGap[FLARE_NUM_GHOSTS];     // the gap between its colours (0 if it is too dim for extra wavelengths)
shared vec3 sTint[FLARE_NUM_GHOSTS];     // the relative transmittances of its colours
shared uint sSlot[FLARE_NUM_GHOSTS];     // its first image | number of images << 16 (0: none)

void ghostVisible(int g, float theta, float sensorR, float minScore, float waveScore) {
  sTris[g] = 0u;
  int za = (FLARE_OFS_ZONES >> 2) + g * FLARE_NUM_ZONES * 2 + 1;   // per zone: triangles, rMin, score, light angle (ascending)
  // the two zones around the light angle, as flareLookup()
  int lo = 0;
  int hi = FLARE_NUM_ZONES - 1;
  if (theta < flareZoneAngle(za) || theta >= flareZoneAngle(za + hi * 2)) {
    return;
  }
  while (hi - lo > 1) {
    int mid = (lo + hi) / 2;
    if (flareZoneAngle(za + mid * 2) <= theta) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  vec4 z0 = flareTexel(za + lo * 2);
  vec4 z1 = flareTexel(za + hi * 2);
  float score = max(z0.z, z1.z);
  if (z0.x >= 0.5 && z1.x >= 0.5 && 0.9 * min(z0.y, z1.y) - 1.0 <= sensorR && score >= minScore) {
    sTris[g] = uint(z0.x + 0.5);
    sScore[g] = score;
    int tz = (FLARE_OFS_TINT >> 2) + g * FLARE_NUM_ZONES;
    vec4 tint = mix(flareTexel(tz + lo), flareTexel(tz + hi), (theta - z0.w) / (z1.w - z0.w));
    sTint[g] = tint.rgb;
    sGap[g] = flareGhost(g).x >= waveScore ? tint.w : 0.0;
  }
}

void main() {
  flareSetup();
  uint li = gl_LocalInvocationIndex;
  if (li < 8u) {
    ctl[FLARE_CTL_ARGS + li] = (li & 3u) == 0u ? 0u : 1u;   // nothing to dispatch until bin scan has run
  }
  if (!screenOK()) {
    if (li == 0u) {
      ctl[0] = 0u;
    }
    return;
  }
  uvec2 nt = numTiles();
  uint T = nt.x * nt.y;
  for (uint i = li; i < 2u * T + 1u; i += 256u) {
    ctl[FLARE_CTL_TC + i] = 0u;
  }
  float theta = acos(clamp(fL.z, -1.0, 1.0));
  float sensorR = 0.5 * length(vec2(fW, fH)) / fK;
  // score of a ghost of output level x: scoreScale * -log(1 - x)
  float scoreScale = fK * fK * float(FLARE_RES_DIV * FLARE_RES_DIV) / (FLARE_INTENSITY * max(fFade, 1.0e-6));
  float minScore = FLARE_VIS_LEVEL > 0.0 ? -log(1.0 - FLARE_VIS_LEVEL) * scoreScale : 0.0;
  // the peak score of a ghost that is just bright enough for extra wavelengths, at ${WAVE_VIEW.height}p and ${WAVE_VIEW.fov} degrees field of view
  float waveK = ${glslFloat(WAVE_VIEW.height / 2 / Math.tan(WAVE_VIEW.fov * Math.PI / 360))} / FLARE_FOCAL_LENGTH;
  float waveScore = ${glslFloat(-Math.log(1 - WAVE_MIN_LEVEL))} * waveK * waveK / FLARE_INTENSITY;
  // one thread per ghost
  for (uint g = li; g < uint(FLARE_NUM_GHOSTS); g += 256u) {
    if (fEnergy > 0.0) {
      ghostVisible(int(g), theta, sensorR, minScore, waveScore);
    } else {
      sTris[g] = 0u;
    }
  }
  WG_BARRIER
  if (li == 0u) {
    // More than the buffers hold (a higher intensity, a lower cutoff, a smaller screen): fewer wavelengths, then a higher cutoff,
    // until it fits. (Running out of room later would drop parts of random ghosts, others in every frame.)
    float waveLimit = FLARE_WAVELENGTH_GAP;
    for (uint pass = 0u; pass < 96u; pass++) {
      uint n = 0u;
      uint tris = 0u;
      bool extra = false;
      for (int g = 0; g < FLARE_NUM_GHOSTS; g++) {
        if (sTris[g] != 0u && sScore[g] >= minScore) {
          uint nw = uint(flareWaveCount(sGap[g], waveLimit));
          extra = extra || nw > uint(FLARE_NUM_CHANNELS);
          n += nw;
          tris += sTris[g] * nw;
        }
      }
      if (n <= FLARE_MAX_SLOTS && tris <= FLARE_PRIM_CAP) {
        break;
      }
      if (extra) {
        waveLimit *= 1.25;
      } else {
        minScore = max(minScore * 1.15, 0.0004 * scoreScale);   // (0.1 / 255)
      }
    }
    // the list keeps the order of the ghosts
    uint n = 0u;
    for (int g = 0; g < FLARE_NUM_GHOSTS; g++) {
      uint nw = uint(flareWaveCount(sGap[g], waveLimit));
      bool draw = sTris[g] != 0u && sScore[g] >= minScore && n + nw <= FLARE_MAX_SLOTS;
      sSlot[g] = draw ? n | (nw << 16) : 0u;
      n += draw ? nw : 0u;
    }
    ctl[0] = n;
  }
  WG_BARRIER
  for (uint g = li; g < uint(FLARE_NUM_GHOSTS); g += 256u) {
    uint nw = sSlot[g] >> 16;
    for (uint k = 0u; k < nw; k++) {
      uint slot = (sSlot[g] & 0xFFFFu) + k;
      int wave = flareWaveFirst(int(nw)) + int(k);
      float gain;
      ctl[FLARE_CTL_LIST + slot] = g | (uint(wave) << 16);
      ctl[FLARE_CTL_COLOUR + slot] = flareGridColour(sTint[g], wave, FLARE_TRACED != 0, gain);
      ctl[FLARE_CTL_GAIN + slot] = floatBitsToUint(gain);
    }
  }
}
#endif

#ifdef FLARE_PASS_GV
// One thread per (image, grid vertex)
layout(local_size_x = 64) in;

#if FLARE_TRACED
// ---- Exact sequential trace through one ghost's reflect / refract sequence -----------------
shared vec4 sLens[FLARE_NUM_SURFACES * 3];   // per surface: [z, radius, semi-aperture, is iris], [n of channels 0..3], [n of channel 4, coating lambda0, n of the middle channel, 0]

// index of refraction of a channel, or (9) interpolated with the weights lag: exact, as it is linear in 1 / lambda^2
float chanIndex(vec4 b, vec4 c, int ch, vec3 lag) {
  return ch > 4 ? dot(b.xyz, lag) : ch < 4 ? b[ch] : c.x;
}

float coatWave(int k, int side, float cosI, int ch, vec3 lag) {
  if (ch <= 4) {
    return flareCoatReflectance(k, side, cosI, ch);
  }
  // as logarithms, like the transmittances in flareGridColour(), which corrects for what this adds up to
  vec3 l = log(max(vec3(flareCoatReflectance(k, side, cosI, 0), flareCoatReflectance(k, side, cosI, 1), flareCoatReflectance(k, side, cosI, 2)), 1.0e-8));
  return exp(clamp(dot(lag, l), min(l.r, min(l.g, l.b)), max(l.r, max(l.g, l.b))));
}

const float COAT = ${glslFloat(COAT_FLAT)};             // flat coating factor (coating mode 0)
const float COAT_MIN_INDEX = ${glslFloat(COAT_MIN_INDEX)};

// Single-layer thin-film reflectance (Hullin 2011 supplement)
float coatedReflectance(float cos0, float lambdaNm, float d1, float n0, float n1, float n2) {
  float sin0 = sqrt(max(0.0, 1.0 - cos0 * cos0));
  float s1 = sin0 * n0 / n1;
  float s2 = sin0 * n0 / n2;
  if (s1 >= 0.9999 || s2 >= 0.9999) {
    return 1.0;
  }
  float cos1 = sqrt(1.0 - s1 * s1);
  float cos2 = sqrt(1.0 - s2 * s2);
  float rs01 = (n0 * cos0 - n1 * cos1) / (n0 * cos0 + n1 * cos1);
  float rp01 = (n1 * cos0 - n0 * cos1) / (n1 * cos0 + n0 * cos1);
  float ts01 = 2.0 * n0 * cos0 / (n0 * cos0 + n1 * cos1);
  float tp01 = 2.0 * n0 * cos0 / (n1 * cos0 + n0 * cos1);
  float rs12 = (n1 * cos1 - n2 * cos2) / (n1 * cos1 + n2 * cos2);
  float rp12 = (n2 * cos1 - n1 * cos2) / (n2 * cos1 + n1 * cos2);
  float ris = ts01 * ts01 * rs12;
  float rip = tp01 * tp01 * rp12;
  float dy = d1 * n1;
  float dx = (s1 / cos1) * dy;
  float delay = sqrt(dx * dx + dy * dy);
  float phase = 12.5663706 / lambdaNm * (delay - dx * sin0);
  float c = cos(phase);
  float outS = rs01 * rs01 + ris * ris + 2.0 * rs01 * ris * c;
  float outP = rp01 * rp01 + rip * rip + 2.0 * rp01 * rip * c;
  return clamp(0.5 * (outS + outP), 0.0, 1.0);
}

// Same outputs as polyTrace: sensor and iris-plane positions (mm), rho (max squared normalised
// radius over the elements, <= 1 = passes) and tau (reflected / transmitted fraction)
TraceResult trace(uint ghostIdx, uint wave, vec2 originXY, vec3 dir0) {
  TraceResult res = TraceResult(false, vec2(0.0), vec2(0.0), 0.0, 0.0);
  vec3 o = vec3(originXY, 0.0);
  vec3 d = dir0;
  float tau = 1.0;
  float rho = 0.0;
  vec2 aperturePos = vec2(0.0);
  int stepCount = flareStep(int(ghostIdx), 0);
  bool thinFilm = FLARE_COAT_MODE > 0;
  float lambdaNm = FLARE_WAVE_LAMBDA[wave];
  int channel = flareWaveChannel(int(wave));
  vec3 lag = FLARE_WAVE_LAG[wave];

  for (int i = 1; i <= stepCount; i++) {
    uint stepBits = uint(flareStep(int(ghostIdx), i));   // ('packed' is reserved in GLSL)
    uint elemIdx = stepBits & 255u;
    uint mode = stepBits >> 8u;   // bit 0: reverse direction, bit 1: reflect (1) vs refract (0)
    vec4 elemGeo = sLens[elemIdx * 3u];
    vec4 elemIOR = sLens[elemIdx * 3u + 1u];
    vec4 elemX = sLens[elemIdx * 3u + 2u];

    // flat aperture stop
    if (elemGeo.w > 0.5) {
      o += (elemGeo.x - o.z) / d.z * d;
      aperturePos = o.xy;
      continue;
    }

    // a ray that was bent past 90 degrees and runs the wrong way never gets to this surface
    if ((d.z < 0.0) != ((mode & 1u) == 1u)) {
      return res;
    }

    // spherical surface: fixed-order intersection (t may be negative)
    float radius = elemGeo.y;
    vec3 center = vec3(0.0, 0.0, elemGeo.x + radius);
    vec3 oc = o - center;
    float B = dot(oc, d);
    float C = dot(oc, oc) - radius * radius;
    float disc = B * B - C;
    if (disc < 0.0) {
      return res;
    }
    o += (-B - sign(radius) * sign(d.z) * sqrt(disc)) * d;
    vec3 normal = normalize(o - center);
    if (dot(normal, d) > 0.0) {
      normal = -normal;
    }
    rho = max(rho, dot(o.xy, o.xy) / (elemGeo.z * elemGeo.z));

    // index before / after the surface along the original travel direction
    float nBefore = 1.0;
    float nBeforeG = 1.0;
    if (elemIdx > 0u) {
      vec4 prevIOR = sLens[(elemIdx - 1u) * 3u + 1u];
      vec4 prevX = sLens[(elemIdx - 1u) * 3u + 2u];
      nBefore = chanIndex(prevIOR, prevX, channel, lag);
      nBeforeG = prevX.z;
    }
    float nAfter = chanIndex(elemIOR, elemX, channel, lag);
    float n1 = nBefore;
    float n2 = nAfter;
    if ((mode & 1u) == 1u) {
      n1 = nAfter;
      n2 = nBefore;
    }

    float eta = n1 / n2;
    float cosI = -dot(normal, d);
    float sin2T = eta * eta * (1.0 - cosI * cosI);
    float fresnelR = 1.0;
    float cosT = 0.0;
    if (sin2T < 1.0) {
      cosT = sqrt(1.0 - sin2T);
      float rs = (n1 * cosI - n2 * cosT) / (n1 * cosI + n2 * cosT);
      float rp = (n1 * cosT - n2 * cosI) / (n1 * cosT + n2 * cosI);
      fresnelR = 0.5 * (rs * rs + rp * rp) * COAT;
    }

    if ((mode & 2u) != 0u) {
      float refl = fresnelR;
      if (FLARE_COAT_MODE == 2) {
        refl = coatWave(int(elemIdx), int(mode & 1u), cosI, channel, lag);
      } else if (thinFilm) {
        float nCoat = max(sqrt(nBeforeG * elemX.z), COAT_MIN_INDEX);
        refl = coatedReflectance(cosI, lambdaNm, elemX.y / (4.0 * nCoat), n1, nCoat, n2);
      }
      tau *= refl;
      d = d + 2.0 * cosI * normal;
    } else {
      // refraction (abort on total internal reflection)
      if (sin2T >= 1.0) {
        return res;
      }
      if (!thinFilm) {
        tau *= 1.0 - fresnelR;
      }
      d = eta * d + (eta * cosI - cosT) * normal;
    }
  }

  if (d.z <= 0.0) {
    return res;
  }
  vec3 hit = o + (FLARE_Z_SENSOR - o.z) / d.z * d;
  res.ok = true;
  res.s = hit.xy;
  res.a = aperturePos;
  res.rho = rho;
  res.tau = tau;
  return res;
}

TraceResult gridSample(uint ghostIdx, uint wave, vec2 origin, vec3 L) {
  return trace(ghostIdx, wave, origin, L);
}
#else
TraceResult gridSample(uint ghostIdx, uint wave, vec2 origin, vec3 L) {
  return polyTrace(ghostIdx, wave, origin, L);
}
#endif

void main() {
  flareSetup();
  if (!screenOK()) {
    return;
  }
#if FLARE_TRACED
  for (uint i = gl_LocalInvocationIndex; i < uint(FLARE_NUM_SURFACES * 3); i += 64u) {
    sLens[i] = flareTexel((FLARE_OFS_LENS >> 2) + int(i));
  }
  WG_BARRIER
#endif
  uint gridN = FLARE_GRID;
  uint vertsPerSide = gridN + 1u;
  uint vertsPerGrid = vertsPerSide * vertsPerSide;
  uint idx = flatIndex();
  if (idx >= vertsPerGrid * ctl[0]) {
    return;
  }
  uint vIdx = idx % vertsPerGrid;
  uint slot = idx / vertsPerGrid;
  uint ghostIdx = ctl[FLARE_CTL_LIST + slot] & 0xFFFFu;
  uint wave = ctl[FLARE_CTL_LIST + slot] >> 16;
  float gain = uintBitsToFloat(ctl[FLARE_CTL_GAIN + slot]);

  uint outBase = idx * VERT_VEC4;
  verts[outBase + 1u] = vec4(0.0);   // invalid unless evaluated below

  vec3 L = normalize(fL);
  FlareZone zi = flareLookup(int(ghostIdx), L);
  if (!zi.ok) {
    return;
  }
  vec4 bb = zi.box;
  vec2 p = vec2(mix(bb.x, bb.y, float(vIdx % vertsPerSide) / float(gridN)),
                mix(bb.z, bb.w, float(vIdx / vertsPerSide) / float(gridN)));
  vec2 origin = flareRot(p, zi.cosPhi, zi.sinPhi);
  TraceResult res = gridSample(ghostIdx, wave, origin, L);
  if (!res.ok) {
    return;
  }
  // a cell is split into two triangles, each carrying half of the cell's pupil area
  float triPupilArea = 0.5 * (bb.y - bb.x) * (bb.w - bb.z) / float(gridN * gridN);
  verts[outBase] = vec4(res.s, res.a);
  verts[outBase + 1u] = vec4(res.rho, res.tau * gain, 1.0, triPupilArea);
#if FLARE_SUN_MODE == 2
  // fitted blur: the ghost moves rigidly by J u per unit sun offset u
  mat2 J = flareSunJWave(zi, int(wave)) * fSunR;
  verts[outBase + 2u] = vec4(J[0], J[1]);
  verts[outBase + 3u] = vec4(0.0);
  verts[outBase + 4u] = vec4(0.0);
#elif FLARE_SUN_MODE == 1
  // derivatives from two evaluations one sun radius away along orthogonal tangents
  vec3 T1 = diskFrameT1(L);
  vec3 T2 = cross(L, T1);
  TraceResult t1 = gridSample(ghostIdx, wave, origin, normalize(L + T1 * fSunR));
  TraceResult t2 = gridSample(ghostIdx, wave, origin, normalize(L + T2 * fSunR));
  vec4 ds = vec4(0.0);
  vec4 da = vec4(0.0);
  vec4 dr = vec4(0.0);
  if (t1.ok) {
    ds.xy = t1.s - res.s;
    da.xy = t1.a - res.a;
    dr.x = t1.rho - res.rho;
  }
  if (t2.ok) {
    ds.zw = t2.s - res.s;
    da.zw = t2.a - res.a;
    dr.y = t2.rho - res.rho;
  }
  verts[outBase + 2u] = ds;
  verts[outBase + 3u] = da;
  verts[outBase + 4u] = dr;
#endif
}
#endif

#ifdef FLARE_PASS_PYRAMID
// One workgroup per grid: every level of its sun-blur pyramid (a barrier between levels), then the
// flags of its cells (the cells drawn as triangles, read by the neighbours). One dispatch for all.
layout(local_size_x = 256) in;

// Node (ni, nj) of level l >= 1 of grid gs, from level l - 1 (level 0 = cells, computed on the fly)
void buildNodeAt(uint gs, uint l, uint ni, uint nj) {
  uint N = FLARE_GRID;
  uint n = levelSize(N, l);
  uint npg = nodesPerGrid(N);
  uint vps = N + 1u;
  uint base = gs * vps * vps;
  uint nc = levelSize(N, l - 1u);
  uint childBase = gs * npg + levelOffset(N, l - 1u);

  Node ch[4];
  for (uint k = 0u; k < 4u; k++) {
    ch[k] = zeroNode();
    uint ci = 2u * ni + (k & 1u);
    uint cj = 2u * nj + (k >> 1u);
    if (ci >= nc || cj >= nc) {
      continue;
    }
    if (l == 1u) {
      ch[k] = leafNode(base, vps, ci, cj);
    } else {
      ch[k] = loadNode(childBase + cj * nc + ci);
    }
  }
  float e = 0.0;
  vec2 ce = vec2(0.0);
  vec4 je = vec4(0.0);
  for (uint k = 0u; k < 4u; k++) {
    e += ch[k].e;
    ce += ch[k].c * ch[k].e;
    je += ch[k].J * ch[k].e;
  }
  Node nd = zeroNode();
  if (e > 0.0) {
    nd.e = e;
    nd.c = ce / e;
    nd.J = je / e;
    for (uint k = 0u; k < 4u; k++) {
      if (ch[k].e > 0.0) {
        nd.r = max(nd.r, length(ch[k].c - nd.c) + ch[k].r);
      }
    }
  }
  uint k = gs * npg + levelOffset(N, l) + nj * n + ni;
  nodes[k * 2u] = vec4(nd.c, nd.e, nd.r);
  nodes[k * 2u + 1u] = nd.J;
}

void main() {
  flareSetup();
  if (!screenOK()) {
    return;
  }
  uint N = FLARE_GRID;
  uint gs = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
  if (gs >= ctl[0]) {
    return;
  }
  uint li = gl_LocalInvocationIndex;
  for (uint l = 1u; l <= numLevels(N); l++) {
    uint n = levelSize(N, l);
    for (uint i = li; i < n * n; i += 256u) {
      buildNodeAt(gs, l, i % n, i / n);
    }
    memoryBarrierBuffer();
    barrier();
  }
  uint vps = N + 1u;
  uint base = gs * vps * vps;
  for (uint i = li; i < (N * N + 31u) / 32u; i += 256u) {
    sCellTri[i] = 0u;
  }
  WG_BARRIER
  for (uint cell = li; cell < N * N; cell += 256u) {
    uint ci = cell % N;
    uint cj = cell / N;
    uint code = findCellCode(gs, base, vps, N, ci, cj);
    verts[(base + cj * vps + ci) * VERT_VEC4 + 4u].w = float(code);
    if (code == 1u) {
      atomicOr(sCellTri[cell >> 5u], 1u << (cell & 31u));
    }
  }
  WG_BARRIER
  for (uint cell = li; cell < N * N; cell += 256u) {
    if ((sCellTri[cell >> 5u] & (1u << (cell & 31u))) != 0u) {
      uint ci = cell % N;
      uint cj = cell / N;
      uint code = 1u + (triBoundary(base, vps, N, ci, cj, 0u) ? 2u : 0u) + (triBoundary(base, vps, N, ci, cj, 1u) ? 4u : 0u);
      verts[(base + cj * vps + ci) * VERT_VEC4 + 4u].w = float(code);
    }
  }
  for (uint k = li; k < vps * vps; k += 256u) {
    verts[(base + k) * VERT_VEC4 + 4u].z = vertexDensity(base, vps, N, int(k % vps), int(k / vps));
  }
}
#endif

#ifdef FLARE_PASS_PRIMS
// Build each primitive record once, append it to the compact list and count its tiles
layout(local_size_x = 64) in;
void main() {
  flareSetup();
  if (!screenOK()) {
    return;
  }
  uint idx = flatIndex();
  if (idx >= numTris()) {
    return;
  }
  Tri t = buildTri(idx);
  if (!t.ok) {
    return;
  }
  uvec2 nt = numTiles();
  uint p = atomicAdd(ctl[FLARE_CTL_TC + 2u * nt.x * nt.y], 1u);
  if (p >= FLARE_PRIM_CAP) {
    return;
  }
  for (uint k = 0u; k < TRI_VEC4; k++) {
    prims[p * TRI_VEC4 + k] = t.r[k];
  }
  // count the primitive in every tile it reaches (the fill pass lists it there after the prefix sum)
  ivec4 tr = primTileRange(p);
  int ntx = int(nt.x);
  OverlapTest ov = overlapSetup(p);
  for (int ty = tr.y; ty <= tr.w; ty++) {
    for (int tx = tr.x; tx <= tr.z; tx++) {
      if (tileOverlaps(ov, tx, ty)) {
        atomicAdd(ctl[FLARE_CTL_TC + uint(ty * ntx + tx)], 1u);
      }
    }
  }
}
#endif

#ifdef FLARE_PASS_BINSCAN
// Exclusive prefix sum of the tile counts, and the work items of the gather and the merge (one workgroup)
layout(local_size_x = 256) in;
shared uvec4 sScan[256];   // primitives, gather items, partial-sum slots, split tiles

uvec4 binSizes(uint tile) {
  uint n = ctl[FLARE_CTL_TC + tile];
  uint chunks = max((n + GATHER_CHUNK - 1u) / GATHER_CHUNK, 1u);
  return uvec4(n, chunks, chunks > 1u ? chunks : 0u, chunks > 1u ? 1u : 0u);
}

void main() {
  flareSetup();
  if (!screenOK()) {
    return;
  }
  uint li = gl_LocalInvocationIndex;
  uvec2 nt = numTiles();
  uint T = nt.x * nt.y;
  uint per = (T + 255u) / 256u;
  uint s0 = min(li * per, T);
  uint s1 = min(s0 + per, T);
  uvec4 sum = uvec4(0u);
  for (uint i = s0; i < s1; i++) {
    sum += binSizes(i);
  }
  sScan[li] = sum;
  WG_BARRIER
  for (uint off = 1u; off < 256u; off <<= 1u) {
    uvec4 v = sScan[li];
    if (li >= off) {
      v += sScan[li - off];
    }
    WG_BARRIER
    sScan[li] = v;
    WG_BARRIER
  }
  uvec4 run = li > 0u ? sScan[li - 1u] : uvec4(0u);
  for (uint i = s0; i < s1; i++) {
    uvec4 n = binSizes(i);
    // no room for the partial sums: one workgroup does the whole tile, its other items are empty
    bool split = n.w > 0u && run.z + n.z <= FLARE_PART_CAP;
    ctl[FLARE_CTL_TO + i] = run.x;
    ctl[FLARE_CTL_PART + i] = split ? run.z : FLARE_NONE;
    for (uint k = 0u; k < n.y && run.y + k < FLARE_ITEM_CAP; k++) {
      ctl[FLARE_CTL_ITEMS + run.y + k] = k == 0u || split ? i | (k << 16u) : FLARE_NONE;
    }
    if (n.w > 0u) {
      ctl[FLARE_CTL_MERGE + run.w] = split ? i : FLARE_NONE;
    }
    run += n;
  }
  if (li == 255u) {
    ctl[FLARE_CTL_TO + T] = sScan[255].x;
    ctl[FLARE_CTL_ARGS] = min(sScan[255].y, min(FLARE_ITEM_CAP, 65535u));
    ctl[FLARE_CTL_ARGS + 4u] = min(sScan[255].w, 65535u);
  }
}
#endif

#ifdef FLARE_PASS_BINFILL
// Primitive ids into their tiles' lists
layout(local_size_x = 64) in;
void main() {
  flareSetup();
  if (!screenOK()) {
    return;
  }
  uint idx = flatIndex();
  if (idx >= primCount()) {
    return;
  }
  ivec4 tr = primTileRange(idx);
  uvec2 nt = numTiles();
  uint T = nt.x * nt.y;
  OverlapTest ov = overlapSetup(idx);
  for (int ty = tr.y; ty <= tr.w; ty++) {
    for (int tx = tr.x; tx <= tr.z; tx++) {
      if (!tileOverlaps(ov, tx, ty)) {
        continue;
      }
      uint tile = uint(ty) * nt.x + uint(tx);
      uint pos = ctl[FLARE_CTL_TO + tile] + atomicAdd(ctl[FLARE_CTL_TC + T + tile], 1u);
      if (pos < FLARE_TILE_LIST_CAP) {
        tileList[pos] = idx;
      }
    }
  }
}
#endif

#ifdef FLARE_PASS_GATHER
// One workgroup per 16 x 16 tile and chunk of its list, one thread per pixel
layout(local_size_x = 16, local_size_y = 16) in;
layout(rgba16f) uniform writeonly image2D FLARE_IMAGE;

shared vec4 sTri[640];        // GATHER_BATCH * TRI_VEC4
shared uvec4 sRange;           // list positions [x, y) of the chunk, tile (FLARE_NONE: no work), slot of its partial sums
shared uint sPlane[9];        // f32 bits; per channel: value at the tile centre, d/dx, d/dy
shared vec4 sLat[25];
shared uint sCoarseN;
shared uint sCoarseIdx[64];
const float LATTICE_MIN_RIM = 8.0;
const float LATTICE_MIN_BLUR = 4.0;   // not below the lattice spacing (TILE / 4): a blur of 2-3 pixels sampled every 4 looks blocky
const uint BAND_THREADS = 32u;
const uint NUM_BANDS = TILE * TILE / BAND_THREADS;
shared uint sBandN[NUM_BANDS];
shared uint sBand[NUM_BANDS * GATHER_BATCH];
shared uint sLatA[75];        // lattice sums (f32 bits), 25 points x 3 channels

// float adds on workgroup memory (compare-exchange)
void latAdd(uint i, float v) {
  uint old = sLatA[i];
  for (;;) {
    uint r = atomicCompSwap(sLatA[i], old, floatBitsToUint(uintBitsToFloat(old) + v));
    if (r == old) {
      break;
    }
    old = r;
  }
}

void planeAdd(uint i, float v) {
  uint old = sPlane[i];
  for (;;) {
    uint r = atomicCompSwap(sPlane[i], old, floatBitsToUint(uintBitsToFloat(old) + v));
    if (r == old) {
      break;
    }
    old = r;
  }
}

// Fraction of the sun disk for which the pixel is covered and passes the clipping. Every blurred
// constraint is a half-plane n . u <= d; those that always hold (d >= |n|) are dropped, one that
// never holds gives 0. The rest (at most 5: three edges, rho, iris) cut a convex region out of the
// unit disk, whose area comes from its boundary (Green's theorem), exactly:
//  * every line contributes the chord the disk and the other lines leave of it: d x its length;
//  * the arcs contribute their angles, which are the angles of the chord ends (start - end), summed.
//    The ends are multiplied as complex numbers instead, so one atan2 gives the whole sum. A corner
//    of two lines is the end of one chord and the start of the other and cancels, so it does not
//    matter on which side of the circle rounding puts it.
// No arrays and no loops over them: dynamically indexed private arrays are what made this slow.
struct DiskCut {
  float area;    // twice the area below the chords
  vec2 z;        // product of the chord starts and the conjugates of the chord ends
  bool open;     // some chord ends on the circle: the boundary has arcs
};

// Line n . u <= d (|n| = 1; d >= 1: unused), cut by the other four lines (ox, oy) . u <= od
void addChord(inout DiskCut r, vec2 n, float d, vec4 ox, vec4 oy, vec4 od) {
  if (d >= 1.0) {
    return;
  }
  // points on the line: n d + (-n.y, n.x) t, the region is on the left
  float h = sqrt(max(1.0 - d * d, 0.0));
  vec4 slope = n.x * oy - n.y * ox;
  vec4 q = od - (ox * n.x + oy * n.y) * d;
  bvec4 para = lessThan(abs(slope), vec4(1.0e-6));
  // a parallel line only decides whether anything is left; it limits t to +-4 (or to nothing)
  vec4 t = q / mix(slope, vec4(1.0), para);
  if (any(lessThan(mix(vec4(0.0), q, para), vec4(0.0)))) {
    return;
  }
  vec4 hi4 = mix(mix(vec4(4.0), t, greaterThan(slope, vec4(0.0))), vec4(4.0), para);
  vec4 lo4 = mix(mix(vec4(-4.0), t, lessThan(slope, vec4(0.0))), vec4(-4.0), para);
  float hi = min(min(hi4.x, hi4.y), min(hi4.z, hi4.w));
  float lo = max(max(lo4.x, lo4.y), max(lo4.z, lo4.w));
  float t0 = max(-h, lo);
  float t1 = min(h, hi);
  if (t1 <= t0) {
    return;
  }
  r.area += d * (t1 - t0);
  r.open = r.open || lo <= -h || hi >= h;
  vec2 p0 = n * d + vec2(-n.y, n.x) * t0;
  vec2 p1 = n * d + vec2(-n.y, n.x) * t1;
  vec2 e = vec2(dot(p0, p1), p0.y * p1.x - p0.x * p1.y);
  if (dot(e, e) > 1.0e-20) {   // (a corner at the centre of the disk has no angle)
    r.z = vec2(r.z.x * e.x - r.z.y * e.y, r.z.x * e.y + r.z.y * e.x);
  }
}

// w, m: edge functions at the pixel and their reach |Wj|; r7: Wj0, Wj1; rho, ap and their u-derivatives
float sunCoverage(vec3 w, vec3 m, vec4 r7, float rho, float iris, vec4 r8, bool clipFree) {
  // m > 0 where w < m: shared edges were rejected by w >= 0 already
  bvec3 cut = lessThan(w, m);
  vec3 im = mix(vec3(0.0), 1.0 / max(m, vec3(1.0e-20)), cut);
  vec2 n0 = r7.xy * im.x;
  vec2 n1 = r7.zw * im.y;
  vec2 n2 = -(r7.xy + r7.zw) * im.z;
  vec3 de = mix(vec3(2.0), w * im, cut);
  vec2 n3 = vec2(0.0);
  vec2 n4 = vec2(0.0);
  vec2 dc = vec2(2.0);
  if (!clipFree) {
    float rl = length(r8.xy);
    if (1.0 - rho <= -rl) {
      return 0.0;
    }
    if (1.0 - rho < rl) {
      n3 = r8.xy / rl;
      dc.x = (1.0 - rho) / rl;
    }
    // iris + irisU . u >= 0
    float il = length(r8.zw);
    if (iris <= -il) {
      return 0.0;
    }
    if (iris < il) {
      n4 = -r8.zw / il;
      dc.y = iris / il;
    }
  }
  float dMin = min(min(de.x, min(de.y, de.z)), min(dc.x, dc.y));
  if (dMin >= 1.0) {
    return 1.0;
  }
  DiskCut r = DiskCut(0.0, vec2(1.0, 0.0), false);
  addChord(r, n0, de.x, vec4(n1.x, n2.x, n3.x, n4.x), vec4(n1.y, n2.y, n3.y, n4.y), vec4(de.yz, dc));
  addChord(r, n1, de.y, vec4(n0.x, n2.x, n3.x, n4.x), vec4(n0.y, n2.y, n3.y, n4.y), vec4(de.xz, dc));
  addChord(r, n2, de.z, vec4(n0.x, n1.x, n3.x, n4.x), vec4(n0.y, n1.y, n3.y, n4.y), vec4(de.xy, dc));
  if (!clipFree) {
    addChord(r, n3, dc.x, vec4(n0.x, n1.x, n2.x, n4.x), vec4(n0.y, n1.y, n2.y, n4.y), vec4(de, dc.y));
    addChord(r, n4, dc.y, vec4(n0.x, n1.x, n2.x, n3.x), vec4(n0.y, n1.y, n2.y, n3.y), vec4(de, dc.x));
  }
  // atan knows the arcs modulo 2 pi. Lines that all miss the inner 0.95 leave more than half the circle;
  // any other set leaves at least 0.6 rad less than all of it, so a small negative sum is a rounded 0.
  float arc = 0.0;
  if (r.open) {
    arc = atan(r.z.y, r.z.x);
    if (dMin >= 0.95) {
      arc += arc < 3.0 ? 6.2831853 : 0.0;
    } else if (arc < 0.0) {
      arc = arc > -0.4 ? 0.0 : arc + 6.2831853;
    }
  }
  return clamp((r.area + arc) * 0.159154943, 0.0, 1.0);
}

// Energy of primitive k into the pixel centred at p
float shadeTri(uint k, vec2 p) {
  uint o = k * TRI_VEC4;
  float mode = sTri[o + 2u].w;

  if (mode > 0.5) {
    vec4 r1 = sTri[o + 1u];
    vec4 r3 = sTri[o + 3u];
    vec2 ap = r3.yz;
    if (r1.w <= 0.0) {
      vec2 d = abs(r1.xy - p);
      float w = max(0.0, 1.0 - d.x) * max(0.0, 1.0 - d.y);
      if (w <= 0.0 || r3.x > 1.0 || !irisOK(ap)) {
        return 0.0;
      }
      return r1.z * w;
    }
    vec4 Ji = sTri[o + 4u];
    vec2 d = p - r1.xy;
    vec2 u = vec2(dot(Ji.xy, d), dot(Ji.zw, d));
    float rim = rimProfile(length(u), r3.w);
    if (rim <= 0.0) {
      return 0.0;
    }
    if (r3.x < -1.0e8) {
      return r1.z / r1.w * rim;   // clipping is already in the energy (pyramid nodes, clear triangles)
    }
    vec4 r8 = sTri[o + 8u];
    vec4 r9 = sTri[o + 9u];
    if (r3.x + dot(r8.xy, u) > 1.0 || !irisOK(ap + vec2(dot(r8.zw, u), dot(r9.xy, u)))) {
      return 0.0;
    }
    return r1.z / r1.w * rim;
  }

  vec4 r1 = sTri[o + 1u];
  vec4 r2 = sTri[o + 2u];
  vec3 ph = vec3(p, 1.0);
  float w0 = dot(r1.xyz, ph);
  float w1 = dot(vec3(r1.w, r2.xy), ph);
  float w2 = 1.0 - w0 - w1;
  vec4 r3 = sTri[o + 3u];
  if (!SUN) {
    if (min(w0, min(w1, w2)) < 0.0) {
      return 0.0;
    }
    vec4 r4 = sTri[o + 4u];
    float density = max(dot(r4.xyz, ph), 0.0) * r3.w;
    if (r4.w > 0.5) {
      return density;
    }
    if (dot(r3.xyz, ph) > 1.0 || dot(sTri[o + 5u].xyz, ph) < 0.0) {
      return 0.0;
    }
    return density;
  }
  // shared edges are sharp, outer ones are pushed out by m (their reach over the sun disk)
  vec3 w = vec3(w0, w1, w2);
  vec3 m = sTri[o + 6u].xyz;
  if (any(lessThan(w + m, vec3(0.0)))) {
    return 0.0;
  }
  vec4 r5 = sTri[o + 5u];
  bool clipFree = r5.w > 0.5;
  if (clipFree && all(equal(m, vec3(0.0)))) {
    return max(dot(sTri[o + 4u].xyz, ph), 0.0) * r3.w;
  }
  float rho = 0.0;
  float iris = 0.0;
  if (!clipFree) {
    rho = dot(r3.xyz, ph);
    iris = dot(r5.xyz, ph);
  }
  // density at the pixel clamped into the triangle (no extrapolation beyond blurred edges)
  vec3 wc = max(w, vec3(0.0));
  float tauIn = dot(wc, sTri[o + 9u].xyz) / max(wc.x + wc.y + wc.z, 1.0e-6);
  return max(tauIn, 0.0) * r3.w * sunCoverage(w, m, sTri[o + 7u], rho, iris, sTri[o + 8u], clipFree);
}

// Whole-tile fast path: (colour, value at the tile centre, d/dx, d/dy) or colour -1
vec4 tilePlane(uint o, vec2 lo, vec2 hi) {
  vec4 none = vec4(-1.0, 0.0, 0.0, 0.0);
  vec4 r2 = sTri[o + 2u];
  if (r2.z < 0.0) {
    return none;
  }
  // a primitive whose box is smaller than the tile cannot cover it
  vec4 box = sTri[o];
  if (box.z - box.x < hi.x - lo.x || box.w - box.y < hi.y - lo.y) {
    return none;
  }
  vec2 corners[4] = vec2[4](lo, vec2(hi.x, lo.y), hi, vec2(lo.x, hi.y));
  vec2 centre = 0.5 * (lo + hi);

  if (r2.w > 0.5) {
    // splat: only blurred splats without per-pixel clipping (pyramid nodes)
    vec4 r1 = sTri[o + 1u];
    vec4 r3 = sTri[o + 3u];
    if (r1.w <= 0.0 || r3.x > -1.0e8) {
      return none;
    }
    vec4 Ji = sTri[o + 4u];
    float plateau = 1.0 - 0.5 * r3.w;
    for (uint k = 0u; k < 4u; k++) {
      vec2 d = corners[k] - r1.xy;
      vec2 u = vec2(dot(Ji.xy, d), dot(Ji.zw, d));
      if (length(u) > plateau) {
        return none;
      }
    }
    return vec4(r2.z, r1.z / r1.w, 0.0, 0.0);
  }

  // area triangle: inside (for every sun offset) and unclipped at all four corners
  vec4 r1 = sTri[o + 1u];
  vec4 r3 = sTri[o + 3u];
  vec4 r4 = sTri[o + 4u];
  vec4 r5 = sTri[o + 5u];
  vec3 m = vec3(0.0);
  float rhoU = 0.0;    // reach of the blur in rho and in the distance to the iris edge
  float irisU = 0.0;
  if (SUN) {
    m = sTri[o + 6u].xyz;
    vec4 r8 = sTri[o + 8u];
    rhoU = length(r8.xy);
    irisU = length(r8.zw);
  }
  for (uint k = 0u; k < 4u; k++) {
    vec3 ph = vec3(corners[k], 1.0);
    float w0 = dot(r1.xyz, ph);
    float w1 = dot(vec3(r1.w, r2.xy), ph);
    vec3 w = vec3(w0, w1, 1.0 - w0 - w1);
    if (any(lessThan(w, m))) {
      return none;
    }
    if (dot(r4.xyz, ph) < 0.0 || 1.0 - dot(r3.xyz, ph) < rhoU || dot(r5.xyz, ph) < irisU) {
      return none;
    }
  }
  float c = dot(r4.xyz, vec3(centre, 1.0)) * r3.w;
  return vec4(r2.z, c, r4.x * r3.w, r4.y * r3.w);
}

// Element t of this thread's share of the batch starting at list position b (zero past the end)
vec4 fetchRec(uint b, uint end, uint recLen, uint li, uint t) {
  uint n = min(GATHER_BATCH, end - min(b, end));
  uint e = li + t * TILE * TILE;
  if (e >= n * recLen) {
    return vec4(0.0);
  }
  uint k = e / recLen;
  return prims[tileList[b + k] * TRI_VEC4 + (e - k * recLen)];
}

void storeRec(vec4 v, uint n, uint recLen, uint li, uint t) {
  uint e = li + t * TILE * TILE;
  if (e < n * recLen) {
    uint k = e / recLen;
    sTri[k * TRI_VEC4 + (e - k * recLen)] = v;
  }
}

void main() {
  flareSetup();
  uvec2 nt = numTiles();
  uvec2 lid = gl_LocalInvocationID.xy;
  uint li = gl_LocalInvocationIndex;
  if (li == 0u) {
    uint item = ctl[FLARE_CTL_ITEMS + gl_WorkGroupID.x];
    sRange = uvec4(0u, 0u, FLARE_NONE, FLARE_NONE);
    if (item != FLARE_NONE) {
      uint tile = item & 0xFFFFu;
      uint chunk = item >> 16u;
      uint slot = ctl[FLARE_CTL_PART + tile];
      uint first = ctl[FLARE_CTL_TO + tile] + chunk * GATHER_CHUNK;
      uint last = ctl[FLARE_CTL_TO + tile + 1u];
      if (slot != FLARE_NONE) {
        last = min(last, first + GATHER_CHUNK);
        slot += chunk;
      }
      sRange = uvec4(min(first, FLARE_TILE_LIST_CAP), min(last, FLARE_TILE_LIST_CAP), tile, slot);
    }
  }
  if (li < 9u) {
    sPlane[li] = 0u;
  }
  for (uint i = li; i < 75u; i += TILE * TILE) {
    sLatA[i] = 0u;
  }
  WG_BARRIER
  uvec4 range = sRange;
  if (range.z == FLARE_NONE) {
    return;   // the whole workgroup leaves together
  }
  uvec2 wid = uvec2(range.z % nt.x, range.z / nt.x);
  vec2 tileLo = vec2(wid * TILE);
  vec2 tileHi = tileLo + vec2(float(TILE));

  uvec2 px = wid * TILE + lid;
  bool inside = px.x < uint(fW) && px.y < uint(fH);
  // Pixel centre, nudged by a fixed sub-pixel amount: a ghost symmetric about the optical axis has mesh vertices exactly
  // on the axis, which is a pixel centre row when the buffer height is odd; the centre then lies exactly on an edge
  // shared by two triangles and rounding decides whether none or both cover it.
  vec2 p = vec2(px) + vec2(0.5137, 0.5091);

  vec3 col = vec3(0.0);
  vec3 lat = vec3(0.0);
  uint band = li / BAND_THREADS;
  uint lane = li % BAND_THREADS;
  uint recLen = SUN ? TRI_VEC4 : 6u;   // without sun blur only the first 6 vec4 are used
  // The batch's records are fetched one batch ahead into registers (3 vec4 per thread cover
  // GATHER_BATCH * TRI_VEC4 records), so their latency hides behind the previous batch's shading.
  vec4 pre0 = fetchRec(range.x, range.y, recLen, li, 0u);
  vec4 pre1 = fetchRec(range.x, range.y, recLen, li, 1u);
  vec4 pre2 = fetchRec(range.x, range.y, recLen, li, 2u);
  for (uint b = range.x; b < range.y; b += GATHER_BATCH) {
    uint n = min(GATHER_BATCH, range.y - b);
    if (li < NUM_BANDS) {
      sBandN[li] = 0u;
    }
    if (li == 0u) {
      sCoarseN = 0u;
    }
    // the whole workgroup stores the batch (coalesced)
    storeRec(pre0, n, recLen, li, 0u);
    storeRec(pre1, n, recLen, li, 1u);
    storeRec(pre2, n, recLen, li, 2u);
    WG_BARRIER
    if (li < n) {
      vec4 r2 = sTri[li * TRI_VEC4 + 2u];
      // pixel centres span [lo + 0.5, hi - 0.5]
      vec4 tp = tilePlane(li * TRI_VEC4, tileLo + vec2(0.5), tileHi - vec2(0.5));
      bool perPixel = true;
      if (tp.x >= 0.0) {
        vec3 cw = flareUnpackColour(uint(tp.x));
        for (uint c = 0u; c < 3u; c++) {
          if (cw[c] != 0.0) {
            planeAdd(c * 3u, tp.y * cw[c]);
            if (tp.z != 0.0 || tp.w != 0.0) {
              planeAdd(c * 3u + 1u, tp.z * cw[c]);
              planeAdd(c * 3u + 2u, tp.w * cw[c]);
            }
          }
        }
        perPixel = false;
      } else if (SUN) {
        bool smoothSplat = r2.w > 0.5 && r2.x >= LATTICE_MIN_RIM && sTri[li * TRI_VEC4 + 3u].x < -1.0e8;
        bool smoothTri = r2.w < 0.5 && r2.w > -0.5 && sTri[li * TRI_VEC4 + 6u].w >= LATTICE_MIN_BLUR;
        if (smoothSplat || smoothTri) {
          sCoarseIdx[atomicAdd(sCoarseN, 1u)] = li;
          perPixel = false;
        }
      }
      if (perPixel) {
        // list it for every band of rows (one warp each) whose pixel centres its box spans
        vec4 bb = sTri[li * TRI_VEC4];
        float x0 = max(ceil(bb.x - tileLo.x - 0.5), 0.0);
        float x1 = min(floor(bb.z - tileLo.x - 0.5), float(TILE - 1u));
        float y0 = max(ceil(bb.y - tileLo.y - 0.5), 0.0);
        float y1 = min(floor(bb.w - tileLo.y - 0.5), float(TILE - 1u));
        if (x0 <= x1 && y0 <= y1) {
          uint rowsPerBand = BAND_THREADS / TILE;
          // triangles: edge planes, pushed out by the sun reach; a band is listed only if its
          // rectangle of pixels can touch the triangle
          bool tri = r2.w < 0.5;
          vec4 q1 = sTri[li * TRI_VEC4 + 1u];
          vec3 ea = q1.xyz;
          vec3 eb = vec3(q1.w, r2.xy);
          vec3 ec = vec3(-q1.x - q1.w, -q1.y - r2.x, 1.0 - q1.z - r2.y);
          vec3 ms = SUN ? sTri[li * TRI_VEC4 + 6u].xyz : vec3(0.0);
          vec2 halfBand = vec2(0.5 * float(TILE), 0.5 * float(rowsPerBand));
          for (uint bd = uint(y0) / rowsPerBand; bd <= uint(y1) / rowsPerBand; bd++) {
            if (tri) {
              vec2 c = tileLo + vec2(halfBand.x, (float(bd) + 0.5) * float(rowsPerBand));
              if (dot(ea.xy, c) + ea.z + dot(abs(ea.xy), halfBand) + ms.x < 0.0
                  || dot(eb.xy, c) + eb.z + dot(abs(eb.xy), halfBand) + ms.y < 0.0
                  || dot(ec.xy, c) + ec.z + dot(abs(ec.xy), halfBand) + ms.z < 0.0) {
                continue;
              }
            }
            uint slot = atomicAdd(sBandN[bd], 1u);
            sBand[bd * GATHER_BATCH + slot] = li;
          }
        }
      }
    }
    WG_BARRIER
    // start fetching the next batch (consumed at the top of the next iteration)
    pre0 = fetchRec(b + GATHER_BATCH, range.y, recLen, li, 0u);
    pre1 = fetchRec(b + GATHER_BATCH, range.y, recLen, li, 1u);
    pre2 = fetchRec(b + GATHER_BATCH, range.y, recLen, li, 2u);
    // One loop, so shadeTri is inlined once (two call sites double the register pressure and
    // the code of the kernel, which costs far more than the loop's few extra selects): first this
    // warp's share of the smooth primitives (every NUM_BANDS-th; their first 25 lanes evaluate the
    // 5 x 5 lattice), then the primitives listed for its band of rows (every lane its own pixel).
    {
      uint nL = 0u;
      if (SUN) {
        uint cntC = sCoarseN;
        nL = cntC > band ? (cntC - band + NUM_BANDS - 1u) / NUM_BANDS : 0u;
      }
      uint nP = sBandN[band];
      vec2 lp = tileLo + vec2(float(lane % 5u), float(lane / 5u)) * (float(TILE) * 0.25);
      for (uint i = 0u; i < nL + nP; i++) {
        bool isLat = i < nL;
        if (isLat ? lane >= 25u : !inside) {
          continue;
        }
        uint k = isLat ? sCoarseIdx[band + i * NUM_BANDS] : sBand[band * GATHER_BATCH + (i - nL)];
        vec2 q = isLat ? lp : p;
        vec4 bb = sTri[k * TRI_VEC4];
        if (q.x < bb.x || q.y < bb.y || q.x > bb.z || q.y > bb.w) {
          continue;
        }
        float ch = sTri[k * TRI_VEC4 + 2u].z;
        vec3 v = shadeTri(k, q) * flareUnpackColour(uint(ch));
        if (isLat) {
          lat += v;
        } else {
          col += v;
        }
      }
    }
    WG_BARRIER
  }

  if (lane < 25u && SUN) {
    for (uint c = 0u; c < 3u; c++) {
      if (lat[c] != 0.0) {
        latAdd(lane * 3u + c, lat[c]);
      }
    }
  }
  WG_BARRIER
  if (li < 25u) {
    sLat[li] = vec4(uintBitsToFloat(sLatA[li * 3u]), uintBitsToFloat(sLatA[li * 3u + 1u]), uintBitsToFloat(sLatA[li * 3u + 2u]), 0.0);
  }
  WG_BARRIER
  vec2 lq = (p - tileLo) / (float(TILE) * 0.25);
  uvec2 li0 = min(uvec2(lq), uvec2(3u));
  vec2 lf = lq - vec2(li0);
  vec3 l00 = sLat[li0.y * 5u + li0.x].xyz;
  vec3 l10 = sLat[li0.y * 5u + li0.x + 1u].xyz;
  vec3 l01 = sLat[(li0.y + 1u) * 5u + li0.x].xyz;
  vec3 l11 = sLat[(li0.y + 1u) * 5u + li0.x + 1u].xyz;
  col += mix(mix(l00, l10, lf.x), mix(l01, l11, lf.x), lf.y);
  vec2 dc = p - 0.5 * (tileLo + tileHi);
  for (uint c = 0u; c < 3u; c++) {
    vec3 pl = vec3(uintBitsToFloat(sPlane[c * 3u]), uintBitsToFloat(sPlane[c * 3u + 1u]), uintBitsToFloat(sPlane[c * 3u + 2u]));
    col[c] += max(pl.x + pl.y * dc.x + pl.z * dc.y, 0.0);
  }

  // every pixel is written every frame (y up in the image, as the game's buffers)
  if (range.w != FLARE_NONE) {
    parts[range.w * TILE * TILE + li] = vec4(col, 0.0);
  } else if (inside) {
    imageStore(FLARE_IMAGE, ivec2(px.x, uint(fH) - 1u - px.y), vec4(col, 1.0));
  }
}
#endif

#ifdef FLARE_PASS_MERGE
// The tiles that several workgroups gathered: the sum of their partial sums
layout(local_size_x = 16, local_size_y = 16) in;
layout(rgba16f) uniform writeonly image2D FLARE_IMAGE;
void main() {
  flareSetup();
  uvec2 nt = numTiles();
  uint tile = ctl[FLARE_CTL_MERGE + gl_WorkGroupID.x];
  if (tile == FLARE_NONE) {
    return;
  }
  uvec2 px = uvec2(tile % nt.x, tile / nt.x) * TILE + gl_LocalInvocationID.xy;
  if (px.x >= uint(fW) || px.y >= uint(fH)) {
    return;
  }
  uint n = ctl[FLARE_CTL_TO + tile + 1u] - ctl[FLARE_CTL_TO + tile];
  uint slot = ctl[FLARE_CTL_PART + tile];
  vec3 col = vec3(0.0);
  for (uint k = 0u; k * GATHER_CHUNK < n; k++) {
    col += parts[(slot + k) * TILE * TILE + gl_LocalInvocationIndex].rgb;
  }
  imageStore(FLARE_IMAGE, ivec2(px.x, uint(fH) - 1u - px.y), vec4(col, 1.0));
}
#endif

#endif
`;
}

// One stub per pass, named as compute shaders of one Iris program (prepare.csh, prepare_a.csh, ...)
// Reconstruction of the flare image for the pass that adds it to the colour (the lab's upsampling filters)
function flareUpsampleGlsl(cfg) {
  return `// ===========================================================================
// Lens flare: reading the flare image. The flare is rendered at 1/FLARE_RES_DIV of the screen
// resolution (ghosts are smooth); flareUpsample() reconstructs it at a screen pixel.
//   uniform sampler2D flareTex;
//   color.rgb += flareUpsample(flareTex, gl_FragCoord.xy, vec2(viewWidth, viewHeight));
// ===========================================================================
#ifndef FLARE_UPSAMPLE_GLSL
#define FLARE_UPSAMPLE_GLSL

#ifndef FLARE_RES_DIV
#define FLARE_RES_DIV ${cfg.div}       // must match the export (flare_raster.glsl)
#endif
#include "/lib/flare/settings.glsl"   // FLARE_UPSAMPLE

vec4 flareCubicWeights(float f, bool bspline) {
  float f2 = f * f;
  float f3 = f2 * f;
  if (bspline) {
    return vec4((1.0 - f) * (1.0 - f) * (1.0 - f), 3.0 * f3 - 6.0 * f2 + 4.0, -3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0, f3) / 6.0;
  }
  return vec4(-0.5 * f3 + f2 - 0.5 * f, 1.5 * f3 - 2.5 * f2 + 1.0, -1.5 * f3 + 2.0 * f2 + 0.5 * f, 0.5 * f3 - 0.5 * f2);
}

vec3 flareImgTexel(sampler2D tex, ivec2 p, ivec2 size) {
  return texelFetch(tex, clamp(p, ivec2(0), size - 1), 0).rgb;
}

// fragCoord: gl_FragCoord.xy (pixel centres at +0.5, y up); viewSize: the screen size in pixels
vec3 flareUpsample(sampler2D tex, vec2 fragCoord, vec2 viewSize) {
#if FLARE_RES_DIV <= 1
  return texelFetch(tex, ivec2(fragCoord), 0).rgb;
#else
  ivec2 size = textureSize(tex, 0);
  // texel centres are at integer coordinates of t; the image centres coincide
  vec2 t = vec2(size) * 0.5 + (fragCoord - viewSize * 0.5) / float(FLARE_RES_DIV) - 0.5;
  ivec2 i = ivec2(floor(t));
  vec2 f = t - vec2(i);
#if FLARE_UPSAMPLE == 0
  return flareImgTexel(tex, ivec2(floor(t + 0.5)), size);
#elif FLARE_UPSAMPLE == 1
  return mix(mix(flareImgTexel(tex, i, size), flareImgTexel(tex, i + ivec2(1, 0), size), f.x),
             mix(flareImgTexel(tex, i + ivec2(0, 1), size), flareImgTexel(tex, i + ivec2(1, 1), size), f.x), f.y);
#else
  bool bspline = FLARE_UPSAMPLE == 4;
  vec4 wx = flareCubicWeights(f.x, bspline);
  vec4 wy = flareCubicWeights(f.y, bspline);
  vec3 sum = vec3(0.0);
  vec3 lo = vec3(1.0e30);
  vec3 hi = vec3(-1.0e30);
  for (int j = 0; j < 4; j++) {
    vec3 row = vec3(0.0);
    for (int k = 0; k < 4; k++) {
      vec3 v = flareImgTexel(tex, i + ivec2(k - 1, j - 1), size);
      row += wx[k] * v;
      if ((j == 1 || j == 2) && (k == 1 || k == 2)) {
        lo = min(lo, v);
        hi = max(hi, v);
      }
    }
    sum += wy[j] * row;
  }
#if FLARE_UPSAMPLE == 3
  sum = clamp(sum, lo, hi);   // no overshoot (ringing) of the negative lobes
#endif
  return max(sum, vec3(0.0));
#endif
#endif
}

#endif
`;
}

const flarePassName = (program, i) => (i === 0 ? program : `${program}_${String.fromCharCode(96 + i)}`);
// variants: see buildFlarePack
function flareStubs(variants, program = 'prepare') {
  return variants[0].cfg.passes.map(([label, def, groups, desc], i) => {
    const size = g => `const ivec3 workGroups = ivec3(${g[0]}, ${g[1]}, 1);`;
    const sizes = variants.map(v => v.cfg.passes[i][2]);
    let dispatch;
    if (!groups) dispatch = `// indirect dispatch: needs the line indirect.${flarePassName(program, i)} in shaders.properties`;
    else if (sizes.every(g => `${g}` === `${groups}`)) dispatch = size(groups);
    else dispatch = `#include "/lib/flare/settings.glsl"\n${flareIfs(variants, cfg => `${size(cfg.passes[i][2])}\n`)}`;
    return [`${flarePassName(program, i)}.csh`, `#version 430
// Lens flare pass ${i + 1}/${variants[0].cfg.passes.length}: ${label} (${desc})
#define ${def}
${dispatch}
#include "/lib/flare/flare_raster.glsl"
`];
  });
}

// lenses: [{ name, texPath, width, height }] in LENS_ID order, settings: flareSettingList()
function flareProperties(lenses, variants, settings, precision, program = 'prepare') {
  const cfg = variants[0].cfg;
  const type = precision === 'f16' ? 'HALF_FLOAT' : 'FLOAT';
  const fmt = precision === 'f16' ? 'RGBA16F' : 'RGBA32F';
  // buffers of the same size for every lens stand outside the #if
  const shared = cfg.buffers.map((b, i) => variants.every(v => v.cfg.buffers[i][2] === b[2]));
  const bufferLines = (c, keep) => c.buffers.map(([, , bytes], i) => (keep(i) ? `bufferObject.${i} = ${bytes}\n` : '')).join('');
  const lensLines = (c, l) => `customTexture.flareData = ${l.texPath} TEXTURE_2D ${fmt} ${l.width} ${l.height} RGBA ${type}\n${bufferLines(c, i => !shared[i])}`;
  return `# Lens flare: merge into shaders.properties (Iris).
# Storage buffers (bytes); the binding indices are the FLARE_SSBO_* defines in lib/flare/settings.glsl
${cfg.buffers.map(([def, desc], i) => `#   ${i} ${def}: ${desc}`).join('\n')}
${bufferLines(cfg, i => shared[i])}
# What depends on the lens: its model data (raw texture, NEAREST, read with texelFetch) and the other buffers. Only those of
# the selected lens are loaded; Iris evaluates the #if with the values of the shader options.
${variants.length > 1 ? flareIfs(variants, (c, v) => lensLines(c, lenses[v.id])) : lensLines(cfg, lenses[0]).trimEnd()}

# Flare image written by the gather and merge passes, ${cfg.div > 1 ? `1/${cfg.div} of the screen size (read it with flareUpsample)` : 'screen size'}; read it as the sampler flareTex
image.flareImg = flareTex RGBA RGBA16F HALF_FLOAT false true ${1 / cfg.div} ${1 / cfg.div}

# Passes whose size bin scan computes: indirect.<pass> = <index of FLARE_SSBO_CTL> <byte offset>. REQUIRED: without these
# lines the passes run with the wrong number of workgroups
${cfg.passes.map(([, , , , offset], i) => (offset === undefined ? '' : `indirect.${flarePassName(program, i)} = 0 ${offset}\n`)).join('')}
# Settings menu (settings.glsl; names in lang/en_us.lang). Add [FLARE] to the pack's screen= line, and the names of
# the sliders line to the pack's own sliders= line
screen.FLARE = ${settings.map(o => o[0]).filter(o => !FLARE_PER_LENS.test(o)).join(' ')} [FLARE_WAVES]
screen.FLARE_WAVES = ${settings.map(o => o[0]).filter(o => FLARE_PER_LENS.test(o)).join(' ')}
# sliders = ${FLARE_SLIDERS.join(' ')}
`;
}

const flareBufferBytes = cfg => cfg.buffers.reduce((sum, b) => sum + b[2], 0);
const flareMiB = bytes => (bytes / 2 ** 20).toFixed(0);

// lenses: [{ name, summary, texPath, bin, consts }] in LENS_ID order
function flareReadme(lenses, variants) {
  const cfg = variants[0].cfg;
  return `Lens flare for shader packs
Exported by the Lens flare ghost lab: grid ${cfg.N} x ${cfg.N}, sun blur mode ${cfg.sunMode}.

Lenses (the shader option LENS_ID)
${lenses.map((l, id) => `  ${id}  ${l.name} (${l.summary})`).join('\n')}

Contents (paths relative to the pack's shaders/ folder)
${[
  ...lenses.map((l, id) => [l.texPath, `the model of lens ${id}: fits, outlines, sun blur, lens (raw RGBA texture)`]),
  ['lib/flare/settings.glsl', 'every setting, including LENS_ID'],
  ['lib/flare/flare_data.glsl', 'per-lens constants, texture layout and accessors (flareLookup, flarePoly, ...)'],
  ['lang/en_us.lang', 'names for the settings menu'],
  ['lib/flare/flare_data.json', 'the same layout as JSON, with the lens prescriptions and fit settings. The game does not read it; the lab needs it to import the pack'],
  ['lib/flare/flare_raster.glsl', 'the rasterizer: every pass, selected by FLARE_PASS_*'],
  ['lib/flare/flare_upsample.glsl', 'flareUpsample(): reads the flare image at screen resolution'],
  ...flareStubs(variants).map(([file], i) => [file, `pass ${i + 1}: ${cfg.passes[i][0]}`]),
  ['flare_shaders.properties', 'lines to merge into shaders.properties'],
].map(([f, d]) => '  ' + f.padEnd(34) + d).join('\n')}

Requirements
  * Iris with compute shaders, storage buffers and indirect dispatches (OpenGL 4.3). OptiFine has no storage buffers.
  * The indirect.<pass> lines of flare_shaders.properties: the last two passes take their size from FLARE_SSBO_CTL.
    Change them with the pass names, and with the index of FLARE_SSBO_CTL.
  * The passes must run in the order given, with a memory barrier between them (Iris runs a
    program's compute shaders in order: name.csh, name_a.csh, name_b.csh, ...). They are named
    for the prepare program; rename them for another composite-style program if prepare
    already has compute shaders (keep the order).
  * GPU memory for the storage buffers and the model of the selected lens (the #if LENS_ID blocks of
    flare_shaders.properties; keep them when you merge it). The buffers have room for the most
    triangles the lens needs at one light angle, at ${FLARE_SIZE_VIEW.fov} degrees field of view and ${FLARE_SIZE_VIEW.height}p with the exported
    FLARE_INTENSITY and FLARE_VIS_LEVEL. When more is visible (a higher intensity, a lower cutoff, a smaller screen), the
    dispersive ghosts get fewer wavelengths and then the faintest ghosts are skipped. Export with those settings to get larger
    buffers.
${variants.map(({ id, extra, cfg: c }) => `      ${id}  ${variants.some(v => v.id === id && v.extra !== extra) ? (extra ? 'extra wavelengths on:  ' : 'extra wavelengths off: ') : ''}up to ${c.ghosts} of ${lenses[id].consts.NUM_GHOSTS} ghosts in ${c.slots} images, ${c.primCap} triangles: ${flareMiB(flareBufferBytes(c))} MiB of buffers, ${flareMiB(lenses[id].bin.byteLength)} MiB of data`).join('\n')}
  * Screens up to ${cfg.maxW} x ${cfg.maxH}; above that the flare is skipped.

Using the result
  The gather and merge passes write the flare for the whole screen into flareImg (read it as flareTex
  in any later pass), y up like the game's buffers, in linear units already scaled by
  FLARE_INTENSITY and the horizon fade. ${cfg.div > 1 ? `The image has 1/${cfg.div} of the screen resolution
  (FLARE_RES_DIV; the flare is smooth, and the gather costs about ${cfg.div * cfg.div}x less); flareUpsample() reconstructs it
  (FLARE_UPSAMPLE in flare_upsample.glsl: bilinear, Catmull-Rom or B-spline). ` : ''}Add it to the HDR colour
  before tonemapping, e.g.
    #include "/lib/flare/flare_upsample.glsl"
    uniform sampler2D flareTex;
    color.rgb += flareUpsample(flareTex, gl_FragCoord.xy, vec2(viewWidth, viewHeight));
  The lab displays 1 - exp(-(scene + flare)); scale FLARE_INTENSITY to your tonemapper.

  Light direction and scale come from sunPosition, upPosition, gbufferProjection and the view
  size, so the ghosts line up with the sun at any field of view. The flare does not know
  about occlusion: to hide it behind terrain, multiply FLARE_INTENSITY (or fEnergy in
  flareSetup) by a visibility factor, e.g. from the depth buffer at the sun's position.

Settings (lib/flare/settings.glsl, also in Iris's shader options menu)
  LENS_ID                which of the lenses above
  FLARE_SUN_SCALE        sun angular size multiplier
  FLARE_IRIS_OPEN        iris radius as a fraction of the lens's wide-open radius
  FLARE_BLADES           iris blades (0 = circular, ${IRIS_BLADES.join(', ')}); one blade edge faces sideways, which goes with
                         diffraction spikes of which one is horizontal
  FLARE_BLADE_ROUNDNESS  0 = straight blades and sharp corners, 1 = circle
  FLARE_INTENSITY        output scale (the lab's exposure)
  FLARE_VIS_LEVEL        skip ghosts whose brightest zone stays below this output level
  FLARE_WAVELENGTHS      a ghost is drawn as one image per wavelength: three (red, green, blue) or, where dispersion pulls
                         those far apart, up to this many (3 = never more). The ones in between are interpolated
  FLARE_WAVELENGTH_GAP   how far apart (in widths of the sun) neighbouring colours of a ghost may be before it gets more:
                         lower = more ghosts with smooth fringes, slower. Ghosts that are never bright keep three
  FLARE_EXTRA_WAVELENGTHS_<id>   0 = lens <id> never gets more than three
  FLARE_UPSAMPLE         0 nearest, 1 bilinear, 2 Catmull-Rom, 3 Catmull-Rom without overshoot, 4 B-spline
  FLARE_TRACED           grid vertices: 0 = polynomial fit, 1 = traced through the lens surfaces (the lab's traced
                         sparse grid: no fit error, slower vertex pass; needs an f32 export)
  FLARE_SSBO_*, FLARE_IMAGE, FLARE_DATA   names and bindings, for fitting the passes into a pack (not in the menu)
  Flare image resolution (FLARE_RES_DIV), grid size, sun blur mode, screen limit and buffer sizes are
  fixed by the export (they set the dispatch sizes and the size of flareImg): export again from the lab to
  change them.
  Every lens has its own data texture and buffer sizes; changing LENS_ID reloads the shaders with those of the new lens.
`;
}

// ---- Store-only zip ------------------------------------------------------------------------
const flareCrcTable = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();
function flareCrc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = flareCrcTable[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

// files: [[path, string | ArrayBuffer | Uint8Array]] -> Blob
function makeZip(files) {
  const enc = new TextEncoder();
  const now = new Date();
  const dosTime = (now.getHours() << 11) | (now.getMinutes() << 5) | (now.getSeconds() >> 1);
  const dosDate = ((now.getFullYear() - 1980) << 9) | ((now.getMonth() + 1) << 5) | now.getDate();
  const parts = [], central = [];
  let offset = 0;
  for (const [path, content] of files) {
    const data = typeof content === 'string' ? enc.encode(content) : new Uint8Array(content);
    const name = enc.encode(path);
    const crc = flareCrc32(data);
    const lh = new DataView(new ArrayBuffer(30));
    lh.setUint32(0, 0x04034b50, true);
    lh.setUint16(4, 20, true);
    lh.setUint16(6, 0x0800, true);      // UTF-8 names
    lh.setUint16(8, 0, true);           // stored
    lh.setUint16(10, dosTime, true);
    lh.setUint16(12, dosDate, true);
    lh.setUint32(14, crc, true);
    lh.setUint32(18, data.length, true);
    lh.setUint32(22, data.length, true);
    lh.setUint16(26, name.length, true);
    parts.push(lh, name, data);
    const ch = new DataView(new ArrayBuffer(46));
    ch.setUint32(0, 0x02014b50, true);
    ch.setUint16(4, 20, true);
    ch.setUint16(6, 20, true);
    ch.setUint16(8, 0x0800, true);
    ch.setUint16(12, dosTime, true);
    ch.setUint16(14, dosDate, true);
    ch.setUint32(16, crc, true);
    ch.setUint32(20, data.length, true);
    ch.setUint32(24, data.length, true);
    ch.setUint16(28, name.length, true);
    ch.setUint32(42, offset, true);
    central.push(ch, name);
    offset += 30 + name.length + data.length;
  }
  const cdSize = central.reduce((a, p) => a + p.byteLength, 0);
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true);
  end.setUint16(8, files.length, true);
  end.setUint16(10, files.length, true);
  end.setUint32(12, cdSize, true);
  end.setUint32(16, offset, true);
  return new Blob([...parts, ...central, end], { type: 'application/zip' });
}

// ---- Settings menu -------------------------------------------------------------------------
const FLARE_PER_LENS = /^FLARE_EXTRA_WAVELENGTHS_/;   // options that exist once per lens (on a screen of their own)
const FLARE_SLIDERS = ['FLARE_INTENSITY', 'FLARE_SUN_SCALE', 'FLARE_IRIS_OPEN', 'FLARE_BLADE_ROUNDNESS', 'FLARE_VIS_LEVEL', 'FLARE_WAVELENGTH_GAP'];

// The choices of an option: the presets and the exported value, sorted, as GLSL literals
function flareChoices(value, presets, isInt) {
  const text = x => {
    const t = String(+(+x).toPrecision(6));
    return isInt || /[.e]/.test(t) ? t : t + '.0';
  };
  return { value: text(value), choices: [...new Map([...presets, value].sort((a, b) => a - b).map(x => [text(x), x])).keys()] };
}

// [name, label, { value, choices }, comment, value names]
function flareSettingList(lenses, s, precision) {
  const fixed = (value, choices) => ({ value: String(value), choices: choices.map(String) });
  return [
    ['LENS_ID', 'Lens', fixed(s.lensId || 0, lenses.map((l, id) => id)), 'which exported lens',
      lenses.map(l => `${l.name} (${l.summary})`)],
    ['FLARE_INTENSITY', 'Flare intensity', flareChoices(s.exposure, [0.125, 0.25, 0.5, 0.71, 1, 1.41, 2, 4, 8].map(k => k * s.exposure)), 'output scale'],
    ['FLARE_SUN_SCALE', 'Sun size', flareChoices(s.sunScale, [0, 0.5, 1, 1.5, 2, 3, 4, 6, 8]), 'sun angular size multiplier'],
    ['FLARE_IRIS_OPEN', 'Iris opening', flareChoices(s.irisOpen, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]), 'fraction of the wide-open radius'],
    ['FLARE_BLADES', 'Iris blades', flareChoices(s.blades, [0, ...IRIS_BLADES], true), '0 = circular'],
    ['FLARE_BLADE_ROUNDNESS', 'Blade roundness', flareChoices(s.bladeRound ?? 0, [0, 0.04, 0.08, 0.12, 0.16, 0.2, 0.3, 0.4, 0.5, 0.75, 1]), '0 = straight blades, 1 = circle'],
    ['FLARE_VIS_LEVEL', 'Faint ghost cutoff', flareChoices(s.visLevel, [0, 0.25, 0.5, 1, 2, 4].map(k => k / 255)), 'ghosts below this output level are skipped'],
    ['FLARE_WAVELENGTHS', 'Wavelengths of dispersive ghosts', fixed(s.waveMax, [3, 5, 7]), 'the most images of a ghost whose colours come apart',
      { 3: '3 (same as the others)', 5: 'Up to 5', 7: 'Up to 7' }],
    ['FLARE_WAVELENGTH_GAP', 'Colour gap before extra wavelengths', flareChoices(s.waveGap, [0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 10]), 'in widths of the sun: lower = smoother fringes on more ghosts, slower'],
    ['FLARE_UPSAMPLE', 'Flare upsampling', fixed(s.upsample ?? 4, [0, 1, 2, 3, 4]), 'used when the flare image is below screen resolution',
      ['Nearest', 'Bilinear', 'Catmull-Rom', 'Catmull-Rom, no overshoot', 'B-spline']],
    ['FLARE_TRACED', 'Grid vertices', fixed(s.traced && precision !== 'f16' ? 1 : 0, precision === 'f16' ? [0] : [0, 1]), 'traced needs the f32 texture',
      ['Polynomial fit', 'Traced']],
    ...lenses.map((l, id) => [`FLARE_EXTRA_WAVELENGTHS_${id}`, l.name, fixed(l.xwave === false ? 0 : 1, [0, 1]), `extra wavelengths for the dispersive ghosts of lens ${id}`, ['Off', 'On']]),
  ];
}

function flareSettingsGlsl(cfg, settings) {
  const options = settings.map(([name, , { value, choices }, comment]) => `#define ${name} ${value} // ${comment}. [${choices.join(' ')}]`);
  return `// ===========================================================================
// Lens flare settings. The defines with a [list] are options of the shader settings menu (Iris).
// ===========================================================================
${options.join('\n')}

// ---- For fitting the passes into a pack (not menu options). Keep the bufferObject.<i> lines of
// shaders.properties in step with the FLARE_SSBO_* binding indices, and the indirect.<pass> lines with FLARE_SSBO_CTL.
${cfg.buffers.map(([def], i) => `#define ${def} ${i}`).join('\n')}
#define FLARE_IMAGE flareImg
#define FLARE_DATA flareData
`;
}

function flareLang(settings) {
  const lines = ['# Lens flare settings (merge into the pack\'s lang/en_us.lang)', 'screen.FLARE=Lens flare', 'screen.FLARE_WAVES=Extra wavelengths per lens'];
  for (const [name, label, { value, choices }, comment, names] of settings) {
    lines.push(`option.${name}=${label}`, `option.${name}.comment=${comment[0].toUpperCase()}${comment.slice(1)}`);
    if (name === 'FLARE_BLADES') lines.push(`value.${name}.0=Circle`);
    if (names) choices.forEach(c => lines.push(`value.${name}.${c}=${names[+c]}`));
  }
  return lines.join('\n') + '\n';
}

// ---- The pack ------------------------------------------------------------------------------
const FLARE_MAX_TEX_HEIGHT = 16384;

// lenses: [{ M, name, summary, xwave, fit }] in LENS_ID order (xwave: its extra wavelengths are switched on at first; fit:
// { config, keep, total, version }, what packImport.js needs to read the pack back). Everything for a shader pack, as [path, content] pairs (paths relative
// to shaders/)
function buildFlarePack(lenses, degree, precision, settings) {
  settings = { waveMax: 3, waveGap: 1.5, ...settings };
  const zoneTris = lenses.map(l => flareZoneTriangles(l.M, settings));
  // What the buffers are sized for: one or two variants per lens, with extra wavelengths and without. cond is the #if
  // condition; the first one that holds counts
  const variants = [];
  lenses.forEach((l, id) => {
    const [off, on] = [false, true].map(extra => flareNeeds(l.M, settings, zoneTris[id], extra));
    if (on.slots > off.slots || on.prims > off.prims) {
      variants.push({ id, extra: true, needs: on, cond: `LENS_ID == ${id} && FLARE_EXTRA_WAVELENGTHS_${id} == 1 && FLARE_WAVELENGTHS > 3` });
    }
    variants.push({ id, extra: false, needs: off, cond: `LENS_ID == ${id}` });
  });
  const maxSlots = Math.max(...variants.map(v => v.needs.slots));
  variants.forEach(v => { v.cfg = flareRasterConfig(lenses[v.id].M, settings, v.needs, maxSlots); });
  const data = lenses.map((l, id) => {
    // the cull pass reads the triangle counts from the zones, in place of the flag that says they are valid
    const zones = l.M.zones.slice();
    zoneTris[id].forEach((n, z) => { zones[z * 8 + 4] = n; });
    const ex = buildFlareExport({ ...l.M, zones }, degree, precision, l.name);
    if (ex.height > FLARE_MAX_TEX_HEIGHT) throw new Error(`the data texture of ${l.name} would be ${ex.height} rows (limit ${FLARE_MAX_TEX_HEIGHT}): keep fewer ghosts`);
    return { name: l.name, summary: l.summary, ...ex, texPath: `flare/flare_data_${id}_${precision}.bin` };
  });
  const cfg = variants[0].cfg;
  const list = flareSettingList(lenses, settings, precision);
  const json = {
    precision,
    settings: { degree, grid: settings.grid, sunMode: settings.sunMode, resDiv: settings.resDiv },
    lenses: data.map((l, id) => {
      const { fit, M } = lenses[id];
      // rMin: what f16 textures have no room for
      const rMin = precision === 'f16' ? { rMin: Array.from({ length: M.NUM_GHOSTS * M.NUM_ZONES }, (_, z) => +M.zones[z * 8 + 5].toPrecision(5)) } : {};
      return { id, ...(fit ? { fit: { ...fit, ...rMin } } : {}), ...l.manifest, texture: { file: l.texPath, ...l.manifest.texture } };
    }),
  };
  const files = [
    ...data.map(l => [l.texPath, new Uint8Array(l.bin)]),
    ['lib/flare/settings.glsl', flareSettingsGlsl(cfg, list)],
    ['lib/flare/flare_data.glsl', flareGlsl(data, precision, data[0].width)],
    ['lib/flare/flare_data.json', JSON.stringify(json, (k, v) => (k === 'rMin' ? v.join(' ') : v), 2)],
    ['lib/flare/flare_raster.glsl', flareRasterGlsl(variants)],
    ['lib/flare/flare_upsample.glsl', flareUpsampleGlsl(cfg)],
    ...flareStubs(variants),
    ['lang/en_us.lang', flareLang(list)],
    ['flare_shaders.properties', flareProperties(data, variants, list, precision)],
    ['README.txt', flareReadme(data, variants)],
  ];
  // memory: GPU bytes (buffers and data) with each lens selected, its extra wavelengths as exported
  const memory = lenses.map((l, id) => flareBufferBytes(variants.find(v => v.id === id && (!v.extra || l.xwave !== false)).cfg) + data[id].bin.byteLength);
  return { files, cfg, memory };
}
