// ===========================================================================
// main.js — UI, camera, WebGPU setup, lens loading, per-frame scatter + display.
// Optics/fitting lives in optics.js, WGSL in shaders.js.
// ===========================================================================
const $ = id => document.getElementById(id);
const getVal = id => +$(id).value;

const DEFAULT_LENS = 0;
const MC_FOV_DEG = 70;            // Minecraft's default vertical field of view
const MAX_JITTER_PASSES = 16;
const PARAM_BYTES = 144;          // 9 x vec4f
const PARAM_STRIDE = 256;         // dynamic-offset alignment: one param block per Hullin pass
const ACC_MAX_FRAMES = 1023;      // history window (running average, then exponential)
const SUN_ANGULAR_RADIUS = 0.0047; // rad
const DENOISE_RADIUS = 2;
const GRID_MAX = 64;               // largest Hullin grid (cells per side)
const TILE_LIST_CAP = 1 << 23;     // gather rasterizer: max (primitive, tile) pairs per pass
const PRIM_CAP = 1 << 19;          // gather rasterizer: max primitives (triangles / splats) per pass
const PRIM_BYTES = 10 * 16;        // one primitive record (TRI_VEC4 vec4f)
const MIN_GHOST_SAMPLES = 256;     // smallest and largest per-channel sample count of a budgeted ghost
const MAX_GHOST_SAMPLES = 1 << 20;

// ---------------------------------------------------------------------------
// UI
// ---------------------------------------------------------------------------
// [id, label, min, max, step, default]  (iris / iso ranges are set per lens)
const SLIDERS = [
  ['deg', 'Polynomial degree (polynomial methods)', 1, 5, 1, 5],
  ['spp', 'log2 samples per ghost and channel (fixed budget)', 10, 20, 1, 15],
  ['spx', 'log2 samples per ghost pixel (sized budget)', -2, 8, 0.5, 3],
  ['iris', 'Iris radius (mm)', 1, 30, 0.25, 9],
  ['bround', 'Blade roundness (0 = straight blades, 1 = circle)', 0, 1, 0.02, 0],
  ['sun', 'Sun size', 0, 8, 0.1, 1],
  ['expo', 'Exposure (log10)', 3, 8, 0.05, 5.85],
  ['keep', 'Keep brightest ghosts (%)', 1, 100, 1, 50],
  ['vis', 'Hide ghosts dimmer than (display level /255)', 0, 8, 0.05, 0.5],
  ['wgap', 'Colour gap before a subdividing wavelengths (sun widths)', 0.25, 10, 0.25, 1.5],
  ['iso', 'Isolate ghost (-1 = all, 0 = brightest)', -1, 100, 1, -1],
  ['grid', 'Sparse grid cells per side', 8, GRID_MAX, 4, 24],
  ['hjit', 'Grid sun-jitter passes per frame (multi-pass)', 1, MAX_JITTER_PASSES, 1, 1],
  ['az', 'Sun azimuth', -0.6, 0.6, 0.01, 0.1],
  ['el', 'Sun elevation', -0.15, 0.6, 0.01, 0.12],
];

$('sl').innerHTML = SLIDERS.map(([id, label, min, max, step, val]) =>
  `<label><span>${label}<b id="v_${id}">${val}</b></span>` +
  `<input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}"></label>` +
  (id === 'iso' ? '<button id="exclude" title="Leaves this ghost out of the exported pack (it stays visible here). Every lens fitted in this visit has its own list; the export popup can clear it" disabled>Exclude isolated ghost from export</button>' : '')
).join('');

function updateLabel(id) {
  const v = getVal(id);
  $('v_' + id).textContent = id === 'spp' ? ((2 ** v) >> 10) + 'k' : id === 'spx' ? (2 ** v).toPrecision(2) : String(+v.toFixed(2));
}
for (const [id] of SLIDERS) {
  $(id).oninput = () => updateLabel(id);
  updateLabel(id);
}

// Culling by rank changes which ghosts live on the GPU, so it is applied when the slider is released
// (each fit of this visit remembers its own share, see exportUI.js)
$('keep').onchange = () => {
  if (appliedFit) sessionFitSet(appliedFit, { keep: getVal('keep') });
  applyGhostKeep();
};
// Extra wavelengths are switched on and off per lens: each fit remembers it, like its ghost share
$('xwave').onchange = () => { if (appliedFit) sessionFitSet(appliedFit, { xwave: $('xwave').checked }); };
$('grid').addEventListener('input', () => ensureVertBuffer());

$('title').onclick = () => $('settings').classList.toggle('hidden');

// ---------------------------------------------------------------------------
// Camera
// ---------------------------------------------------------------------------
let yaw = 0, pitch = 0.05;
const camPos = [0, 1.7, 0];
const keys = {};
const canvas = $('c');
let dragging = false;
let cam;

canvas.onpointerdown = e => { dragging = true; canvas.setPointerCapture(e.pointerId); };
canvas.onpointerup = () => { dragging = false; };
canvas.onpointermove = e => {
  if (!dragging) return;
  yaw += e.movementX * 0.0015;
  pitch = Math.max(-1.4, Math.min(1.4, pitch - e.movementY * 0.0015));
};
addEventListener('keydown', e => { keys[e.key.toLowerCase()] = 1; });
addEventListener('keyup', e => { keys[e.key.toLowerCase()] = 0; });

const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const smoothstep = (a, b, x) => {
  const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

function updateCamera() {
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const forward = [sy * cp, sp, cy * cp];
  const right = [cy, 0, -sy];
  const up = cross(forward, right);

  const az = getVal('az'), el = getVal('el');
  const sun = [Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)];

  const speed = 0.08;
  if (keys.w) { camPos[0] += sy * speed; camPos[2] += cy * speed; }
  if (keys.s) { camPos[0] -= sy * speed; camPos[2] -= cy * speed; }
  if (keys.d) { camPos[0] += cy * speed; camPos[2] -= sy * speed; }
  if (keys.a) { camPos[0] -= cy * speed; camPos[2] += sy * speed; }

  cam = {
    forward, right, up, sun,
    lightDir: [-dot(sun, right), -dot(sun, up), dot(sun, forward)],   // light in lens space
    sunRad: Math.max(SUN_ANGULAR_RADIUS * getVal('sun'), 0.003),
  };
}

// ---------------------------------------------------------------------------
// GPU state
// ---------------------------------------------------------------------------
let device, ctx, canvasFormat;
let computeBGL, hwBGL, binBGL;
let csPipeline, gvPipeline, resolvePipeline, hwPipeline, renderPipeline;
let computeLayout, computeExt = false;   // the trace kernels come in two variants (see shaders.js, buildCsSource)
let binScanPipeline, binFillPipeline, gatherPipeline, pyramidPipeline, primBuildPipeline;
let primBuffer;
let nodeBuffer, levelUniform;
let paramBuffers = [], renderUniform;
let width = 0, height = 0, pixelScale = 1;
let gScale = 1, gw = 0, gh = 0;     // ghost buffer: gScale image pixels per ghost pixel, gw x gh ghost pixels
let accBuffers = [], histBuffers = [], dummyTarget, dummyView;
let tileCountBuffer, tileOffsetBuffer, tileListBuffer, numTiles = 0;
let gatherArgsBuffer;         // indirect dispatch size of the gather pass, copied from tileOffsetBuffer
let lensBuffer, stepBuffer, zoneBuffer, coefBuffer, ghostListBuffer, vertBuffer;
let computeBindGroups = [], hwBindGroups = [], binBindGroups = [], renderBindGroup;

let M = null;                 // model on the GPU: the brightest `keep` % of the ghosts of fullModel (optics.js)
let fullModel = null;         // fitted model with every ghost that can reach the sensor
let vertCapGrid = 0, vertCapCount = 0;   // grid size and number of grids the Hullin vertex buffer was allocated for
let lensIndex = DEFAULT_LENS;
let isBusy = true;            // true while loading a lens or benchmarking
let frameCount = 0, lastFpsTime = performance.now();
let accFrames = 0, accSeed = 0, lastSignature = '';

function createBufferWithData(arr, usage) {
  const buf = device.createBuffer({ size: Math.max(16, arr.byteLength), usage: usage | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(buf, 0, arr);
  return buf;
}

async function checkShader(module, name) {
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter(m => m.type === 'error');
  if (errors.length) {
    throw new Error(`${name} shader: ` + errors.slice(0, 3).map(m => `line ${m.lineNum}: ${m.message}`).join(' | '));
  }
}

function rebuildBindGroups() {
  if (!M || !width || !vertBuffer) return;
  const bind = (layout, entries) => device.createBindGroup({
    layout,
    entries: entries.map((resource, binding) => ({ binding, resource })),
  });
  const param = i => ({ buffer: paramBuffers[i], size: PARAM_BYTES });
  const buf = buffer => ({ buffer });

  computeBindGroups = [0, 1].map(i => bind(computeBGL, [
    param(i), buf(lensBuffer), buf(stepBuffer), buf(zoneBuffer), buf(coefBuffer),
    buf(accBuffers[i]), buf(vertBuffer), buf(histBuffers[i]), buf(ghostListBuffer),
  ]));
  binBindGroups = [0, 1].map(i => device.createBindGroup({
    layout: binBGL,
    entries: [[0, param(i)], [5, buf(accBuffers[i])], [6, buf(vertBuffer)], [8, buf(ghostListBuffer)],
      [9, buf(tileCountBuffer)], [10, buf(tileOffsetBuffer)], [11, buf(tileListBuffer)],
      [12, buf(nodeBuffer)], [13, { buffer: levelUniform, size: 16 }], [14, buf(primBuffer)]]
      .map(([binding, resource]) => ({ binding, resource })),
  }));
  if (hwPipeline) {
    hwBindGroups = [0, 1].map(i => bind(hwBGL, [param(i), buf(vertBuffer), buf(accBuffers[i]), buf(ghostListBuffer)]));
  }
  renderBindGroup = bind(renderPipeline.getBindGroupLayout(0), [buf(renderUniform), buf(histBuffers[0]), buf(histBuffers[1])]);
}

// Half diagonal of the displayed image on the sensor (mm)
const sensorRadiusMm = () => Math.hypot(width, height) / (2 * pixelScale);

// The exported fit is made for an image of EXPORT_ASPECT (optics.js), whatever the window shape, so the fit region
// covers at least that half diagonal. Narrower images are covered too; wider ones need a refit.
const EXPORT_RADIUS_MM = Math.hypot(1, EXPORT_ASPECT) * SENSOR_HEIGHT / 2;
const fitRadiusMm = () => Math.max(sensorRadiusMm(), EXPORT_RADIUS_MM);

function resize() {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  width = Math.min(Math.round(innerWidth * dpr), 1280);
  height = Math.max(2, Math.round(width * innerHeight / innerWidth));
  canvas.width = width;
  canvas.height = height;
  pixelScale = height / SENSOR_HEIGHT;

  allocGhostBuffers();
  // Gather rasterizer tiles: counts + fill cursors, and the prefix-summed offsets
  [tileCountBuffer, tileOffsetBuffer].forEach(b => b && b.destroy());
  numTiles = Math.ceil(width / GATHER_TILE) * Math.ceil(height / GATHER_TILE);
  tileCountBuffer = device.createBuffer({ size: numTiles * 8 + 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  // ... then the gather's dispatch size and its work items: at most one per tile plus one per full chunk (binScan)
  tileOffsetBuffer = device.createBuffer({ size: (numTiles + 1 + GATHER_ARGS + numTiles + TILE_LIST_CAP / GATHER_CHUNK) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

  accFrames = 0;
  rebuildBindGroups();
  updateRefitButton();   // a wider window than the one the fit was made for needs a refit
}

// The flare is accumulated in a buffer of 1/gScale of the image resolution; the display reconstructs it
function allocGhostBuffers() {
  gScale = getVal('gres');
  gw = Math.ceil(width / gScale);
  gh = Math.ceil(height / gScale);
  [...accBuffers, ...histBuffers].forEach(b => b.destroy());
  accBuffers = [0, 1].map(() => device.createBuffer({ size: gw * gh * 12, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC }));
  histBuffers = [0, 1].map(() => device.createBuffer({ size: gw * gh * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }));
  if (dummyTarget) dummyTarget.destroy();
  dummyTarget = device.createTexture({ size: [gw, gh], format: 'r8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT });
  dummyView = dummyTarget.createView();
}
$('gres').onchange = () => {
  if (!device || !width) return;
  allocGhostBuffers();
  accFrames = 0;
  rebuildBindGroups();
};

// The polynomial fit only covers a region of interest on the sensor (see optics.js)
const fitRoiMm = () => Math.max(MIN_ROI_MM, fitRadiusMm() * ROI_PER_IMAGE_RADIUS);
const needsRefit = () => fullModel && fullModel.roi < fitRoiMm() - 0.5;

// Everything the fit depends on, as the controls show it now (or for lens `index`). The zone fields only count with
// manual zones: with automatic ones the inputs only display the fitted layout.
function fitConfig(index = getVal('lensSel')) {
  const auto = $('zauto').checked, coat = $('coat').value;
  return {
    lens: pbrtDatStrings[index],
    fov70: $('fov70').checked, ch5: $('ch5').checked, abbe: $('abbe').checked,
    coat, coatCustom: coat === 'custom' ? $('coatCustom').value.trim() : '',
    zauto: auto, zmax: auto ? 0 : getVal('zmax'), zcount: auto ? 0 : getVal('zcount'),
  };
}
// The configuration of the fit that is on the GPU, and the default one (the only one that is cached, see fitCache.js)
let appliedFit = null;
const DEFAULT_FIT_JSON = JSON.stringify({
  lens: pbrtDatStrings[DEFAULT_LENS], fov70: true, ch5: false, abbe: true,
  coat: 'single', coatCustom: '', zauto: true, zmax: 0, zcount: 0,
});

// Changes that need a refit are not applied when they are made: the Refit button applies them all at once
const FIT_CHANGE_NAMES = { lens: 'lens', fov70: '70° FOV scaling', ch5: 'wavelengths', abbe: 'Abbe numbers', coat: 'coating', coatCustom: 'coating',
  zauto: 'zones', zmax: 'zones', zcount: 'zones' };
function pendingChanges() {
  if (!appliedFit) return [];
  const now = fitConfig(), names = new Set();
  Object.keys(now).forEach(k => { if (now[k] !== appliedFit[k]) names.add(FIT_CHANGE_NAMES[k]); });
  if (needsRefit()) names.add('window size');
  // a fit from an imported pack has only the ghosts and the polynomial degree that were exported
  const pack = fullModel && fullModel.imported;
  if (pack && getVal('keep') / 100 * pack.total > fullModel.ranking.length) names.add('ghosts that are not in the pack');
  if (pack && getVal('deg') !== pack.degree) names.add('polynomial degree');
  return [...names];
}
function updateRefitButton() {
  const btn = $('refit'), names = pendingChanges();
  const imported = !!(fullModel && fullModel.imported);
  btn.disabled = isBusy || !(names.length || imported);
  btn.classList.toggle('pending', names.length > 0);
  btn.textContent = names.length ? 'Refit to apply: ' + names.join(', ') : imported ? 'Refit (replaces the imported fit)' : 'Refit (nothing to apply)';
}

// ---------------------------------------------------------------------------
// Lens loading: parse -> fit (CPU) -> upload
// ---------------------------------------------------------------------------
// Trace kernels for the model: the extended variant (bigger workgroup tables) only for lenses that need it. The other
// passes do not use those tables, so only these three pipelines change.
function setComputeVariant(ext) {
  if (!device || !computeLayout || ext === computeExt) return;
  const module = device.createShaderModule({ code: ext ? CS_SOURCE_EXT : CS_SOURCE });
  [csPipeline, gvPipeline, resolvePipeline] = ['cs', 'gv', 'resolve'].map(entryPoint =>
    device.createComputePipeline({ label: entryPoint, layout: computeLayout, compute: { module, entryPoint } }));
  computeExt = ext;
}

function uploadModel(model) {
  [lensBuffer, stepBuffer, zoneBuffer, coefBuffer, ghostListBuffer].forEach(b => b && b.destroy());

  // surfaces (3 vec4f each: geometry, the index of channels 0..3, [index of channel 4, coating lambda0, index of the
  // middle channel, -]), then the multilayer coating table (coating mode 2; see optics.js)
  const lensData = new Float32Array(model.NUM_SURFACES * 12 + (model.coatLUT ? model.coatLUT.length : 0));
  if (model.coatLUT) lensData.set(model.coatLUT, model.NUM_SURFACES * 12);
  model.LENS.forEach((s, k) => {
    const n = c => (c < model.NCH ? model.IOR[c][k] : 0);
    lensData.set([
      model.Z_POS[k], s[0], s[3], k === model.IRIS_IDX ? 1 : 0,
      n(0), n(1), n(2), n(3),
      n(4), model.coatLambda0[k], model.IOR[model.GCH][k], 0,
    ], k * 12);
  });
  const stride = model.STEP_STRIDE;
  const stepData = new Uint32Array(model.NUM_GHOSTS * stride);
  model.GHOST_STEPS.forEach((seq, g) => {
    stepData[g * stride] = seq.length;
    stepData.set(seq, g * stride + 1);
  });
  setComputeVariant(model.EXT);

  const STORAGE = GPUBufferUsage.STORAGE;
  lensBuffer = createBufferWithData(lensData, STORAGE);
  stepBuffer = createBufferWithData(stepData, STORAGE);
  zoneBuffer = createBufferWithData(model.zones, STORAGE);
  coefBuffer = createBufferWithData(model.coefs, STORAGE);
  ghostListBuffer = device.createBuffer({ size: Math.max(16, model.NUM_GHOSTS * MAX_WAVES * 20), usage: STORAGE | GPUBufferUsage.COPY_DST });   // five words per ghost and wave (see shaders.js)
  vertCapGrid = 0;
  ensureVertBuffer(model);
}

// Sun-blur pyramid over the grid cells (see shaders.js): levels 1..numLevels, 2 vec4f per node
const levelSize = (N, l) => (N + (1 << l) - 1) >> l;
const numLevels = N => { let l = 0; while (levelSize(N, l) > 1) l++; return l; };
const nodesPerGrid = N => { let n = 0; for (let l = 1; l <= numLevels(N); l++) n += levelSize(N, l) ** 2; return n; };

// Number of wavelengths of every kept ghost (waves.js) with the current settings; returns whether it has changed
function updateWaves(model) {
  const opts = { max: $('xwave').checked ? getVal('wmax') : 3, limit: getVal('wgap'), sunScale: getVal('sun'), exposure: 10 ** getVal('expo') };
  const key = Object.values(opts).join();
  if (model.waveKey === key) return false;
  model.waveKey = key;
  model.waves = Uint8Array.from({ length: model.NUM_GHOSTS }, (_, g) => ghostWaves(model, g, opts));
  model.waveTotal = model.waves.reduce((a, b) => a + b, 0);
  return true;
}

// Hullin grid vertices: VERT_VEC4 vec4f for every (ghost, wave, grid vertex). The buffer is
// sized for the current grid setting (and grown on demand), and the grid slider is limited so
// that it never exceeds what the device can bind.
function ensureVertBuffer(model = M) {
  if (!model || !device) return;
  updateWaves(model);
  const count = Math.max(1, model.waveTotal);
  const limit = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
  const bytesPerVertex = count * VERT_VEC4 * 16;
  const maxGrid = Math.max(8, Math.min(GRID_MAX, Math.floor(Math.sqrt(limit / bytesPerVertex)) - 1));
  const gridEl = $('grid');
  gridEl.max = maxGrid;
  if (+gridEl.value > maxGrid) { gridEl.value = maxGrid; updateLabel('grid'); }

  const want = Math.min(maxGrid, Math.ceil(+gridEl.value / 8) * 8);
  if (vertBuffer && want <= vertCapGrid && count <= vertCapCount) return;
  if (vertBuffer) vertBuffer.destroy();
  vertCapGrid = want;
  vertCapCount = count;
  vertBuffer = device.createBuffer({ size: bytesPerVertex * (want + 1) ** 2, usage: GPUBufferUsage.STORAGE });
  if (nodeBuffer) nodeBuffer.destroy();
  nodeBuffer = device.createBuffer({ size: count * nodesPerGrid(want) * 32, usage: GPUBufferUsage.STORAGE });
  rebuildBindGroups();
}

function configureSlidersForLens(model) {
  const irisMax = model.LENS[model.IRIS_IDX][3];
  const set = (id, min, max, step, value) => {
    const el = $(id);
    el.min = min; el.max = max; el.step = step; el.value = value;
    updateLabel(id);
  };
  set('iris', +(irisMax * 0.1).toFixed(3), irisMax, +(irisMax / 200).toFixed(3), +(irisMax * 0.7).toFixed(3));
  set('iso', -1, model.NUM_GHOSTS - 1, 1, -1);
}

// Upload the brightest `keep` % of the fitted ghosts (brightest first, so isolate index 0 is the brightest)
function applyGhostKeep() {
  if (!fullModel) return;
  M = keptGhosts(fullModel, getVal('keep'));
  uploadModel(M);
  const iso = $('iso');
  iso.max = Math.max(-1, M.NUM_GHOSTS - 1);
  if (+iso.value > +iso.max) iso.value = iso.max;
  updateLabel('iso');
  updateExcludeButton();
  accFrames = 0;
  rebuildBindGroups();
}

// Zone layout of the fit: automatic (follows the lens) or the user's maximum angle and zone count
const zoneOptions = () => ({ auto: $('zauto').checked, maxDeg: getVal('zmax'), count: getVal('zcount') });
function setFitControlsDisabled(disabled) {
  ['lensSel', 'coat', 'coatCustom', 'zauto', 'fov70', 'ch5', 'abbe', 'refit'].forEach(id => { $(id).disabled = disabled; });
  ['zmax', 'zcount'].forEach(id => { $(id).disabled = disabled || $('zauto').checked; });
}
// Show the zone layout of the fitted model
function syncZoneInputs(model) {
  $('zmax').value = +(model.MAX_ZONE_ANGLE * 180 / Math.PI).toFixed(2);
  $('zcount').value = model.BASE_ZONES;
}

// Progress popup of the lens fit: the zone search takes the first ZONE_SHARE of the bar, the per-ghost fits the rest
const ZONE_SHARE = 0.3;
function showFitProgress(title) {
  $('fitTitle').textContent = title;
  setFitProgress(0, 'Preparing');
  $('fitPopup').classList.add('show');
  // let it paint before the page gets busy (a hidden tab does not paint: do not wait for it there)
  return document.hidden ? Promise.resolve() : new Promise(r => requestAnimationFrame(() => setTimeout(r)));
}
function setFitProgress(frac, stage) {
  const f = Math.max(0, Math.min(1, frac));
  $('fitFill').style.width = (f * 100).toFixed(1) + '%';
  $('fitPct').textContent = Math.round(f * 100) + '%';
  $('fitStage').textContent = stage;
}
const hideFitProgress = () => $('fitPopup').classList.remove('show');

// fit: a fitted model for the configuration of the controls, to use as it is. refit: do not reuse an imported fit
async function loadLens(index, { fit = null, refit = false } = {}) {
  isBusy = true;
  setFitControlsDisabled(true);
  updateRefitButton();
  try {
    const label = lensLabel(pbrtDatStrings[index], index);
    const config = fitConfig(index), roi = fitRoiMm();
    // a fit of this visit (exportUI.js), else for the default configuration the stored one (fitCache.js)
    let held = fit || sessionFitLoad(config, roi);
    if (refit && held && held.imported) held = null;
    const cacheKey = !held && JSON.stringify(config) === DEFAULT_FIT_JSON ? DEFAULT_FIT_JSON : null;
    const cached = cacheKey ? await fitCacheLoad(cacheKey, roi) : null;
    const model = held || buildConfigModel(config, index);
    if (!held) selectCoating(model, config);
    if (held || (cached && applyCachedFit(model, cached))) {
      model.fitCached = true;
    } else {
      await showFitProgress(`Fitting ${label}`);
      setFitProgress(0, 'Searching ghost zones');
      await fitGhostsInWorkers(model, (done, total, what) => {
        if (what === 'zone') setFitProgress(ZONE_SHARE * done / total, `Searching zone ${done}/${total}`);
        else setFitProgress(ZONE_SHARE + (1 - ZONE_SHARE) * done / total, `Fitted ghost ${done}/${total}`);
        $('info').textContent = `Fitting ${label}\n` + (what === 'zone' ? `searching zone ${done}/${total}` : `ghost ${done}/${total}`);
      }, { roi: fitRadiusMm(), zones: zoneOptions() });
      setFitProgress(1, 'Uploading');
      if (cacheKey) fitCacheSave(cacheKey, model);   // in the background
    }
    const own = sessionFitSave(config, model, getVal('keep'));
    $('keep').value = own.keep;
    $('xwave').checked = own.xwave;
    updateLabel('keep');
    fullModel = model;
    lensIndex = index;
    appliedFit = config;
    $('lensSel').value = index;
    syncZoneInputs(model);
    configureSlidersForLens(model);
    applyGhostKeep();
  } catch (e) {
    hideFitProgress();
    $('info').textContent = 'Lens load failed: ' + e.message;
    console.error(e);
    $('lensSel').value = lensIndex;
    isBusy = !fullModel;
    setFitControlsDisabled(false);
    updateRefitButton();
    return;
  }
  hideFitProgress();
  setFitControlsDisabled(false);
  isBusy = false;
  updateRefitButton();
}

// ---------------------------------------------------------------------------
// Per-frame scatter
// ---------------------------------------------------------------------------
// Chooses which ghosts to simulate and uploads their indices.
function prepareFrame() {
  updateCamera();
  if (updateWaves(M)) ensureVertBuffer();
  const fade = smoothstep(-0.03, 0.03, cam.sun[1]);

  // Visibility cut: a ghost is hidden when its brighter parts stay below `vis` display levels.
  // Displayed value = 1 - exp(-pixel * exposure), pixel = flux density * fade / pixelScale^2.
  const level = getVal('vis') / 255;
  const minScore = level > 0 ? (-Math.log1p(-level) / 10 ** getVal('expo')) * pixelScale * pixelScale / Math.max(fade, 1e-6) : 0;

  const list = activeGhosts(M, cam.lightDir, SUN_ANGULAR_RADIUS * getVal('sun'), sensorRadiusMm(), getVal('iso'), minScore);
  // Sample budget of the splatter: every ghost gets N samples per wavelength (a multiple of 64), either a fixed
  // number or one that minimises the error of the tone-mapped image. Samples are uniform over the pupil, so a
  // pixel of value v (flux per pixel x exposure) gets samples in proportion to v and its tone error is
  // exp(-v) * sqrt(v * F / N) for a ghost of flux F. The optimum over all ghosts is N ~ A * (v e^-v)^(2/3)
  // (A the pixels the ghost covers, v its mean pixel value): large dim ghosts and saturated ones need few.
  // A ghost with more than the fitted wavelengths shares the samples of those among them.
  const grids = list.reduce((sum, g) => sum + M.waves[g], 0);
  const table = new Uint32Array(grids * 5), gains = new Float32Array(table.buffer);   // (layout: see shaders.js)
  const theta = Math.acos(Math.max(-1, Math.min(1, cam.lightDir[2])));
  const budget = $('adapt').checked, cap = budget ? MAX_GHOST_SAMPLES : 2 ** getVal('spp'), perPx = 2 ** getVal('spx');
  const sunRad = SUN_ANGULAR_RADIUS * getVal('sun'), deg = getVal('deg'), expo = 10 ** getVal('expo');
  const irisFrac = Math.min(1, getVal('iris') / M.LENS[M.IRIS_IDX][3]) ** 2;
  const px2 = gScale * gScale;
  let workgroups = 0, k = 0;
  for (let i = 0; i < list.length; i++) {
    let n = cap;
    if (budget) {
      const [area, flux] = ghostFootprint(M, list[i], cam.lightDir, sunRad, deg, pixelScale);
      const px = Math.max(area, 1);
      const v = flux * irisFrac * fade * expo / px;
      const need = perPx * (px / px2) * Math.max(0.01, v * Math.exp(-v)) ** (2 / 3);
      n = Math.min(cap, Math.max(MIN_GHOST_SAMPLES, Math.ceil(need / 64) * 64));
    }
    const nw = M.waves[list[i]];
    n = Math.ceil(n * M.NCH / nw / 64) * 64;
    const tint = ghostTint(M, list[i], theta);
    for (let w = 0; w < nw; w++, k++) {
      workgroups += n / 64;
      table[k] = list[i] | (WAVE_FIRST[nw] + w) << 16;
      table[grids + k] = workgroups;
      const g = gridColour(tint, WAVE_FIRST[nw] + w);
      table[grids * 2 + k] = g.colour;
      gains[grids * 3 + k] = g.fit;
      gains[grids * 4 + k] = g.traced;
    }
  }
  if (list.length) device.queue.writeBuffer(ghostListBuffer, 0, table);
  return { count: list.length, grids, key: list.map(g => g * 8 + M.waves[g]).join(), fade, seed: 0, accFrames: 0, workgroups };
}

// The flare is accumulated in 32-bit fixed point (no float atomics). The scale is chosen so that the
// largest value is the one the display saturates at (v x exposure = FIXED_POINT_WHITE), which gives the
// finest steps that still show: a dim ghost at a high exposure would get only a few levels (and single
// samples would round to zero) with a scale fixed for the brightest ghosts.
const FIXED_POINT_WHITE = 12;
// (a ghost pixel holds the flux of gScale^2 image pixels until the resolve pass)
const fixedPointScale = () => Math.max(1e8, 4.0e9 / FIXED_POINT_WHITE * 10 ** getVal('expo') / (gScale * gScale));
function packParams(method, jitterIdx, passes, frame, sunMode) {
  return new Float32Array([
    ...cam.lightDir, SUN_ANGULAR_RADIUS * getVal('sun'),
    method === 1 || method === 3 ? 1 : 0, isGrid(method) ? getVal('grid') : getVal('deg'), 2 ** getVal('spp'), M.PUPIL_RADIUS,
    getVal('iris'), getVal('blades'), gw, gh,
    pixelScale / gScale, frame.seed, frame.grids, getVal('deg'),
    M.D_THETA, M.NUM_ZONES, M.Z_SENSOR, frame.fade / passes,
    M.NUM_SURFACES, jitterIdx, passes, M.coatMode,
    frame.accFrames, M.maskBase, sunMode, fixedPointScale(),
    TILE_LIST_CAP, M.sunJBase, PRIM_CAP, gScale,
    M.NCH, getVal('bround'), 0, 0,
  ]);
}

// ---- Per-pass GPU timing (only where the device offers timestamp queries) ----------------------
let profile = null;
const passName = pipeline => pipeline.label || '?';

// Mean GPU time of every compute pass of a frame, summed per pass name: [[name, ms], ...]
async function profilePasses(method, sunMode, n = 30) {
  if (!device.features.has('timestamp-query')) return null;
  const frame = prepareFrame();
  const max = 64;
  const set = device.createQuerySet({ type: 'timestamp', count: max * 2 });
  const resolveBuf = device.createBuffer({ size: max * 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const readBuf = device.createBuffer({ size: max * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const sums = new Map();
  let total = 0;
  for (let it = 0; it < n + 3; it++) {
    profile = { set, n: 0, max, labels: [] };
    const enc = device.createCommandEncoder();
    encodeScatter(enc, 0, method, false, frame, sunMode);
    const used = profile.n, labels = profile.labels;
    profile = null;
    enc.resolveQuerySet(set, 0, used * 2, resolveBuf, 0);
    enc.copyBufferToBuffer(resolveBuf, 0, readBuf, 0, used * 16);
    device.queue.submit([enc.finish()]);
    await readBuf.mapAsync(GPUMapMode.READ);
    const t = new BigUint64Array(readBuf.getMappedRange().slice(0));
    readBuf.unmap();
    if (it < 3) continue;
    for (let i = 0; i < used; i++) {
      const ms = Number(t[2 * i + 1] - t[2 * i]) / 1e6;
      sums.set(labels[i], (sums.get(labels[i]) ?? 0) + ms / n);
      total += ms / n;
    }
  }
  set.destroy(); resolveBuf.destroy(); readBuf.destroy();
  return [...sums.entries(), ['total', total]];
}

// Sparse ray grid methods: 2 = traced vertices (Hullin 2011), 3 = polynomial vertices
const isGrid = method => method === 2 || method === 3;

// method: 0 exact ray trace, 1 polynomial, 2 sparse grid (traced), 3 sparse grid (polynomial).
// useHw selects the hardware raster for the grid methods (otherwise the compute gather).
// sunMode (grid only): 0 = jitter the light per pass (re-evaluate), 1 = single pass with offset rays
function encodeScatter(encoder, bufIdx, method, useHw, frame, sunMode = getVal('sunmode')) {
  encoder.clearBuffer(accBuffers[bufIdx]);

  const hasSun = isGrid(method) && SUN_ANGULAR_RADIUS * getVal('sun') > 0;
  const singlePass = hasSun && sunMode > 0;
  if (singlePass) useHw = false;                       // the single-pass rasterizer is the compute one
  const jitter = hasSun && !singlePass;
  const passes = jitter ? Math.min(getVal('hjit'), MAX_JITTER_PASSES) : 1;
  const slots = isGrid(method) ? passes : 1;
  for (let k = 0; k < slots; k++) {
    device.queue.writeBuffer(paramBuffers[bufIdx], k * PARAM_STRIDE, packParams(method, frame.seed * passes + k, passes, frame, singlePass ? sunMode : 0));
  }

  const dispatchGroups = (pipeline, gx, gy, slot, groups = computeBindGroups, level = 0) => {
    const desc = {};
    if (profile && profile.n < profile.max) {   // GPU timestamps around this pass (see profilePasses)
      const i = profile.n++;
      profile.labels.push(passName(pipeline));
      desc.timestampWrites = { querySet: profile.set, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 };
    }
    const pass = encoder.beginComputePass(desc);
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, groups[bufIdx], groups === binBindGroups ? [slot * PARAM_STRIDE, level * 256] : [slot * PARAM_STRIDE]);
    if (gx === null) pass.dispatchWorkgroupsIndirect(gatherArgsBuffer, 0);
    else pass.dispatchWorkgroups(gx, gy);
    pass.end();
  };
  const dispatch = (pipeline, threads, slot, groups, level) => {
    const n = Math.ceil(threads / 64);
    const gx = Math.min(n, 65535);
    dispatchGroups(pipeline, gx, Math.ceil(n / gx), slot, groups, level);
  };

  const n = frame.grids;
  if (n > 0) {
    if (isGrid(method)) {
      const grid = getVal('grid');
      const numTris = n * grid * grid * 2;
      for (let k = 0; k < passes; k++) {
        dispatch(gvPipeline, n * (grid + 1) ** 2, k);
        if (useHw && hwPipeline) {
          const pass = encoder.beginRenderPass({
            colorAttachments: [{ view: dummyView, loadOp: 'clear', storeOp: 'discard', clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
          });
          pass.setPipeline(hwPipeline);
          pass.setBindGroup(0, hwBindGroups[bufIdx], [k * PARAM_STRIDE]);
          pass.draw(n * grid * grid * 2 * 3);
          pass.end();
        } else {
          // Single-pass sun blur: energy pyramid for the level-of-detail splats
          if (singlePass) {
            dispatchGroups(pyramidPipeline, n, 1, k, binBindGroups);   // one workgroup per grid: all levels, then the cell flags
          }
          // Gather: build records and count per tile -> prefix sum -> fill -> one workgroup per tile and chunk of its list
          encoder.clearBuffer(tileCountBuffer);
          dispatch(primBuildPipeline, numTris, k, binBindGroups);
          dispatchGroups(binScanPipeline, 1, 1, k, binBindGroups);
          dispatch(binFillPipeline, numTris, k, binBindGroups);
          const tiles = Math.ceil(gw / GATHER_TILE) * Math.ceil(gh / GATHER_TILE);
          encoder.copyBufferToBuffer(tileOffsetBuffer, (tiles + 1) * 4, gatherArgsBuffer, 0, GATHER_ARGS * 4);
          dispatchGroups(gatherPipeline, null, null, k, binBindGroups);   // indirect
        }
      }
    } else {
      dispatch(csPipeline, frame.workgroups * 64, 0);
    }
  }
  dispatch(resolvePipeline, gw * gh, 0);   // fold into the (optionally accumulated) history
}

// Everything that changes the flare image (display-only settings are excluded).
function stateSignature(ghostKey) {
  const ids = ['method', 'view', 'raster', 'sunmode', 'blades', 'bround', 'deg', 'spp', 'spx', 'gres', 'iris', 'sun', 'iso', 'grid', 'hjit', 'keep', 'wmax', 'wgap'];
  return JSON.stringify([cam.lightDir.map(v => +v.toFixed(5)), ids.map(getVal), $('adapt').checked, lensIndex, appliedFit ? appliedFit.coat : '', ghostKey]);
}

function renderFrame() {
  requestAnimationFrame(renderFrame);
  if (isBusy || !M) return;

  frameCount++;
  const frame = prepareFrame();

  // Temporal accumulation (any method): restart whenever the image-defining state changes
  const accumulate = $('acc').checked;
  const signature = stateSignature(frame.key);   // the visible ghost set is part of the image state
  if (!accumulate || signature !== lastSignature) { accFrames = 0; accSeed = 0; }
  lastSignature = signature;
  frame.accFrames = accFrames;
  frame.seed = accumulate ? accSeed++ : ($('fx').checked ? 0 : frameCount);

  const method = getVal('method');
  const viewMode = method === 0 ? 0 : getVal('view');
  const encoder = device.createCommandEncoder();

  encodeScatter(encoder, 0, method, getVal('raster') === 1, frame);
  if (viewMode > 0) encodeScatter(encoder, 1, 0, false, frame);   // reference ray trace

  if (accumulate) accFrames = Math.min(accFrames + 1, ACC_MAX_FRAMES);

  const u = new Float32Array(32);
  u.set(cam.right, 0);
  u.set(cam.up, 4);
  u.set(cam.forward, 8);
  u.set(cam.sun, 12);
  u[15] = Math.cos(cam.sunRad);
  u.set([width, height, pixelScale, M.FOCAL_LENGTH, 10 ** getVal('expo'), viewMode, $('dn').checked ? DENOISE_RADIUS : 0, $('scene').checked ? 1 : 0], 16);
  u.set(camPos, 24);
  u.set([gw, gh, gScale, getVal('upf')], 28);
  device.queue.writeBuffer(renderUniform, 0, u);

  const renderPass = encoder.beginRenderPass({
    colorAttachments: [{ view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
  });
  renderPass.setPipeline(renderPipeline);
  renderPass.setBindGroup(0, renderBindGroup);
  renderPass.draw(3);
  renderPass.end();
  device.queue.submit([encoder.finish()]);

  if (frameCount % 20 === 0) {
    const now = performance.now();
    const sunAngleDeg = Math.acos(Math.max(-1, Math.min(1, cam.lightDir[2]))) * 180 / Math.PI;
    const fps = (20000 / (now - lastFpsTime)).toFixed(0);
    const iso = getVal('iso');
    const isoInfo = iso >= 0 && iso < M.NUM_GHOSTS
      ? `Isolated: surfaces [${M.ghosts[iso]}], brightness ${(100 * M.ghostScore[iso] / M.ghostScore[0]).toPrecision(2)}% of the brightest\n` : '';
    $('info').textContent =
      `Sun angle off axis ${sunAngleDeg.toFixed(1)}° (ghosts fitted up to ${(M.MAX_ZONE_ANGLE * 180 / Math.PI).toFixed(1)}°, ${M.BASE_ZONES} zones + extra ones where a ghost changes fast)\n` +
      `Focal length ${M.FOCAL_LENGTH.toFixed(1)} mm (${(2 * Math.atan(SENSOR_HEIGHT / 2 / M.FOCAL_LENGTH) * 180 / Math.PI).toFixed(0)}° vertical field of view)\n` +
      `Coating: ${M.coatMode === 2 ? M.coatName + ' (transfer matrix)' : M.coatMode === 1 ? 'single layer' : 'flat factor'}\n` +
      `Simulated ghost paths ${frame.count} of ${M.NUM_GHOSTS} kept ` +
      `(${M.FIT_GHOSTS} of ${M.TOTAL_GHOSTS} can reach the sensor), ${frame.grids} ghost images of one wavelength\n` + isoInfo +
      `Ghost buffer ${gw} x ${gh} (1/${gScale}), ${(frame.workgroups * 64 / Math.max(frame.grids, 1) / 1024).toFixed(0)}k samples per ghost and wavelength on average\n` +
      `${fps} fps · ` + (M.imported ? 'fit from an imported pack' : M.fitCached ? `fit from cache (took ${(M.fitMs / 1000).toFixed(1)} s)` : `fit took ${(M.fitMs / 1000).toFixed(1)} s`) +
      (accumulate ? ` · accumulated ${accFrames}` : '') + ($('info').dataset.b || '');
    lastFpsTime = now;
  }
}

// ---------------------------------------------------------------------------
// Benchmark
// ---------------------------------------------------------------------------
$('bench').onclick = async () => {
  if (isBusy || !M) return;
  isBusy = true;
  const frame = prepareFrame();
  const runs = [
    [`Ray traced`, 0, false],
    [`Polynomial deg ${getVal('deg')}`, 1, false],
    ...[[2, 'traced'], [3, `poly deg ${getVal('deg')}`]].flatMap(([m, kind]) => [
      [`Grid ${getVal('grid')} ${kind}, compute gather`, m, false],
      ...(hwPipeline ? [[`Grid ${getVal('grid')} ${kind}, hardware raster`, m, true]] : []),
      ...(SUN_ANGULAR_RADIUS * getVal('sun') > 0 ? [
        [`Grid ${getVal('grid')} ${kind}, single-pass sun (traced derivatives)`, m, false, 1],
        [`Grid ${getVal('grid')} ${kind}, single-pass sun (fitted blur)`, m, false, 2]] : []),
    ]),
  ];

  const lines = [];
  for (const [label, method, useHw, sunMode] of runs) {
    let t0;
    for (let i = 0; i < 23; i++) {
      if (i === 3) t0 = performance.now();   // 3 warm-up runs
      const enc = device.createCommandEncoder();
      encodeScatter(enc, 0, method, useHw, frame, sunMode ?? 0);
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
    }
    lines.push(`${label} ${((performance.now() - t0) / 20).toFixed(2)} ms`);
  }
  const prof = await profilePasses(3, 2);
  if (prof) lines.push(`GPU time per pass, poly grid + fitted blur: ` + prof.map(([k, v]) => `${k} ${v.toFixed(2)}`).join(', ') + ' ms');
  $('info').dataset.b = `\nBenchmark (scatter + resolve, ${frame.count} ghosts in ${frame.grids} images, incl. submit latency):\n` + lines.join('\n');
  isBusy = false;
};

// ---------------------------------------------------------------------------
// Lens / coating selectors
// ---------------------------------------------------------------------------
$('lensSel').innerHTML = pbrtDatStrings.map((t, i) => `<option value="${i}">${lensLabel(t, i)}</option>`).join('');
$('lensSel').value = DEFAULT_LENS;
// Changing the lens or any setting that is baked into the fit does not refit by itself: the Refit button applies them all
// (the button follows the controls, see updateRefitButton)
// Coating selector: the designs of optics.js, then a custom stack
$('coat').insertAdjacentHTML('beforeend', Object.entries(COAT_DESIGNS).map(([key, d]) => `<option value="${key}">${d.name}</option>`).join('') +
  '<option value="custom">Custom stack (index:quarter waves, air side first)</option>');
$('coat').value = 'single';
const showCustomCoating = () => { $('coatCustom').hidden = $('coat').value !== 'custom'; };
showCustomCoating();
$('coat').addEventListener('change', showCustomCoating);
$('zauto').addEventListener('change', () => { ['zmax', 'zcount'].forEach(id => { $(id).disabled = isBusy || $('zauto').checked; }); });
$('settings').addEventListener('change', updateRefitButton);
$('settings').addEventListener('input', updateRefitButton);
$('refit').onclick = () => {
  if (isBusy) return;
  if ($('coat').value === 'custom') {
    try { parseCoatingLayers($('coatCustom').value); } catch (e) { $('info').dataset.b = '\nCustom coating not applied: ' + e.message; return; }
  }
  $('info').dataset.b = '';
  loadLens(getVal('lensSel'), { refit: true });
};

// Adds lens texts (PBRT rows) to the Lens list; a lens that is already in it is not added twice. Returns the indices.
function addLenses(texts) {
  return texts.map(pbrt => {
    let index = pbrtDatStrings.indexOf(pbrt);
    if (index < 0) {
      pbrtDatStrings.push(pbrt);
      index = pbrtDatStrings.length - 1;
      $('lensSel').insertAdjacentHTML('beforeend', `<option value="${index}">${catEsc(lensLabel(pbrt, index))}</option>`);
    }
    return index;
  });
}

// Upload a lens prescription: .dat rows (as written by "Download lens"), .fx rows (radius thickness material
// [index vno] semi-aperture) or a lens data file (*.data.ts; one lens per zoom station), see lensData.js
$('lensFile').onchange = async e => {
  const file = e.target.files[0];
  e.target.value = '';
  if (!file) return;
  if (isBusy) { $('info').dataset.b = '\nWait for the current fit to finish before loading a lens file'; return; }
  try {
    const lenses = lensFileToPBRT(await file.text(), file.name);
    lenses.forEach(parsePBRTLens);   // validate before adding any to the list
    const indices = addLenses(lenses);
    loadLens(indices[0]);
    if (lenses.length > 1) $('info').dataset.b = `\nAdded ${lenses.length} lenses (zoom stations) from ${file.name}; pick the others from the Lens list`;
  } catch (err) {
    $('info').textContent = `Could not read ${file.name}: ${err.message}`;
    console.error(err);
  }
};

// The loaded lens (also an uploaded or catalog one) as .dat rows: what the Lens list holds, before any scaling to the field of view
const lensDatText = () => lensToDat(pbrtDatStrings[lensIndex]);
$('lensCopy').onclick = async () => {
  try {
    await navigator.clipboard.writeText(lensDatText());
    $('info').dataset.b = '\nCopied the lens prescription (.dat rows) to the clipboard';
  } catch (err) {
    $('info').dataset.b = '\nCould not copy: ' + err.message;
  }
};
$('lensSave').onclick = () => {
  const text = lensDatText();
  const title = text.split('\n')[0].replace(/^#\s*/, '');
  const name = title.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 60) || 'lens';
  const url = URL.createObjectURL(new Blob([text], { type: 'text/plain' }));
  const a = Object.assign(document.createElement('a'), { href: url, download: name + '.dat' });
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  $('info').dataset.b = `\nDownloaded ${name}.dat`;
};

// Settings of the shader pack export: the current grid / sun / iris / exposure controls (exportUI.js chooses the lenses)
const exportSettings = () => ({
  grid: getVal('grid'), sunMode: getVal('sunmode'), sunScale: getVal('sun'),
  irisOpen: getVal('iris') / M.LENS[M.IRIS_IDX][3], blades: getVal('blades'), bladeRound: getVal('bround'), exposure: 10 ** getVal('expo'), visLevel: getVal('vis') / 255,
  resDiv: getVal('gres'), upsample: getVal('upf'), waveMax: getVal('wmax'), waveGap: getVal('wgap'),
  // traced grid vertices (method 2) need lens data at full precision
  traced: getVal('method') === 2 && $('exportPrec').value === 'f32',
});

// ---------------------------------------------------------------------------
// WebGPU initialization
// ---------------------------------------------------------------------------
(async () => {
  if (!navigator.gpu) {
    $('info').textContent = 'WebGPU is not available in this browser. Try a recent Chrome, Edge or Safari.';
    return;
  }

  try {
    const adapter = await navigator.gpu.requestAdapter();
    device = await adapter.requestDevice({
      requiredFeatures: adapter.features.has('timestamp-query') ? ['timestamp-query'] : [],
      requiredLimits: {
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
      },
    });
    ctx = canvas.getContext('webgpu');
    canvasFormat = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({ device, format: canvasFormat, alphaMode: 'opaque' });

    device.lost.then(info => { $('info').textContent = 'GPU device lost: ' + info.message; });
    device.addEventListener('uncapturederror', e => { $('info').textContent = 'GPU error: ' + e.error.message; });

    paramBuffers = [0, 1].map(() => device.createBuffer({
      size: PARAM_STRIDE * MAX_JITTER_PASSES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    }));
    renderUniform = device.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    // Compute pipelines (cs, gv, rs, resolve share one bind group layout)
    const computeModule = device.createShaderModule({ code: CS_SOURCE });
    await checkShader(computeModule, 'compute');
    const STAGE = GPUShaderStage.COMPUTE;
    const ro = { type: 'read-only-storage' }, rw = { type: 'storage' };
    computeBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 1, visibility: STAGE, buffer: ro },   // lens
        { binding: 2, visibility: STAGE, buffer: ro },   // steps
        { binding: 3, visibility: STAGE, buffer: ro },   // zones
        { binding: 4, visibility: STAGE, buffer: ro },   // coefs + masks
        { binding: 5, visibility: STAGE, buffer: rw },   // acc
        { binding: 6, visibility: STAGE, buffer: rw },   // verts
        { binding: 7, visibility: STAGE, buffer: rw },   // hist
        { binding: 8, visibility: STAGE, buffer: ro },   // ghostList
      ],
    });
    computeLayout = device.createPipelineLayout({ bindGroupLayouts: [computeBGL] });
    computeExt = false;
    [csPipeline, gvPipeline, resolvePipeline] = ['cs', 'gv', 'resolve'].map(entryPoint =>
      device.createComputePipeline({ label: entryPoint, layout: computeLayout, compute: { module: computeModule, entryPoint } }));

    // Gather rasterizer (own layout: it needs the tile buffers but not the lens tables)
    binBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 5, visibility: STAGE, buffer: rw },   // acc
        { binding: 6, visibility: STAGE, buffer: rw },   // verts
        { binding: 8, visibility: STAGE, buffer: ro },   // ghostList
        { binding: 9, visibility: STAGE, buffer: rw },   // tile counts / cursors
        { binding: 10, visibility: STAGE, buffer: rw },  // tile offsets
        { binding: 11, visibility: STAGE, buffer: rw },  // tile lists
        { binding: 12, visibility: STAGE, buffer: rw },  // sun-blur pyramid
        { binding: 13, visibility: STAGE, buffer: { type: 'uniform', hasDynamicOffset: true } },  // pyramid level
        { binding: 14, visibility: STAGE, buffer: rw },  // primitive records
      ],
    });
    const binLayout = device.createPipelineLayout({ bindGroupLayouts: [binBGL] });
    [binScanPipeline, binFillPipeline, gatherPipeline, pyramidPipeline, primBuildPipeline] = ['binScan', 'binFill', 'gather', 'pyramid', 'primBuild'].map(entryPoint =>
      device.createComputePipeline({ label: entryPoint, layout: binLayout, compute: { module: computeModule, entryPoint } }));
    tileListBuffer = device.createBuffer({ size: TILE_LIST_CAP * 4, usage: GPUBufferUsage.STORAGE });
    gatherArgsBuffer = device.createBuffer({ size: GATHER_ARGS * 4, usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
    primBuffer = device.createBuffer({ size: PRIM_CAP * PRIM_BYTES, usage: GPUBufferUsage.STORAGE });
    levelUniform = device.createBuffer({ size: 256 * 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    for (let l = 0; l < 16; l++) device.queue.writeBuffer(levelUniform, l * 256, new Uint32Array([l, 0, 0, 0]));

    // Hardware rasterizer for the Hullin grid (optional: disabled if the device rejects it)
    try {
      const hwModule = device.createShaderModule({ code: HW_SOURCE });
      await checkShader(hwModule, 'hardware raster');
      hwBGL = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', hasDynamicOffset: true } },
          { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: ro },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: rw },
          { binding: 3, visibility: GPUShaderStage.VERTEX, buffer: ro },
        ],
      });
      hwPipeline = await device.createRenderPipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [hwBGL] }),
        vertex: { module: hwModule, entryPoint: 'hwVs' },
        fragment: { module: hwModule, entryPoint: 'hwFs', targets: [{ format: 'r8unorm', writeMask: 0 }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      });
    } catch (e) {
      console.warn('Hardware raster unavailable:', e);
      hwPipeline = null;
      $('raster').value = 0;
      $('raster').querySelector('option[value="1"]').disabled = true;
    }

    // Display pipeline
    const renderModule = device.createShaderModule({ code: FS_SOURCE });
    await checkShader(renderModule, 'display');
    renderPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: renderModule, entryPoint: 'vs' },
      fragment: { module: renderModule, entryPoint: 'fs', targets: [{ format: canvasFormat }] },
    });

    resize();
    addEventListener('resize', resize);
    await loadLens(DEFAULT_LENS);
    requestAnimationFrame(renderFrame);
  } catch (e) {
    $('info').textContent = 'Setup failed: ' + e.message;
    console.error(e);
  }
})();