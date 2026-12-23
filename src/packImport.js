// ===========================================================================
// packImport.js: reads the fits back out of an exported shader pack zip (exportRaster.js buildFlarePack), so they can be
// looked at, changed and exported again without fitting them anew.
//
// The data texture of a lens holds its kept ghosts at one polynomial degree. The rest of the model (surfaces, indices,
// coating) is rebuilt from the lens prescription and fit settings in flare_data.json ("fit"), and compared with the lens
// in the texture. Packs from before those were exported are matched against the lenses of the Lens list instead.
// A model read from a pack has `imported`: { degree, precision, total: ghosts the fit had, version: of the fit code }.
// ===========================================================================
const PACK_MAX_BYTES = 2 ** 30;      // unpacked size of one file

// ---- Fit settings -> unfitted model --------------------------------------------------------
// config: see fitConfig() in main.js
function selectCoating(model, { coat, coatCustom }) {
  if (coat === 'flat') setModelCoating(model, 0);
  else if (coat === 'single') setModelCoating(model, 1);
  else if (coat === 'custom') setModelCoating(model, COAT_MULTI, { name: 'custom stack', layers: parseCoatingLayers(coatCustom), tune: false });
  else setModelCoating(model, COAT_MULTI, COAT_DESIGNS[coat]);
}
const buildConfigModel = (config, index, focal = fovFocalLength(MC_FOV_DEG)) =>
  buildLensModel(config.lens, index, config.fov70 ? focal : 0, config.ch5 ? 5 : 3, config.abbe);
// Focal lengths a scaled lens of a pack can have: the current one, and that of packs from when the 70 degrees were taken
// across the sensor width
const packFocals = () => [fovFocalLength(MC_FOV_DEG), SENSOR_WIDTH / 2 / Math.tan(MC_FOV_DEG * Math.PI / 360)];

// ---- Zip reader (stored and deflated files) ------------------------------------------------
// Returns { names, read(name) -> Promise<Uint8Array> }
function openZip(buffer) {
  const v = new DataView(buffer), bytes = new Uint8Array(buffer), dec = new TextDecoder();
  let end = buffer.byteLength - 22;
  const first = Math.max(0, end - 0xffff);   // (a comment may follow the end record)
  while (end >= first && v.getUint32(end, true) !== 0x06054b50) end--;
  if (end < first) throw new Error('not a zip file');
  const files = new Map();
  let p = v.getUint32(end + 16, true);
  for (let n = v.getUint16(end + 10, true); n > 0; n--) {
    if (p + 46 > buffer.byteLength || v.getUint32(p, true) !== 0x02014b50) throw new Error('damaged zip file');
    const nameLen = v.getUint16(p + 28, true);
    files.set(dec.decode(bytes.subarray(p + 46, p + 46 + nameLen)).replace(/\\/g, '/'), {
      flags: v.getUint16(p + 8, true), method: v.getUint16(p + 10, true), crc: v.getUint32(p + 16, true),
      packed: v.getUint32(p + 20, true), size: v.getUint32(p + 24, true), at: v.getUint32(p + 42, true),
    });
    p += 46 + nameLen + v.getUint16(p + 30, true) + v.getUint16(p + 32, true);
  }
  const read = async name => {
    const f = files.get(name);
    if (f.flags & 1) throw new Error(`${name} is encrypted`);
    if (f.size > PACK_MAX_BYTES) throw new Error(`${name} is too large`);
    if (f.at + 30 > buffer.byteLength || v.getUint32(f.at, true) !== 0x04034b50) throw new Error('damaged zip file');
    const start = f.at + 30 + v.getUint16(f.at + 26, true) + v.getUint16(f.at + 28, true);
    const packed = bytes.subarray(start, start + f.packed);
    let data;
    if (f.method === 0) data = packed;
    else if (f.method === 8) {
      data = new Uint8Array(f.size);
      let n = 0;
      const reader = new Blob([packed]).stream().pipeThrough(new DecompressionStream('deflate-raw')).getReader();
      for (let r = await reader.read(); !r.done; r = await reader.read()) {
        if (n + r.value.length > f.size) throw new Error(`${name} is damaged`);
        data.set(r.value, n);
        n += r.value.length;
      }
      if (n !== f.size) throw new Error(`${name} is damaged`);
    } else throw new Error(`${name} has an unsupported compression method`);
    if (data.length !== f.size || flareCrc32(data) !== f.crc) throw new Error(`${name} is damaged`);
    return data;
  };
  return { names: [...files.keys()], read };
}

// ---- Data texture --------------------------------------------------------------------------
function textureFloats(bytes, precision) {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (precision === 'f16') return Float32Array.from({ length: bytes.length >> 1 }, (_, i) => halfToFloat(v.getUint16(i * 2, true)));
  const out = new Float32Array(bytes.length >> 2);
  for (let i = 0; i < out.length; i++) out[i] = v.getFloat32(i * 4, true);
  return out;
}

// Largest relative difference between the surfaces of a model and those in the texture (12 floats each, see
// buildFlareExport); infinite with another number of surfaces or another stop
function lensMismatch(model, lens) {
  if (lens.length !== model.NUM_SURFACES * 12 || lens[model.IRIS_IDX * 12 + 3] !== 1) return Infinity;
  let worst = 0;
  model.LENS.forEach((s, k) => {
    [model.Z_POS[k], s[0], s[3], null, ...[0, 1, 2, 3, 4].map(c => (c < model.NCH ? model.IOR[c][k] : 0))].forEach((x, i) => {
      const y = lens[k * 12 + i];
      if (x !== null && Number.isFinite(y)) worst = Math.max(worst, Math.abs(x - y) / Math.max(1, Math.abs(x)));
    });
  });
  return worst;
}

// ---- Fit settings of a lens in a pack ------------------------------------------------------
// The stored ones, checked and with the keys in the order of fitConfig() (configurations are compared as JSON text)
function checkedConfig(c) {
  const num = x => (Number.isFinite(+x) ? +x : 0), auto = !!c.zauto;
  const coat = String(c.coat), coatCustom = coat === 'custom' ? String(c.coatCustom).trim() : '';
  if (!['flat', 'single', 'custom'].includes(coat) && !Object.hasOwn(COAT_DESIGNS, coat)) throw new Error(`unknown coating "${coat}"`);
  if (coat === 'custom') parseCoatingLayers(coatCustom);
  if (typeof c.lens !== 'string' || c.lens.length > 1e5) throw new Error('no lens prescription');
  return { lens: c.lens, fov70: !!c.fov70, ch5: !!c.ch5, abbe: !!c.abbe, coat, coatCustom, zauto: auto, zmax: auto ? 0 : num(c.zmax), zcount: auto ? 0 : num(c.zcount) };
}

// Packs without them: the lens of the Lens list whose surfaces are those of the texture
function guessConfig(l, lens, tolerance) {
  const c = l.constants, mode = c.COAT_MODE | 0, about = l.coating || {};
  let coat = ['flat', 'single'][mode], coatCustom = '';
  if (mode === COAT_MULTI) {
    coat = Object.keys(COAT_DESIGNS).find(k => String(about.description).startsWith(COAT_DESIGNS[k].name)) || 'custom';
    if (coat === 'custom') coatCustom = ((about.layersPerSurface || []).find(Boolean) || []).map(x => x.join(':')).join(', ');
  }
  let best = null, error = tolerance;
  for (const text of pbrtDatStrings) {
    for (const fov70 of [true, false]) {
      for (const abbe of [true, false]) {
        const config = { lens: text, fov70, ch5: c.NUM_CHANNELS === 5, abbe, coat, coatCustom, zauto: !!c.ZONES_AUTO, zmax: 0, zcount: 0 };
        let e = Infinity;
        for (const focal of fov70 ? packFocals() : [0]) {
          try { e = lensMismatch(buildConfigModel(config, 0, focal), lens); } catch { /* a lens that cannot be loaded */ }
          if (e < error) { best = config; error = e; }
        }
      }
    }
  }
  if (!best) throw new Error('this older pack does not contain the lens prescription, and no lens in the Lens list matches it. Add the lens to the list (from the catalog or a file) and import again');
  if (!best.zauto) { best.zmax = +(c.MAX_ZONE_ANGLE * 180 / Math.PI).toFixed(2); best.zcount = c.NUM_ZONES; }
  return checkedConfig(best);
}

// ---- One lens ------------------------------------------------------------------------------
// l: its entry in flare_data.json, all: the floats of its texture, base: where its data starts in them
function importLens(l, all, base, precision) {
  const c = l.constants, sec = l.sections, NZ = c.NUM_ZONES, NC = c.NUM_CHANNELS, deg = c.POLY_DEGREE, T = (deg + 1) * (deg + 2) / 2;
  if (!c || !sec || ![3, 5].includes(NC) || !(deg >= 1 && deg <= FIT_DEGREES) || c.MASK_N !== MASK_N) throw new Error('unknown data layout');
  if (!/angle/.test(sec.ZONES.layout)) throw new Error('this pack is from a version that stored its fits differently: fit and export the lens again');
  const section = (key, size) => {
    const s = sec[key], from = base + s.offsetFloats;
    if (!Number.isInteger(from) || from < 0 || s.sizeFloats !== size || from + size > all.length) throw new Error(`the data does not fit its description (${key})`);
    return all.subarray(from, from + size);
  };
  const nG = l.ghosts.length, nGZ = nG * NZ, fitTexels = T + Math.ceil((T + 1) / 4);
  if (!(nG >= 1 && NZ >= 2)) throw new Error('no ghosts');
  const lens = section('LENS', c.NUM_SURFACES * 12), tolerance = precision === 'f16' ? 6e-4 : 1e-5;
  const config = l.fit ? checkedConfig(l.fit.config) : guessConfig(l, lens, tolerance);
  let M = null;
  for (const focal of packFocals()) {
    M = buildConfigModel(config, 0, focal);
    if (lensMismatch(M, lens) <= tolerance) break;
  }
  if (M.NCH !== NC || lensMismatch(M, lens) > tolerance) throw new Error('the lens prescription does not belong to the fitted data');
  selectCoating(M, config);

  // the ghosts of the pack, in its order (brightest first)
  const at = new Map(M.ghosts.map((g, i) => [g.join(), i]));
  const own = l.ghosts.map(g => at.get(String(g.surfaces)));
  if (own.includes(undefined)) throw new Error('the pack has ghosts that the lens does not have');
  M.ALL_GHOSTS = M.NUM_GHOSTS;
  M.GHOST_STEPS = own.map(i => M.GHOST_STEPS[i]);
  M.ghosts = own.map(i => M.ghosts[i]);
  M.NUM_GHOSTS = nG;
  M.ranking = l.ghosts.map((g, i) => ({ g: i, score: +g.score }));

  M.zones = section('ZONES', nGZ * 8).slice();
  M.zoneFlux = new Float32Array(nGZ);   // (only used while fitting)
  const rMin = l.fit && l.fit.rMin ? String(l.fit.rMin).split(' ').map(Number) : null;
  for (let z = 0; z < nGZ; z++) {
    const a = z * 8;
    M.zones[a + 4] = M.zones[a + 4] > 0 ? 1 : 0;       // the export puts triangle counts here
    if (rMin) {                                        // f16: the angle in two parts, see buildFlareExport
      M.zones[a + 7] += M.zones[a + 5];
      M.zones[a + 5] = rMin[z] || 0;
    }
  }
  M.NUM_ZONES = NZ;
  M.zoneAuto = config.zauto;
  M.MAX_ZONE_ANGLE = c.MAX_ZONE_ANGLE;
  M.BASE_ZONES = c.BASE_ZONES || (config.zauto ? Math.round(c.MAX_ZONE_ANGLE / AUTO_ZONE_STEP) + 1 : config.zcount);
  M.D_THETA = c.MAX_ZONE_ANGLE / Math.max(1, M.BASE_ZONES - 1);
  M.roi = c.ROI;

  // The fits have a slot per degree. The degrees above that of the pack get its polynomial, those below its lower terms
  const src = section('FITS', nGZ * NC * fitTexels * 4), stride = FIT_DEGREES * FIT_STRIDE;
  M.maskBase = nGZ * NC * stride;
  M.sunJBase = M.maskBase + nGZ * MASK_N * MASK_N;
  M.coefs = new Float32Array(M.sunJBase + nGZ * M.SUN_J_FLOATS);
  for (let k = 0; k < nGZ * NC; k++) {
    const from = k * fitTexels * 4;
    for (let d = 1; d <= FIT_DEGREES; d++) {
      const to = k * stride + (d - 1) * FIT_STRIDE, terms = Math.min(T, (d + 1) * (d + 2) / 2);
      for (let t = 0; t < terms; t++) {
        for (let o = 0; o < 4; o++) M.coefs[to + o * POLY_TERMS + t] = src[from + t * 4 + o];
        M.coefs[to + 4 * POLY_TERMS + t] = src[from + T * 4 + t];
      }
      M.coefs[to + POLY_OUTPUTS * POLY_TERMS] = src[from + T * 4 + T];
    }
  }
  M.coefs.set(section('MASKS', nGZ * MASK_N * MASK_N), M.maskBase);
  M.coefs.set(section('SUNJ', nGZ * M.SUN_J_FLOATS), M.sunJBase);
  const total = Math.max(nG, (l.fit && l.fit.total) | 0);
  M.imported = { degree: deg, precision, total, version: (l.fit && l.fit.version) || null };
  const keep = l.fit ? Math.min(100, Math.max(1, +l.fit.keep || 100)) : 100;
  const excluded = l.fit && Array.isArray(l.fit.excluded) ? l.fit.excluded.filter(k => at.has(k)) : [];
  return { config, model: M, keep, excluded };
}

// ---- The pack ------------------------------------------------------------------------------
// The options of settings.glsl, and what the export fixed, as values for the lab's controls (null: not in the pack)
function packSettings(glsl, readme, json) {
  const def = name => {
    const m = glsl.match(new RegExp(`^[ \\t]*#define[ \\t]+${name}[ \\t]+(-?[\\d.]+(?:e[-+]?\\d+)?)`, 'im'));
    return m && Number.isFinite(+m[1]) ? +m[1] : null;
  };
  const lab = json.settings || {}, grid = readme.match(/grid (\d+) x \d+, sun blur mode (\d)/);
  const intensity = def('FLARE_INTENSITY'), vis = def('FLARE_VIS_LEVEL'), res = readme.match(/The image has 1\/(\d+) of the screen/);
  return {
    lensId: def('LENS_ID') || 0, irisOpen: def('FLARE_IRIS_OPEN'), traced: def('FLARE_TRACED') === 1,
    xwave: id => def(`FLARE_EXTRA_WAVELENGTHS_${id}`) !== 0,
    controls: {
      deg: lab.degree ?? null, grid: lab.grid ?? (grid && +grid[1]), sunmode: lab.sunMode ?? (grid && +grid[2]),
      gres: lab.resDiv ?? (res ? +res[1] : grid && 1),
      expo: intensity > 0 ? Math.log10(intensity) : null, vis: vis === null ? null : vis * 255,
      sun: def('FLARE_SUN_SCALE'), blades: def('FLARE_BLADES'), bround: def('FLARE_BLADE_ROUNDNESS'), upf: def('FLARE_UPSAMPLE'),
      wmax: def('FLARE_WAVELENGTHS'), wgap: def('FLARE_WAVELENGTH_GAP'),
    },
  };
}

// buffer: a zip exported here, or a whole shader pack that contains the flare files.
// Returns { fits: [{ id, config, model, keep, excluded, xwave }], failed: [{ name, reason }], settings, precision }
async function readFlarePack(buffer) {
  const zip = openZip(buffer);
  const jsonName = zip.names.find(n => /(^|\/)lib\/flare\/flare_data\.json$/.test(n)) || zip.names.find(n => /(^|\/)flare_data\.json$/.test(n));
  if (!jsonName) throw new Error('no lib/flare/flare_data.json in this zip: it is not an exported flare pack');
  const dir = jsonName.slice(0, jsonName.lastIndexOf('/') + 1), root = dir.replace(/lib\/flare\/$/, '');
  const text = async name => (zip.names.includes(name) ? new TextDecoder().decode(await zip.read(name)) : '');
  const json = JSON.parse(await text(jsonName));
  const lenses = json.lenses || [json];
  const settings = packSettings(await text(dir + 'settings.glsl'), await text(root + 'README.txt'), json);

  const fits = [], failed = [];
  let precision = json.precision || (json.texture && json.texture.precision) || 'f32', shared = null;
  if (precision !== 'f16') precision = 'f32';
  for (const [id, l] of lenses.entries()) {
    try {
      // one file per lens, or (older) one for all of them
      const file = (l.texture && l.texture.file) || `flare/flare_data_${precision}.bin`, tail = file.slice(file.lastIndexOf('/'));
      const name = zip.names.includes(root + file) ? root + file : zip.names.find(n => ('/' + n).endsWith(tail));
      if (!name) throw new Error(`${file} is missing`);
      const one = l.texelBase === undefined;
      const all = (!one && shared) || textureFloats(await zip.read(name), precision);
      if (!one) shared = all;
      fits.push({ id, ...importLens(l, all, one ? 0 : l.texelBase * 4, precision), xwave: settings.xwave(id) });
      if (settings.controls.deg === null) settings.controls.deg = l.constants.POLY_DEGREE;
    } catch (e) {
      console.warn(`Import of ${l.name}:`, e);
      failed.push({ name: String(l.name || `lens ${id}`), reason: e.message });
    }
  }
  return { fits, failed, settings, precision };
}
