// ---- Lens data files (LensVisualizer "LensDataV2": *.data.ts) -----------------------------------------------
// https://github.com/ronbuening/LensVisualizer/tree/main/src/lens-data (spec: LENS_DATA_SPEC.md)
// A file is a TypeScript module that holds one object literal (const LENS_DATA = {...} satisfies ...). The literal
// is read with the small parser below; nothing in the file is executed.
//
// Converted into the PBRT rows of this program (radius thickness N aperture-diameter [Abbe number]), one lens per
// zoom station (a prime gives one):
//  * R "flat" (or > 1e10) -> 0; sd -> aperture diameter 2 sd; the glass after a surface comes from `medium` (an element's
//    nd / vd or an undrawn medium's nd; no medium = air);
//  * a gap that varies with zoom / focus (`gaps`, keyed by the label of the surface before it) gives the thickness of
//    the station, at the first (infinity) focus row; the last row's thickness is replaced by the paraxial focus anyway;
//  * the stop ("STO") has no clear radius in most files: like LensVisualizer it is F / (2 N) x the paraxial marginal
//    ray height at the stop (F the EFL of the station, N its design f-number), unless the file gives `sd` or a published
//    `stopSemiDiameter`; `zoom.apertureModel: "fixed-iris"` keeps the radius of the first station;
//  * rearPlates (cover glass, filters) become two flat surfaces each.
// Not represented (written as comments in the result): aspheric terms, diffractive phase, annular (innerSd) apertures.
// Refused: folded paths (mirrors, blockers, opticalPath) and a stop inside glass.

// ---- A tolerant reader for the object literal -------------------------------
// JavaScript object literal syntax: comments, unquoted keys, single / double / back-quoted strings (joined with +),
// trailing commas, numbers and simple arithmetic on them, Infinity / NaN, true / false / null / undefined. Anything else is
// an error.
function parseLooseLiteral(src, start) {
  let i = start;
  const fail = what => { throw new Error(`${what} at line ${src.slice(0, i).split('\n').length}`); };

  function skip() {
    for (;;) {
      while (i < src.length && /\s/.test(src[i])) i++;
      if (src.startsWith('//', i)) {
        while (i < src.length && src[i] !== '\n') i++;
      } else if (src.startsWith('/*', i)) {
        const end = src.indexOf('*/', i + 2);
        i = end < 0 ? src.length : end + 2;
      } else {
        return;
      }
    }
  }

  function string() {
    const q = src[i++];
    let out = '';
    for (;;) {
      if (i >= src.length) fail('unterminated string');
      const c = src[i++];
      if (c === q) return out;
      if (q === '`' && c === '$' && src[i] === '{') fail('template substitution is not supported');
      if (c !== '\\') { out += c; continue; }
      const e = src[i++];
      if (e === 'n') out += '\n';
      else if (e === 't') out += '\t';
      else if (e === 'r') out += '\r';
      else if (e === 'u') { out += String.fromCharCode(parseInt(src.slice(i, i + 4), 16)); i += 4; }
      else if (e === '\n') { /* line continuation */ }
      else out += e;
    }
  }

  function key() {
    skip();
    if (src[i] === '"' || src[i] === "'" || src[i] === '`') return string();
    const m = /^[A-Za-z_$0-9][\w$]*/.exec(src.slice(i, i + 80));
    if (!m) fail('expected a property name');
    i += m[0].length;
    return m[0];
  }

  // numbers: + - * / and parentheses over number literals (some files write a value as 5.53 - 2.8 - 2.33 / 1.5168)
  function expression() {
    let v = term();
    for (;;) {
      skip();
      if (src[i] === '+' || src[i] === '-') {
        const op = src[i++];
        const w = term();
        v = op === '+' ? v + w : v - w;
      } else {
        return v;
      }
    }
  }
  function term() {
    let v = factor();
    for (;;) {
      skip();
      if (src[i] === '*' || src[i] === '/') {
        const op = src[i++];
        const w = factor();
        v = op === '*' ? v * w : v / w;
      } else {
        return v;
      }
    }
  }
  function factor() {
    skip();
    if (src[i] === '-' || src[i] === '+') {
      const neg = src[i++] === '-';
      const v = factor();
      return neg ? -v : v;
    }
    if (src[i] === '(') {
      i++;
      const v = expression();
      skip();
      if (src[i] !== ')') fail('expected ")"');
      i++;
      return v;
    }
    const m = /^(Infinity|NaN|(\d[\d_]*\.?[\d_]*|\.\d+)([eE][-+]?\d+)?)/.exec(src.slice(i, i + 64));
    if (!m) return fail(`unexpected "${src.slice(i, i + 12).replace(/\n/g, ' ')}"`);
    i += m[0].length;
    return m[1] === 'Infinity' ? Infinity : m[1] === 'NaN' ? NaN : Number(m[0].replace(/_/g, ''));
  }

  function value() {
    skip();
    const c = src[i];
    if (c === '{') {
      i++;
      const obj = {};
      for (;;) {
        skip();
        if (src[i] === '}') { i++; return obj; }
        const k = key();
        skip();
        if (src[i] !== ':') fail(`expected ":" after ${k}`);
        i++;
        obj[k] = value();
        skip();
        if (src[i] === ',') i++;
        else if (src[i] !== '}') fail('expected "," or "}"');
      }
    }
    if (c === '[') {
      i++;
      const arr = [];
      for (;;) {
        skip();
        if (src[i] === ']') { i++; return arr; }
        arr.push(value());
        skip();
        if (src[i] === ',') i++;
        else if (src[i] !== ']') fail('expected "," or "]"');
      }
    }
    if (c === '"' || c === "'" || c === '`') {
      let s = string();
      for (;;) {   // "a" + "b"
        const save = i;
        skip();
        if (src[i] === '+') {
          i++;
          skip();
          if (src[i] === '"' || src[i] === "'" || src[i] === '`') { s += string(); continue; }
        }
        i = save;
        return s;
      }
    }
    const word = /^(true|false|null|undefined)\b/.exec(src.slice(i, i + 16));
    if (word) {
      i += word[0].length;
      return word[1] === 'true' ? true : word[1] === 'false' ? false : word[1] === 'null' ? null : undefined;
    }
    if (/[-+(.\dIN]/.test(c)) return expression();
    return fail(`unexpected "${src.slice(i, i + 12).replace(/\n/g, ' ')}"`);
  }

  return value();
}

// The lens object of a *.data.ts file: the first "const NAME [: Type] = { ... }" whose literal has a surfaces list
function readLensDataFile(text) {
  const re = /\bconst\s+[A-Za-z_$][\w$]*\s*(?::[^=\n]+)?=\s*(?=[{])/g;
  let m, lastError = null;
  while ((m = re.exec(text))) {
    try {
      const obj = parseLooseLiteral(text, m.index + m[0].length);
      if (obj && Array.isArray(obj.surfaces)) return obj;
    } catch (e) {
      lastError = e;
    }
  }
  throw new Error(lastError ? `cannot read the lens data (${lastError.message})` : 'no lens data object (const ... = { surfaces: [...] }) found');
}

const looksLikeLensData = text => /\bsurfaces\s*:\s*\[/.test(text) && /\bschema\s*:/.test(text);

// ---- Conversion -------------------------------------------------------------
// Paraxial marginal ray (height 1 at the first surface, parallel to the axis) through rows { R, n, t, iris }:
// the focal length and the height at the stop
function paraxialRows(rows) {
  let y = 1, u = 0, n1 = 1, yStop = NaN;
  rows.forEach((r, k) => {
    if (r.iris) {
      yStop = y;
      n1 = 1;
    } else {
      u = (n1 * u - y * (r.R ? (r.n - n1) / r.R : 0)) / r.n;
      n1 = r.n;
    }
    if (k < rows.length - 1) y += r.t * u;
  });
  return { efl: -1 / u, yStop };
}

// One station (zoom position, 0 for a prime) of the lens data -> rows, with the stop radius still open (iris.sd = 0)
function lensDataRows(data, s) {
  const stations = data.zoom && data.zoom.stations;
  const gaps = data.gaps || {};
  const elements = new Map((data.elements || []).map(e => [e.id, e]));
  const media = new Map((data.media || []).map(m => [m.id, m]));
  const gap = label => {
    const g = gaps[label];
    const row = g && g.values && (g.values[s] || (g.values.length === 1 ? g.values[0] : undefined));
    return row ? row[0] : undefined;
  };
  const notes = { asphere: [], diffractive: [], annular: [] };

  if (data.opticalPath) throw new Error('folded optical path (opticalPath) is not supported');
  const rows = data.surfaces.map(surf => {
    const label = String(surf.label);
    const it = surf.interaction;
    if (it && (it.type === 'reflect' || it.type === 'block')) throw new Error(`surface ${label} is a ${it.type === 'reflect' ? 'mirror' : 'blocker'} (folded paths are not supported)`);
    const t = surf.d !== undefined ? surf.d : gap(label);
    if (!(t >= 0)) throw new Error(`surface ${label} has no thickness`);
    const R = surf.R === 'flat' || Math.abs(surf.R) >= 1e10 ? 0 : surf.R;
    if (typeof R !== 'number' || !Number.isFinite(R)) throw new Error(`surface ${label}: bad radius ${surf.R}`);
    if (surf.asphere) notes.asphere.push(label);
    if (surf.diffractive) notes.diffractive.push(label);
    if (surf.innerSd) notes.annular.push(label);

    const iris = label === 'STO';
    if (iris && surf.medium !== undefined) throw new Error('the stop is inside a glass element (not supported)');
    let n = 1, vd = 0;
    if (surf.medium !== undefined) {
      const glass = elements.get(surf.medium) || media.get(surf.medium);
      if (!glass || !(glass.nd > 0)) throw new Error(`surface ${label}: unknown medium ${surf.medium}`);
      n = glass.nd;
      vd = glass.vd > 0 ? glass.vd : 0;
    }
    return { label, iris, R, t, n, vd, sd: iris ? (surf.sd > 0 ? surf.sd : 0) : surf.sd };
  });
  rows.forEach(r => { if (!r.iris && !(r.sd > 0)) throw new Error(`surface ${r.label} has no clear semi-diameter`); });
  if (rows.filter(r => r.iris).length !== 1) throw new Error('exactly one stop (label "STO") is required');

  // camera-side plates: two flat surfaces each; the last lens surface's d is the gap to the first plate
  (data.rearPlates || []).forEach((p, k) => {
    const last = rows[rows.length - 1];
    const sd = p.sd > 0 ? p.sd : last.sd;
    const after = gap(`RP${k + 1}b`);
    rows.push({ label: `RP${k + 1}a`, iris: false, R: 0, t: p.thicknessMm, n: p.nd, vd: p.vd > 0 ? p.vd : 0, sd });
    rows.push({ label: `RP${k + 1}b`, iris: false, R: 0, t: after !== undefined ? after : p.gapAfterMm || 0, n: 1, vd: 0, sd });
  });
  return { rows, notes };
}

// ---- Output: PBRT rows ----------------------------------------------------------
const pbrtFmt = v => +v.toPrecision(8);
const pbrtClean = v => String(v).replace(/[#<>&"]/g, '');

// One lens in the PBRT row format. rows: { iris, R, t, n, vd, sd, label }; sd is the stop's radius on the stop row.
// st: { efl, fNumber, label, stopSd, how, notes } of the station; zoom: whether the file is a zoom (adds the station to the title)
function formatPBRT(name, subtitle, key, zoom, st, rows) {
  const f = pbrtFmt;
  const where = zoom ? ` @ ${st.efl.toFixed(1)} mm${st.fNumber ? ` f/${st.fNumber}` : ''}${st.label ? ` (${pbrtClean(st.label)})` : ''}` : '';
  const lines = [`# ${pbrtClean(name)}${subtitle ? ', ' + pbrtClean(subtitle) : ''}${where}`];
  lines.push(`# converted from lens data (LensDataV2) ${key ? `"${key}"` : ''}; stop radius ${f(st.stopSd)} mm (${st.how}); focal length ${f(st.efl)} mm`);
  const n = st.notes || {};
  if (n.asphere && n.asphere.length) lines.push(`# aspheric terms ignored (spherical on the vertex radius) on surface(s) ${n.asphere.join(', ')}`);
  if (n.diffractive && n.diffractive.length) lines.push(`# diffractive phase ignored on surface(s) ${n.diffractive.join(', ')}`);
  if (n.annular && n.annular.length) lines.push(`# annular (innerSd) aperture ignored on surface(s) ${n.annular.join(', ')}`);
  lines.push('# radius thickness N aperture [Abbe number]');
  rows.forEach(r => {
    lines.push(r.iris
      ? `0 ${f(r.t)} 0 ${f(2 * r.sd)}   # stop`
      : `${f(r.R)} ${f(r.t)} ${f(r.n)} ${f(2 * r.sd)}${r.vd ? ` ${f(r.vd)}` : ''}   # ${r.label}`);
  });
  return lines.join('\n') + '\n';
}

// ---- Lens data file -> stations -------------------------------------------------
// { name, subtitle, key, zoom, stations: [{ station, efl, statedFocal, fNumber, label, stopSd, how, notes, rows }] }
function lensDataStations(text, fallbackTitle = 'uploaded lens') {
  const data = readLensDataFile(text);
  const stations = data.zoom && data.zoom.stations && data.zoom.stations.length ? data.zoom.stations : [null];
  const fixedIris = data.zoom && data.zoom.apertureModel === 'fixed-iris';
  const info = {
    name: String(data.name || data.key || fallbackTitle), subtitle: data.subtitle ? String(data.subtitle) : '',
    key: data.key || '', zoom: stations[0] !== null, stations: [], data,
  };
  let firstStopSd = 0;
  stations.forEach((st, s) => {
    const { rows, notes } = lensDataRows(data, s);
    const iris = rows.find(r => r.iris);
    const { efl, yStop } = paraxialRows(rows);
    if (!(efl > 0) || !Number.isFinite(efl)) throw new Error(`station ${s + 1} is not a focal lens (EFL ${efl})`);

    // stop radius: published, or from the design f-number (see the header)
    const fNumber = (st && st.nominalFNumber) || (data.aperture && data.aperture.nominalFNumber) || 0;
    let how;
    if (st && st.stopSemiDiameter > 0) {
      iris.sd = st.stopSemiDiameter;
      how = 'published';
    } else if (iris.sd > 0) {
      how = 'authored';
    } else if (fixedIris && s > 0 && firstStopSd > 0) {
      iris.sd = firstStopSd;
      how = 'fixed iris';
    } else if (fNumber > 0 && yStop > 0) {
      iris.sd = efl / (2 * fNumber) * yStop;
      how = `from f/${+fNumber.toPrecision(3)}`;
    } else {
      const k = rows.indexOf(iris);
      iris.sd = 0.7 * Math.min(rows[k - 1] ? rows[k - 1].sd : Infinity, rows[k + 1] ? rows[k + 1].sd : Infinity);
      how = 'guessed from the neighbouring surfaces (no f-number in the file)';
    }
    if (s === 0) firstStopSd = iris.sd;
    if (!(iris.sd > 0) || !Number.isFinite(iris.sd)) throw new Error('could not size the stop');
    const stated = st ? st.focalLengthMm : (data.catalog && data.catalog.focalLengthMm && data.catalog.focalLengthMm.design) || null;
    // (rounded as they are written, so that a packed catalog entry gives back the same text)
    iris.sd = pbrtFmt(iris.sd);
    info.stations.push({ station: s, efl: pbrtFmt(efl), statedFocal: stated, fNumber: +fNumber.toPrecision(3), label: st && st.label ? st.label : '', stopSd: iris.sd, how, notes, rows });
  });
  return info;
}

const lensStationText = (info, st) => formatPBRT(info.name, info.subtitle, info.key, info.zoom, st, st.rows);

// All lenses of a lens data file, [{ station, efl, statedFocal, text }] in the PBRT row format of parsePBRTLens
function lensDataToPBRT(text, fallbackTitle = 'uploaded lens') {
  const info = lensDataStations(text, fallbackTitle);
  return info.stations.map(st => ({ station: st.station, efl: st.efl, statedFocal: st.statedFocal, text: lensStationText(info, st) }));
}

// ---- The lens catalog (data/lenses.json, written by tools/buildLensCatalog.js) -------------------------------
// One entry per lens file, all zoom stations together:
//   nm name, sb subtitle, k key, z zoom (bool), st stations [{ e efl, n f-number, l label, s stop radius, h how }],
//   r rows [R, N, aperture diameter, Abbe, label] (the stop's label is "STO"), t thickness of each row (a number, or one
//   per station when it differs), nt notes {asphere, diffractive, annular: [labels]}
function catalogRows(e, s) {
  return e.r.map((r, k) => ({
    iris: r[4] === 'STO', R: r[0], n: r[1], sd: r[4] === 'STO' ? e.st[s].s : r[2] / 2, vd: r[3], label: r[4],
    t: Array.isArray(e.t[k]) ? e.t[k][s] : e.t[k],
  }));
}
function catalogLensText(e, s = 0) {
  const st = e.st[s];
  return formatPBRT(e.nm, e.sb, e.k, e.z, { efl: st.e, fNumber: st.n, label: st.l, stopSd: st.s, how: st.h, notes: e.nt }, catalogRows(e, s));
}

// ---- Any lens file -> PBRT rows ----------------------------------------------
// Three forms: a lens data file (.ts), the PBRT rows of this program (what "Download lens" writes: four or five
// numbers per row) and ".fx" rows (radius thickness material ...). Returns the lens texts, one per zoom station.
function looksLikePBRT(text) {
  const rows = text.split(/\r?\n/).map(l => l.split('#')[0].split('//')[0].trim()).filter(Boolean).map(l => l.split(/\s+/)).filter(t => t.length >= 4);
  return rows.length > 0 && rows.every(t => [0, 1, 3].every(k => Number.isFinite(Number(t[k]))) && Number.isFinite(Number(t[2])) && Number(t[2]) >= 0 && Number(t[2]) < 4);
}

function lensFileToPBRT(text, fileName = 'uploaded lens') {
  const title = fileName.replace(/\.[^.]*$/, '').replace(/\.data$/, '');
  if (looksLikeLensData(text)) return lensDataToPBRT(text, title).map(r => r.text);
  if (looksLikePBRT(text)) {
    const hasTitle = text.split(/\r?\n/).some(l => l.trim().startsWith('#'));
    return [(hasTitle ? '' : `# ${title.replace(/[#<>&"]/g, '')}\n`) + text.replace(/\r\n/g, '\n').trim() + '\n'];
  }
  return [fxToPBRT(text, title)];
}

// The loaded lens in the PBRT row format (as in pbrtDat.js): indentation removed, a title comment first
function lensToDat(text) {
  const lines = text.replace(/\r\n/g, '\n').split('\n').map(l => l.trim());
  while (lines.length && !lines[0]) lines.shift();
  while (lines.length && !lines[lines.length - 1]) lines.pop();
  if (!lines.length || !lines[0].startsWith('#')) lines.unshift('# lens');
  if (!lines.some(l => /^#\s*radius\b/i.test(l))) {
    const first = lines.findIndex(l => l && !l.startsWith('#'));
    lines.splice(first < 0 ? lines.length : first, 0, '# radius thickness N aperture(diameter) [Abbe number]');
  }
  return lines.join('\n') + '\n';
}
