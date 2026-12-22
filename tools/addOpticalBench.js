// Adds the prescriptions of a folder of Photons to Photos "Optical Bench" text files to the lens catalog:
//
//   node tools/addOpticalBench.js [lens_txt] [data/lenses.json] [--dry] [--report file.txt]
//
// A lens that is already in the catalog is not added again: same patent and example, or (whatever the patent) the same
// radii up to scale. Only lenses are added: converters, extenders, attachments and mirror lenses are skipped.
// The entries it writes have ids "opticalbench/..."; they are replaced on every run, so run it again after
// tools/buildLensCatalog.js (which writes the file from scratch).
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const args = process.argv.slice(2);
const opt = name => {
  const i = args.indexOf(name);
  return i < 0 ? undefined : args.splice(i, name === '--report' ? 2 : 1)[name === '--report' ? 1 : 0];
};
const dry = !!opt('--dry'), reportFile = opt('--report');
const root = path.join(__dirname, '..');
const srcDir = args[0] || path.join(root, 'lens_txt');
const catFile = args[1] || path.join(root, 'data', 'lenses.json');

const ctx = vm.createContext({ console, Math, Number, SENSOR_WIDTH: 36 });
for (const f of ['optics.js', 'lens.js', 'lensData.js']) vm.runInContext(fs.readFileSync(path.join(root, 'src', f), 'utf8') + '\n;', ctx, { filename: f });
vm.runInContext('globalThis.api = { paraxialRows, catalogLensText, buildLensModel }', ctx);
const api = ctx.api;

const num = v => +Number(v).toPrecision(8);
const value = s => {
  const t = String(s === undefined ? '' : s).trim().replace(',', '.');
  return /^infinity$/i.test(t) ? Infinity : t === '' ? NaN : parseFloat(t);
};

// ---- Reading a file ---------------------------------------------------------------
function readSections(text) {
  const sections = {};
  let name = null;
  for (const line of text.replace(/\r/g, '').split('\n')) {
    const m = /^(!?)\[([^\]]+)\]/.exec(line);
    if (m) { name = m[1] ? null : m[2].trim(); if (name) sections[name] = sections[name] || []; continue; }
    if (name && line.trim()) sections[name].push(line.split('\t'));
  }
  return sections;
}
const keyValues = rows => new Map((rows || []).map(r => [r[0].trim(), r.slice(1).map(c => c.trim())]));

const CONVERTER = /tele\s*-?\s*converter|\bconverter\b|speed\s*-?\s*booster|\battachment\b|extender\s*(ef|rf)|\bTC[- ]?[\dE]|\bTC800|\d\.\dx\s*TC\b|\bXF[\d.]+X TC\b|\b[TW]CL-X|\bwith main lens\b|\bMutar\b|close-?up lens|\bwith\b.*\b(TC|speed booster)\b|\bwith \d+(\.\d+)?mm f/i;
// a teleconverter built into the lens ("180-400mm f/4E TC1.4 FL", "150-400mm F4.5 TC1.25x IS") does not make it a converter
const BUILT_IN_TC = /\bTC ?\d\.\d+x? (FL|IS)\b/i;
class Skip extends Error {}
const skip = why => { throw new Skip(why); };

// One file -> { title, stations: [{ efl, fNumber, label, stopSd, how, rows }], notes, imageHeight, statedFocal }
function readLens(file, text) {
  const s = readSections(text);
  const title = ((keyValues(s['descriptive data']).get('title') || [])[0] || '').replace(/\s+/g, ' ').trim();
  const type = (keyValues(s.constants).get('Type') || [])[0];
  if (type === 'RCL' || type === 'FCL' || type === 'FCL+ML' || (!BUILT_IN_TC.test(title) && (CONVERTER.test(title) || /TCP?\.txt$/i.test(file)))) skip('converter / extender / attachment');
  const vars = keyValues(s['variable distances']);
  const data = s['lens data'] || [];
  if (data.some(r => value(r[3]) < 0)) skip('mirror');
  if (!data.some(r => (r[1] || '').trim() === 'AS')) skip('no aperture stop');

  // value of a thickness / diameter cell in state (column) c: a number or the name of a variable distance
  const cell = (str, c) => {
    const t = String(str || '').trim();
    const row = vars.get(t);
    if (!row) return value(t);
    return value(row[c] !== undefined && row[c] !== '' ? row[c] : row[0]);
  };

  // the states at infinity focus, one per focal length
  const focal = (vars.get('Focal Length') || []).map(value);
  const nCols = Math.max(1, focal.filter(v => !Number.isNaN(v)).length);
  const d0 = vars.get('d0') || [];
  let cols = [...Array(nCols).keys()].filter(c => !d0[c] || value(d0[c]) === Infinity);
  if (!cols.length) cols = [0];
  cols = cols.filter((c, i) => !cols.slice(0, i).some(p => Math.abs(focal[p] / focal[c] - 1) < 0.01));

  const asph = new Set((s['aspherical data'] || []).map(r => r[0].trim()));
  const notes = {};
  const stations = cols.map(c => {
    const rows = [];
    let n = 1;                       // index in front of the next surface
    for (const r of data) {
      const label = r[0].trim(), R = (r[1] || '').trim();
      const t = cell(r[2], c);
      if (Number.isNaN(t)) skip(`thickness "${(r[2] || '').trim()}" has no value`);
      const last = rows[rows.length - 1];
      if (R === 'AS') {
        if (n > 1) skip('stop inside a glass element');
        const dia = value(vars.get('Aperture Diameter') ? vars.get('Aperture Diameter')[c] : r[4]) || value(r[4]);
        rows.push({ label: 'STO', iris: true, R: 0, t, n: 1, vd: 0, sd: dia > 0 ? dia / 2 : 0 });
        continue;
      }
      const flat = R === 'CG' || R === 'FS' || R === 'OS';
      let next = R === 'FS' || R === 'OS' ? n : value(r[3]);
      if (Number.isNaN(next)) next = 1;
      if (next > 3) { next = n; (notes.diffractive = notes.diffractive || new Set()).add(label); }   // diffractive surface written as a very high index
      let radius = flat ? 0 : value(R);
      if (Number.isNaN(radius)) skip(`radius "${R}" is not a number`);
      if (!Number.isFinite(radius) || Math.abs(radius) >= 1e10) radius = 0;
      // a surface without a change of index does nothing (field stops, dummy surfaces): only its thickness counts
      if (Math.abs(next - n) < 1e-6) { if (last) last.t += t; continue; }
      const sd = value(r[4]) / 2;
      if (!(sd > 0)) skip(`surface ${label} has no diameter`);
      const vd = next > 1.0001 ? value(r[5]) : 0;
      if (asph.has(label)) (notes.asphere = notes.asphere || new Set()).add(label);
      rows.push({ label, iris: false, R: radius, t, n: next, vd: vd > 0 ? vd : 0, sd });
      n = next;
    }
    if (rows.length < 3) skip('no lens surfaces');

    const { efl, yStop } = api.paraxialRows(rows);
    if (!(efl > 0) || !Number.isFinite(efl)) skip('not a focal lens (afocal or negative focal length)');
    const iris = rows.find(r => r.iris);
    const fNo = value((vars.get('F-Number') || [])[c]);
    let how = 'published';
    if (!(iris.sd > 0)) {
      if (!(fNo > 0 && yStop > 0)) skip('stop diameter unknown');
      iris.sd = efl / (2 * fNo) * yStop;
      how = `from f/${+fNo.toPrecision(3)}`;
    }
    iris.sd = num(iris.sd);
    return { efl: num(efl), fNumber: fNo > 0 ? +fNo.toPrecision(3) : +(efl * yStop / (2 * iris.sd)).toPrecision(2), stopSd: iris.sd, how, stated: focal[c], rows };
  });
  if (stations.some(st => st.rows.length !== stations[0].rows.length)) skip('zoom states with different surfaces');
  const ih = value((vars.get('Image Height') || [])[0]);
  // underwater lenses declare the medium in front; the tracer (and the focal length computed here) has air there
  const water = keyValues(s.constants).has('ObjectGlass');
  return { title, stations, notes, imageHeight: ih, water };
}

// ---- Patent, product name, maker, year, format -------------------------------------
// "US 2013/0314585 A1", "US20130314585", "US002896506", "JP S57-1234" -> "US20130314585", "US2896506", "JP19821234"
function patentKeys(str) {
  const out = new Set();
  const re = /\b(US|JP|DE|GB|FR|CH|CN|EP|WO|KR|RU|AT|SU)[\s-]*(?:(S|H)\s?(\d{1,2})[-\/](\d+)|((?:19|20)\d\d)[-\/ ](\d{3,7})|(\d[\d,]*\d))/g;
  let m;
  while ((m = re.exec(String(str).replace(/\bPatent\b/gi, '')))) {
    if (m[2]) out.add(m[1] + ((m[2] === 'S' ? 1925 : 1988) + +m[3]) + String(+m[4]));
    else if (m[5]) out.add(m[1] + m[5] + String(+m[6]));
    else {
      const digits = m[7].replace(/,/g, '').replace(/^0+/, '');
      // a publication number written without separator: year, then the serial with leading zeros
      const pub = /^((?:19|20)\d\d)(\d{6,7})$/.exec(digits);
      out.add(m[1] + (pub ? pub[1] + String(+pub[2]) : digits));
    }
  }
  return out;
}
const exampleOf = str => {
  const m = /(?:example|embodiment|ejemplo|beispiel)\s*\.?\s*(?:no\.?\s*)?(\d+[A-Z]?)\b/i.exec(str);
  return m ? m[1].toUpperCase() : /\b(sole|only)\b/i.test(str) ? '1' : '';
};

// "US 8,416,506 Example 6 (Nikon AF-S ...)" -> name "Nikon AF-S ...", source "US 8,416,506 Example 6"
function splitTitle(title) {
  const open = title.indexOf('(');
  if (open < 0) return { name: title, source: title };
  const inside = title.slice(open + 1, title.lastIndexOf(')') > open ? title.lastIndexOf(')') : undefined).trim();
  const before = title.slice(0, open).trim();
  return patentKeys(inside).size && !patentKeys(before).size ? { name: before, source: inside } : { name: inside, source: before };
}

const MAKERS = [
  [/zeiss.*jena|jena/i, 'Carl Zeiss Jena'], [/zeiss/i, 'Carl Zeiss Oberkochen'], [/schneider/i, 'Schneider-Kreuznach'],
  [/pentax|takumar/i, 'Pentax'], [/nikon|nikkor/i, 'Nikon'], [/fuji/i, 'Fujifilm'], [/voigtl/i, 'Voigtländer'],
  [/meyer/i, 'Meyer Optik Görlitz'], [/angenieux|angénieux/i, 'P. Angénieux'], [/cosina/i, 'Cosina'], [/venus|laowa/i, 'Laowa'],
  [/zhong\s*yi|mitakon/i, 'Zhong Yi'], [/\birix\b/i, 'Irix'], [/taylor.*hobson|cooke/i, 'Cooke'], [/konica minolta.*\b(MD|MC|AF)\b/i, 'Minolta'],
];
function makerOf(name, known) {
  for (const [re, mk] of MAKERS) if (re.test(name)) return mk;
  const first = name.split(/[\s,]+/)[0];
  const hit = known.find(k => k.toLowerCase() === first.toLowerCase()) || known.find(k => new RegExp(`\\b${k.replace(/[^\w ]/g, '.')}\\b`, 'i').test(name));
  return hit || (/^[A-Z]{2}\b|^\d/.test(name) ? 'Unattributed' : first);
}

// Publication year: in the number for applications, from the number series for granted US patents
const US_GRANTS = [[1920, 1326899], [1925, 1521590], [1930, 1742181], [1935, 1985878], [1940, 2185170], [1945, 2366154], [1950, 2492944],
  [1955, 2698434], [1960, 2919443], [1965, 3163865], [1970, 3487470], [1971, 3551909], [1972, 3631539], [1973, 3707729], [1974, 3781914],
  [1975, 3858241], [1976, 3930271], [1977, 4000520], [1978, 4065812], [1979, 4131952], [1980, 4180867], [1981, 4242757], [1982, 4308622],
  [1983, 4366579], [1984, 4423523], [1985, 4490885], [1986, 4562596], [1987, 4633526], [1988, 4716594], [1989, 4794652], [1990, 4890335],
  [1991, 4980927], [1992, 5077836], [1993, 5175886], [1994, 5274846], [1995, 5377359], [1996, 5479658], [1997, 5590420], [1998, 5704062],
  [1999, 5855021], [2000, 6009555], [2001, 6167569], [2002, 6334220], [2003, 6502244], [2004, 6671884], [2005, 6836899], [2006, 6981282],
  [2007, 7155746], [2008, 7313829], [2009, 7472428], [2010, 7640598], [2011, 7861317], [2012, 8087094], [2013, 8341762], [2014, 8621662],
  [2015, 8925112], [2016, 9226437], [2017, 9532496], [2018, 9854721], [2019, 10165721], [2020, 10524402], [2021, 10881042],
  [2022, 11212952], [2023, 11540434], [2024, 11857110], [2025, 12185691], [2026, 12514000]];
function yearOf(keys) {
  for (const k of keys) {
    const app = /^[A-Z]{2}((?:19|20)\d\d)\d{1,7}$/.exec(k);
    if (app && +app[1] <= new Date().getFullYear() && !(k.startsWith('US') && k.length < 12)) return +app[1];
  }
  for (const k of keys) {
    const n = /^US(\d{7,8})$/.exec(k);
    if (n) { const hit = US_GRANTS.filter(([, first]) => +n[1] >= first).pop(); if (hit) return hit[0]; }
  }
  return 0;
}

const formatOf = d => (d >= 40 && d <= 45 ? '135-full-frame' : d >= 26 && d <= 31 ? 'aps-c' : d >= 21 && d <= 23 ? 'four-thirds' : d >= 53 && d <= 57 ? '44x33' : '');

// ---- Same lens? ---------------------------------------------------------------------
// Curved surfaces as radius / focal length (the scale of a prescription does not matter)
const shape = (rows, efl) => rows.filter(r => r[0] !== 0 && r[4] !== 'STO').map(r => r[0] / efl);
// share of the radii of the longer list found, in order, in the other (longest common subsequence, 1.5 % tolerance)
function likeness(a, b) {
  if (Math.min(a.length, b.length) < 4 || Math.min(a.length, b.length) < 0.75 * Math.max(a.length, b.length)) return 0;
  let prev = new Array(b.length + 1).fill(0);
  for (const x of a) {
    const row = [0];
    b.forEach((y, j) => row.push(Math.abs(x - y) <= 0.015 * Math.abs(x) ? prev[j] + 1 : Math.max(prev[j + 1], row[j])));
    prev = row;
  }
  return prev[b.length] / Math.max(a.length, b.length);
}
const shapesOf = e => e.st.map(st => shape(e.r, st.e));
const sameShape = (a, b) => a.some(x => b.some(y => likeness(x, y) >= 0.85));

// ---- Run ------------------------------------------------------------------------------
const catalog = fs.existsSync(catFile) ? JSON.parse(fs.readFileSync(catFile, 'utf8')) : { source: '', lenses: [] };
const lenses = catalog.lenses.filter(e => !e.id.startsWith('opticalbench/'));
const makers = [...new Set(lenses.map(e => e.mk))];
const have = lenses.map(e => ({ e, keys: patentKeys(e.sb), ex: exampleOf(e.sb), shapes: shapesOf(e) }));

const skipped = {}, duplicates = [], added = [], suspect = [];
// product-scaled files ("...P.txt") first, so that of two versions of one example that one is kept
const files = fs.readdirSync(srcDir).filter(f => /\.txt$/i.test(f)).sort((a, b) => /P\.txt$/.test(b) - /P\.txt$/.test(a) || a.localeCompare(b));
for (const file of files) {
  let lens;
  try {
    lens = readLens(file, fs.readFileSync(path.join(srcDir, file), 'utf8'));
  } catch (err) {
    if (!(err instanceof Skip)) console.error(`${file}: ${err.stack}`);
    (skipped[err.message] = skipped[err.message] || []).push(file);
    continue;
  }
  const { name, source } = splitTitle(lens.title || file);
  const fileKey = patentKeys(file.split('_')[0]);
  const keys = new Set([...fileKey, ...patentKeys(source)]);
  const ex = exampleOf(lens.title) || exampleOf(file.replace(/_/g, ' '));
  const st0 = lens.stations[0];
  const rows = st0.rows.map(r => [num(r.R), r.iris ? 0 : num(r.n), r.iris ? 0 : num(2 * r.sd), r.vd ? num(r.vd) : 0, r.iris ? 'STO' : r.label]);
  const e = {
    id: `opticalbench/${file.replace(/\.txt$/i, '')}`,
    nm: name, sb: `${source}${lens.water ? ' (underwater lens, traced here in air)' : ''} · Photons to Photos Optical Bench`, k: '', z: lens.stations.length > 1,
    mk: makerOf(name, makers), y: yearOf(keys), mt: [], fm: formatOf(lens.imageHeight),
    el: st0.rows.filter((r, i, a) => !r.iris && r.n > 1.0001).length,
    ns: rows.length,
    st: lens.stations.map(st => ({ e: st.efl, n: st.fNumber, s: st.stopSd, h: st.how })),
    r: rows,
    t: st0.rows.map((r, k) => {
      const ts = lens.stations.map(st => num(st.rows[k].t));
      return ts.every(t => t === ts[0]) ? ts[0] : ts;
    }),
  };
  const shapes = shapesOf(e);

  // already there? the same radii up to scale, or the same patent and example
  let why = '';
  const twin = have.find(h => sameShape(shapes, h.shapes));
  if (twin) why = `same prescription as ${twin.e.id}`;
  else {
    for (const h of have) {
      if (![...keys].some(k => h.keys.has(k))) continue;
      if (ex && h.ex === ex) { why = `same patent and example as ${h.e.id}`; break; }
      // the other entry does not name its example: take it for this lens if focal length, f-number and size agree
      if (!h.ex && Math.abs(h.e.st[0].e / st0.efl - 1) < 0.03 && Math.abs(h.e.st[0].n / st0.fNumber - 1) < 0.05 && Math.abs(h.e.ns - e.ns) <= 3) {
        why = `same patent, focal length and f-number as ${h.e.id}`; break;
      }
    }
  }
  if (why) { duplicates.push(`${file}: ${why}`); continue; }

  const nt = {};
  for (const [k, labels] of Object.entries(lens.notes)) nt[k] = [...labels];
  if (Object.keys(nt).length) e.nt = nt;
  const f = e.st.map(st => st.e), fn = e.st.map(st => st.n).filter(Boolean);
  e.f = [Math.min(...f), Math.max(...f)].map(v => +v.toFixed(1));
  e.n = fn.length ? [Math.min(...fn), Math.max(...fn)] : [0, 0];
  if (!lens.water && lens.stations.some(st => st.stated > 0 && Math.abs(st.efl / st.stated - 1) > 0.05)) {
    suspect.push(`${file}: stated ${lens.stations.map(st => st.stated).join('/')} mm, computed ${lens.stations.map(st => st.efl.toFixed(1)).join('/')} mm`);
  }
  try {
    api.buildLensModel(api.catalogLensText(e, 0), 0);
  } catch (err) {
    e.bad = err.message;
  }
  added.push(e);
  have.push({ e, keys, ex, shapes });
}

if (!dry) {
  const note = 'Photons to Photos Optical Bench, added by tools/addOpticalBench.js';
  const source = catalog.source.includes(note) ? catalog.source : [catalog.source, note].filter(Boolean).join('; ');
  const body = [...lenses, ...added].map(e => JSON.stringify(e)).join(',\n');
  fs.mkdirSync(path.dirname(catFile), { recursive: true });
  fs.writeFileSync(catFile, `{"source":${JSON.stringify(source)},"lenses":[\n${body}\n]}\n`);
}

const lines = [`${files.length} files: ${added.length} ${dry ? 'would be added' : 'added'}, ${duplicates.length} already there, ${Object.values(skipped).reduce((n, a) => n + a.length, 0)} skipped`,
  `not loadable by the tracer: ${added.filter(e => e.bad).length}; focal length off by more than 5 %: ${suspect.length}`,
  ...Object.entries(skipped).map(([why, list]) => `skipped ${list.length}: ${why}`)];
console.log(lines.join('\n'));
if (reportFile) {
  fs.writeFileSync(reportFile, [...lines, '', 'ADDED', ...added.map(e => `${e.id} | ${e.mk} | ${e.nm} | ${e.y || ''}${e.bad ? ' | ' + e.bad : ''}`), '',
    'ALREADY THERE', ...duplicates, '', 'FOCAL LENGTH MISMATCH', ...suspect, '',
    ...Object.entries(skipped).flatMap(([why, list]) => [`SKIPPED: ${why}`, ...list, ''])].join('\n'));
}
