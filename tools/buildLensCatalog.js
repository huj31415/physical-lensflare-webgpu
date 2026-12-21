// Builds data/lenses.json, the catalog of the "Lens catalog" popup, from the lens data files of
// https://github.com/ronbuening/LensVisualizer (src/lens-data/**/*.data.ts):
//
//   git clone --depth 1 https://github.com/ronbuening/LensVisualizer.git
//   node tools/buildLensCatalog.js LensVisualizer/src/lens-data [data/lenses.json]
//
// Every file goes through src/lensData.js (the same converter as an uploaded .data.ts); the files are only read as text,
// nothing in them is executed. Each lens is checked: the packed form must decode to exactly the converter's text, and
// the lens must fit the limits of the ghost tracer (otherwise it is listed as not loadable, with the reason).
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const [, , srcDir, outArg] = process.argv;
if (!srcDir) {
  console.error('usage: node tools/buildLensCatalog.js <LensVisualizer/src/lens-data> [out.json]');
  process.exit(1);
}
const out = outArg || path.join(__dirname, '..', 'data', 'lenses.json');
const srcRoot = path.join(__dirname, '..', 'src');

const ctx = vm.createContext({ console, Math, Number, SENSOR_WIDTH: 36 });
for (const f of ['optics.js', 'lens.js', 'lensData.js']) vm.runInContext(fs.readFileSync(path.join(srcRoot, f), 'utf8') + '\n;', ctx, { filename: f });
vm.runInContext('globalThis.api = { lensDataStations, lensStationText, catalogLensText, buildLensModel }', ctx);
const api = ctx.api;

function walk(dir, acc = []) {
  for (const e of fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) walk(p, acc);
    else if (e.name.endsWith('.data.ts')) acc.push(p);
  }
  return acc;
}

const titleCase = s => s.replace(/-/g, ' ').replace(/\b[a-z]/g, c => c.toUpperCase());
const num = v => +Number(v).toPrecision(8);
const lenses = [];
const skipped = {};
const skip = (why, file) => (skipped[why] = skipped[why] || []).push(file);

for (const file of walk(srcDir)) {
  const rel = path.relative(srcDir, file).replace(/\\/g, '/');
  let info;
  try {
    info = api.lensDataStations(fs.readFileSync(file, 'utf8'), path.basename(file));
  } catch (e) {
    skip(e.message.replace(/surface \S+/, 'surface …').replace(/ at line \d+/, ''), rel);
    continue;
  }
  const d = info.data, cat = d.catalog || {};
  if (d.visible === false) { skip('hidden in the LensVisualizer catalog (visible: false)', rel); continue; }
  const st0 = info.stations[0];
  const nRows = st0.rows.length;

  const e = {
    id: rel.replace(/\.data\.ts$/, ''),
    nm: info.name, sb: info.subtitle, k: info.key, z: info.zoom,
    mk: d.maker || titleCase(rel.split('/')[0]),
    y: d.source && d.source.patentYear || 0,
    mt: cat.lensMounts || [], fm: cat.imageFormat || '',
    el: cat.elementCount || (d.elements || []).length,
    ns: nRows,
    st: info.stations.map(st => {
      const o = { e: num(st.efl), n: st.fNumber, s: num(st.stopSd), h: st.how };
      if (st.label) o.l = st.label;
      return o;
    }),
    r: st0.rows.map(r => [num(r.R), r.iris ? 0 : num(r.n), r.iris ? 0 : num(2 * r.sd), r.vd ? num(r.vd) : 0, r.iris ? 'STO' : r.label]),
    t: st0.rows.map((r, k) => {
      const ts = info.stations.map(st => num(st.rows[k].t));
      return ts.every(t => t === ts[0]) ? ts[0] : ts;
    }),
  };
  const notes = {};
  for (const [key, labels] of Object.entries(st0.notes)) if (labels.length) notes[key] = labels;
  if (Object.keys(notes).length) e.nt = notes;
  const f = e.st.map(s => s.e), fn = e.st.map(s => s.n).filter(Boolean);
  e.f = [Math.min(...f), Math.max(...f)].map(v => +v.toFixed(1));
  e.n = fn.length ? [Math.min(...fn), Math.max(...fn)] : [0, 0];

  // the packed form must give back the converter's text, station by station
  info.stations.forEach((st, s) => {
    if (api.catalogLensText(e, s) !== api.lensStationText(info, st)) throw new Error(`${rel}: packed station ${s} differs`);
  });
  // can the ghost tracer take it? (surface and step limits, see lens.js)
  try {
    api.buildLensModel(api.catalogLensText(e, 0), 0);
  } catch (err) {
    e.bad = err.message;
  }
  lenses.push(e);
}

fs.mkdirSync(path.dirname(out), { recursive: true });
const body = lenses.map(e => JSON.stringify(e)).join(',\n');
fs.writeFileSync(out, `{"source":"https://github.com/ronbuening/LensVisualizer (src/lens-data), converted by tools/buildLensCatalog.js","lenses":[\n${body}\n]}\n`);

const stationsTotal = lenses.reduce((n, e) => n + e.st.length, 0);
console.log(`${lenses.length} lenses (${stationsTotal} zoom stations) -> ${out}, ${(fs.statSync(out).size / 1e6).toFixed(2)} MB`);
console.log(`not loadable by the tracer: ${lenses.filter(e => e.bad).length}`);
for (const [why, files] of Object.entries(skipped)) console.log(`skipped ${files.length}: ${why} (${files.slice(0, 3).join(', ')}${files.length > 3 ? ', ...' : ''})`);
