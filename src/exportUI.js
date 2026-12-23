// ===========================================================================
// exportUI.js — the fits made in this visit, and the export popup that puts a choice of them into one shader pack.
//
// Every fit is kept in memory (not stored: it is lost on reload), one per lens and size: the lens as it is and the
// same lens scaled to the 70° field of view are two entries. Fitting a lens again with other settings replaces its
// entry. loadLens (main.js) reuses an entry whose configuration is the one asked for. An entry also has its own
// "keep brightest ghosts" share and its switch for extra wavelengths: the controls show and change those of the loaded lens.
// ===========================================================================
const sessionFits = new Map();        // key -> { config, model, keep (%), xwave }
const exportSkipped = new Set();      // keys unticked in the popup

const sessionFitKey = config => `${config.fov70 ? 'scaled' : 'native'}\u0000${config.lens}`;

// The fitted model for exactly this configuration that covers at least `roi` mm of the sensor, or null
function sessionFitLoad(config, roi) {
  const entry = sessionFits.get(sessionFitKey(config));
  return entry && JSON.stringify(entry.config) === JSON.stringify(config) && entry.model.roi >= roi - 0.5 ? entry.model : null;
}
// Stores a fit and returns its entry. Ghost share and extra wavelengths: as in the entry it replaces, else `keep` (what the
// slider shows) and on
function sessionFitSave(config, model, keep) {
  const key = sessionFitKey(config);
  const old = sessionFits.get(key);
  const entry = { config, model, keep: old?.keep ?? keep, xwave: old?.xwave ?? true };
  sessionFits.set(key, entry);
  return entry;
}
function sessionFitSet(config, values) {
  const entry = sessionFits.get(sessionFitKey(config));
  if (entry) Object.assign(entry, values);
}

// The brightest `keep` % of the ghosts of a fit. An imported one has only the ghosts of its pack: `keep` counts from all
// the ghosts the fit had (model.imported.total)
const fitGhostTotal = model => (model.imported ? model.imported.total : model.ranking.length);
function keptGhosts(model, keep) {
  const kept = subsetGhosts(model, Math.min(1, keep / 100 * fitGhostTotal(model) / Math.max(1, model.ranking.length)));
  return model.imported ? Object.assign(kept, { FIT_GHOSTS: model.imported.total, TOTAL_GHOSTS: model.ALL_GHOSTS }) : kept;
}

const coatingName = model => (model.coatMode === 0 ? 'no coating' : model.coatMode === 1 ? 'single-layer coating' : model.coatName);

// What the popup and the shader menu say about one cached fit
// version: that of the current fit code (null: unknown)
function describeFit({ config, model, keep, xwave }, version = null) {
  const index = pbrtDatStrings.indexOf(config.lens);
  const size = config.fov70 ? '70° FOV' : 'native size';
  const name = `${lensLabel(config.lens, index).replace(/^\d+\.\s*/, '')} [${size}]`;
  const M = keptGhosts(model, keep), pack = model.imported, total = fitGhostTotal(model);
  const share = pack ? Math.min(keep, Math.ceil(100 * M.NUM_GHOSTS / total)) : keep;
  return {
    index, name, M, xwave,
    fit: { config, keep: share, total, version: pack ? pack.version : version },
    summary: `${M.NUM_GHOSTS} ghosts, ${coatingName(model)}`,
    details: [
      `${M.NUM_GHOSTS} of ${total} ghosts (brightest ${share} %)`,
      `${model.NUM_SURFACES} surfaces`,
      `focal length ${model.FOCAL_LENGTH.toFixed(1)} mm`,
      coatingName(model),
      `${model.BASE_ZONES} zones to ${(model.MAX_ZONE_ANGLE * 180 / Math.PI).toFixed(1)}° (${config.zauto ? 'auto' : 'manual'})`,
      `${model.NCH} wavelengths`,
      `Abbe numbers ${config.abbe ? 'on' : 'off'}`,
      ...(pack ? [`imported (${pack.precision}, degree ${pack.degree}${version && pack.version !== version ? ', made with another version of the fit code' : ''})`] : []),
    ].join(' · '),
  };
}

// The controls back to a cached fit's configuration, and that fit back on the GPU
function loadCachedFit(config) {
  const { model } = sessionFits.get(sessionFitKey(config));
  const index = pbrtDatStrings.indexOf(config.lens);
  $('lensSel').value = index;
  ['fov70', 'ch5', 'abbe', 'zauto'].forEach(id => { $(id).checked = config[id]; });
  $('coat').value = config.coat;
  if (config.coat === 'custom') $('coatCustom').value = config.coatCustom;
  showCustomCoating();
  if (!config.zauto) { $('zmax').value = config.zmax; $('zcount').value = config.zcount; }
  showExport(false);
  $('info').dataset.b = '';
  return loadLens(index, { fit: model });
}

// The entries of the popup, in the order they are exported (the LENS_ID order)
let exportRows = [];

let fitVersion = null;   // of the current fit code
function renderExport() {
  exportRows = [...sessionFits.entries()].map(([key, entry]) => ({ key, config: entry.config, ...describeFit(entry, fitVersion) }));
  const keys = exportRows.map(r => r.key);
  $('expList').innerHTML = exportRows.map((r, i) => `<div class="catRow" data-i="${i}">` +
    `<input type="checkbox" id="exp${i}"${exportSkipped.has(keys[i]) ? '' : ' checked'}>` +
    `<label class="catMain" for="exp${i}"><b>${catEsc(r.name)}</b>` +
    `<div class="expDetails">${catEsc(r.details)}</div></label>` +
    (r.M.NCH === 3 ? `<label class="expWave" title="Up to 5 or 7 wavelengths for the ghosts of this lens whose colours come apart (the switch is also in the shader menu)"><input type="checkbox" class="expX"${r.xwave ? ' checked' : ''}> Extra wavelengths</label>` : '') +
    `<div class="catAct"><button class="expLoad" title="Set the controls to this fit and load it, to adjust its settings"${isBusy ? ' disabled' : ''}>Load</button>` +
    '<button class="expRemove" title="Drop this fit from the list">Remove</button></div></div>').join('');
  $('expGlobal').textContent = `For every lens, from the current controls: polynomial degree ${getVal('deg')}, grid ${getVal('grid')}, ` +
    `flare image 1/${getVal('gres')} resolution. ` +
    'Sun size, iris, blades, blade roundness, intensity, upsampling and the wavelengths of dispersive ghosts start at their current values and can be changed in the shader menu.';
  updateExportCount();
}

const exportChosen = () => exportRows.filter(r => !exportSkipped.has(r.key));
function updateExportCount() {
  const n = exportChosen().length;
  $('expCount').textContent = `${n} of ${exportRows.length} fit${exportRows.length === 1 ? '' : 's'} selected`;
  $('expGo').disabled = !n;
}

function showExport(show) {
  $('expPopup').classList.toggle('show', show);
  if (show) {
    $('expError').textContent = '';
    renderExport();
    if (!fitVersion) fitCodeVersion().then(v => { if (v) { fitVersion = v; renderExport(); } });
  }
}

// ---- Import of an exported pack (packImport.js) --------------------------------------------
// Its fits join the list (each replaces the fit of the same lens and size) and are ticked, the others are not, so that
// exporting again gives the same pack. The controls get the settings of the pack, and its selected lens is loaded.
async function importPack(file) {
  const say = text => { $('expError').textContent = text; };
  if (isBusy) { say('Wait for the current fit to finish before importing.'); return; }
  $('expImport').disabled = true;
  say(`Reading ${file.name}…`);
  try {
    const { fits, failed, settings, precision } = await readFlarePack(await file.arrayBuffer());
    const problems = failed.map(f => `${f.name}: ${f.reason}`).join('; ');
    if (!fits.length) throw new Error(problems || 'no lenses in it');
    if (isBusy) throw new Error('a fit was started meanwhile');
    addLenses(fits.map(f => f.config.lens));
    const keys = fits.map(f => sessionFitKey(f.config)), replaced = keys.filter(k => sessionFits.has(k)).length;
    [...sessionFits.keys()].forEach(k => exportSkipped.add(k));
    fits.forEach(({ config, model, keep, xwave }, i) => {
      sessionFits.delete(keys[i]);          // (to the end: the order of the list is that of LENS_ID)
      sessionFits.set(keys[i], { config, model, keep, xwave });
      exportSkipped.delete(keys[i]);
    });
    applyPackControls(settings, precision);
    const current = fits.find(f => f.id === settings.lensId) || fits[0];
    await loadCachedFit(current.config);
    if (settings.irisOpen !== null) setControl('iris', settings.irisOpen * M.LENS[M.IRIS_IDX][3]);
    showExport(true);
    say(`Imported ${fits.length} lens${fits.length === 1 ? '' : 'es'} from ${file.name}` +
      (replaced ? `, replacing ${replaced} fit${replaced === 1 ? '' : 's'} of the list` : '') + '. Load one to change it.' +
      (problems ? ` Not imported: ${problems}` : ''));
  } catch (e) {
    console.error(e);
    say(`Could not import ${file.name}: ${e.message}`);
  }
  $('expImport').disabled = false;
}

// Sets a slider or select; values it cannot have are ignored (select) or moved to the nearest one (slider)
function setControl(id, value) {
  const el = $(id);
  if (value === null || !Number.isFinite(value) || (el.tagName === 'SELECT' && ![...el.options].some(o => +o.value === value))) return;
  el.value = value;
  if (el.type === 'range') updateLabel(id);
}
function applyPackControls({ controls, traced }, precision) {
  Object.entries(controls).forEach(([id, value]) => setControl(id, value));
  if (traced) $('method').value = 2;
  else if (getVal('method') === 2) $('method').value = 3;
  $('exportPrec').value = precision;
  $('gres').onchange();
}

async function runExport() {
  $('expGo').disabled = true;
  fitVersion = fitVersion || await fitCodeVersion();
  renderExport();
  const chosen = exportChosen();
  // the loaded lens is the one selected in the shader menu at first
  const current = chosen.findIndex(r => appliedFit && r.key === sessionFitKey(appliedFit));
  try {
    const settings = { ...exportSettings(), lensId: Math.max(0, current) };
    const { cfg, memory } = exportFlareFiles(chosen, getVal('deg'), $('exportPrec').value, settings);
    showExport(false);
    $('info').dataset.b = `\nExported ${chosen.length} lens${chosen.length === 1 ? '' : 'es'}: ${$('exportPrec').value} data, ` +
      `grid ${cfg.N}, ${cfg.passes.length} compute passes, flare image 1/${cfg.div} resolution, ` +
      `GPU memory ${[...new Set([Math.min(...memory), Math.max(...memory)].map(flareMiB))].join(' to ')} MiB${memory.length > 1 ? ', depending on the selected lens' : ''}`;
  } catch (e) {
    console.error(e);
    $('expError').textContent = 'Export failed: ' + e.message;
  }
}

$('expImport').onclick = () => $('expFile').click();
$('expFile').onchange = e => {
  const file = e.target.files[0];
  e.target.value = '';
  if (file) importPack(file);
};
$('exportFit').onclick = () => { if (M) showExport(true); };
$('expClose').onclick = () => showExport(false);
$('expPopup').onclick = e => { if (e.target === $('expPopup')) showExport(false); };
addEventListener('keydown', e => { if (e.key === 'Escape' && $('expPopup').classList.contains('show')) showExport(false); });
$('expGo').onclick = runExport;
$('expList').onchange = e => {
  const row = e.target.closest('.catRow');
  if (!row) return;
  const { key, config } = exportRows[+row.dataset.i];
  if (e.target.classList.contains('expX')) {
    sessionFitSet(config, { xwave: e.target.checked });
    exportRows[+row.dataset.i].xwave = e.target.checked;
    if (appliedFit && key === sessionFitKey(appliedFit)) $('xwave').checked = e.target.checked;
    return;
  }
  if (e.target.checked) exportSkipped.delete(key);
  else exportSkipped.add(key);
  updateExportCount();
};
$('expList').onclick = e => {
  const row = e.target.closest('.catRow');
  if (!row) return;
  const r = exportRows[+row.dataset.i];
  if (e.target.classList.contains('expLoad') && !isBusy) loadCachedFit(r.config);
  if (e.target.classList.contains('expRemove')) { sessionFits.delete(r.key); renderExport(); }
};
