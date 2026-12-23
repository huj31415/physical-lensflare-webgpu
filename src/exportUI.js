// ===========================================================================
// exportUI.js — the fits made in this visit, and the export popup that puts a choice of them into one shader pack.
//
// Every fit is kept in memory (not stored: it is lost on reload), one per lens and size: the lens as it is and the
// same lens scaled to the 70° field of view are two entries. Fitting a lens again with other settings replaces its
// entry. loadLens (main.js) reuses an entry whose configuration is the one asked for. An entry also has its own
// "keep brightest ghosts" share, its switch for extra wavelengths and its list of ghosts to leave out of the export: the
// controls show and change those of the loaded lens.
// ===========================================================================
const sessionFits = new Map();        // key -> { config, model, keep (%), xwave, excluded (ghostKeys) }
const exportSkipped = new Set();      // keys unticked in the popup

const sessionFitKey = config => `${config.fov70 ? 'scaled' : 'native'}\u0000${config.lens}`;

// The fitted model for exactly this configuration that covers at least `roi` mm of the sensor, or null
function sessionFitLoad(config, roi) {
  const entry = sessionFits.get(sessionFitKey(config));
  return entry && JSON.stringify(entry.config) === JSON.stringify(config) && entry.model.roi >= roi - 0.5 ? entry.model : null;
}
// Stores a fit and returns its entry. Ghost share, extra wavelengths and excluded ghosts: as in the entry it replaces, else
// `keep` (what the slider shows), on and none
function sessionFitSave(config, model, keep) {
  const key = sessionFitKey(config);
  const old = sessionFits.get(key);
  const entry = { config, model, keep: old?.keep ?? keep, xwave: old?.xwave ?? true, excluded: old?.excluded ?? [] };
  sessionFits.set(key, entry);
  return entry;
}
function sessionFitSet(config, values) {
  const entry = sessionFits.get(sessionFitKey(config));
  if (entry) Object.assign(entry, values);
}

// The brightest `keep` % of the ghosts of a fit. An imported one has only the ghosts of its pack: `keep` counts from all
// the ghosts the fit had (model.imported.total). For the export: without the `excluded` ones,
// and of the rest at most `cap`
const fitGhostTotal = model => (model.imported ? model.imported.total : model.ranking.length);
function keptGhosts(model, keep, cap = Infinity, excluded = []) {
  const total = fitGhostTotal(model);
  const ranking = model.ranking.slice(0, Math.max(1, Math.ceil(keep / 100 * total - 1e-9)))
    .filter(({ g }) => !excluded.includes(ghostKey(model, g))).slice(0, cap);
  const kept = subsetGhosts(Object.assign({}, model, { ranking }), 1);
  return Object.assign(kept, { ranking: model.ranking, FIT_GHOSTS: total }, model.imported ? { TOTAL_GHOSTS: model.ALL_GHOSTS } : {});
}
// A ghost by the two surfaces it is reflected at: the same after a refit and in an imported pack
const ghostKey = (model, g) => String(model.ghosts[g]);

// The ghost limit of the popup, for each lens (empty or below 1: none)
const exportGhostCap = () => { const n = Math.floor(+$('expCap').value); return n >= 1 ? n : Infinity; };

const coatingName = model => (model.coatMode === 0 ? 'no coating' : model.coatMode === 1 ? 'single-layer coating' : model.coatName);

// What the popup and the shader menu say about one cached fit
// version: that of the current fit code (null: unknown)
// cap: most ghosts to export
function describeFit({ config, model, keep, xwave, excluded }, version = null, cap = Infinity) {
  const index = pbrtDatStrings.indexOf(config.lens);
  const size = config.fov70 ? '70° FOV' : 'native size';
  const name = `${lensLabel(config.lens, index).replace(/^\d+\.\s*/, '')} [${size}]`;
  const M = keptGhosts(model, keep, cap, excluded), pack = model.imported, total = fitGhostTotal(model);
  // The share down to the dimmest exported ghost: below `keep` when capped, or when the pack had fewer. (Excluded ghosts
  // that a pack does not have any more count as well, so that the share is the same after an import)
  const uncapped = keptGhosts(model, keep, Infinity, excluded).NUM_GHOSTS;
  const keys = model.ranking.map(({ g }) => ghostKey(model, g));
  const last = M.NUM_GHOSTS ? keys.indexOf(ghostKey(M, M.NUM_GHOSTS - 1)) + 1 : 0;
  const share = Math.max(1, Math.min(keep, Math.ceil(100 * (last + excluded.filter(k => !keys.includes(k)).length) / total)));
  return {
    index, name, M, xwave, excluded,
    fit: { config, keep: share, excluded, total, version: pack ? pack.version : version },
    summary: `${M.NUM_GHOSTS} ghosts, ${coatingName(model)}`,
    details: [
      `${M.NUM_GHOSTS} of ${total} ghosts (brightest ${share} %${M.NUM_GHOSTS < uncapped ? `, limited from ${uncapped}` : ''})`,
      ...(excluded.length ? [`${excluded.length} excluded`] : []),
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
  exportRows = [...sessionFits.entries()].map(([key, entry]) => ({ key, config: entry.config, ...describeFit(entry, fitVersion, exportGhostCap()) }));
  const keys = exportRows.map(r => r.key);
  $('expList').innerHTML = exportRows.map((r, i) => `<div class="catRow" data-i="${i}">` +
    `<input type="checkbox" id="exp${i}"${exportSkipped.has(keys[i]) ? '' : ' checked'}>` +
    `<label class="catMain" for="exp${i}"><b>${catEsc(r.name)}</b>` +
    `<div class="expDetails">${catEsc(r.details)}</div></label>` +
    (r.M.NCH === 3 ? `<label class="expWave" title="Up to 5 or 7 wavelengths for the ghosts of this lens whose colours come apart (the switch is also in the shader menu)"><input type="checkbox" class="expX"${r.xwave ? ' checked' : ''}> Extra wavelengths</label>` : '') +
    '<div class="catAct">' +
    (r.excluded.length ? '<button class="expRestore" title="Export the excluded ghosts of this lens again (those an imported pack does not contain need a refit)">Restore excluded</button>' : '') +
    `<button class="expLoad" title="Set the controls to this fit and load it, to adjust its settings"${isBusy ? ' disabled' : ''}>Load</button>` +
    '<button class="expRemove" title="Drop this fit from the list">Remove</button></div></div>').join('');
  $('expGlobal').textContent = `For every lens, from the current controls: polynomial degree ${getVal('deg')}, grid ${getVal('grid')}, ` +
    `flare image 1/${getVal('gres')} resolution. ` +
    'Sun size, iris, blades, blade roundness, intensity, upsampling and the wavelengths of dispersive ghosts start at their current values and can be changed in the shader menu.';
  updateExportCount();
}

// (a lens whose ghosts are all excluded cannot be exported)
const exportChosen = () => exportRows.filter(r => !exportSkipped.has(r.key) && r.M.NUM_GHOSTS);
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

// ---- Ghosts left out of the export ----------------------------------------------------------
// The button below the isolate slider: puts the isolated ghost of the loaded lens on the list of its fit, or takes it off.
// The view keeps showing it (the numbers of the others would shift).
function updateExcludeButton() {
  const entry = appliedFit && sessionFits.get(sessionFitKey(appliedFit)), iso = getVal('iso');
  const on = !!entry && !!M && iso >= 0 && iso < M.NUM_GHOSTS, n = entry ? entry.excluded.length : 0;
  $('exclude').disabled = !on;
  $('exclude').textContent = (!on ? 'Exclude isolated ghost from export' :
    entry.excluded.includes(ghostKey(M, iso)) ? `Include ghost ${iso} in export again` : `Exclude ghost ${iso} from export`) +
    (n ? ` (${n} excluded)` : '');
}
$('exclude').onclick = () => {
  const entry = sessionFits.get(sessionFitKey(appliedFit)), key = ghostKey(M, getVal('iso'));
  if (!entry) return;
  entry.excluded = entry.excluded.includes(key) ? entry.excluded.filter(k => k !== key) : [...entry.excluded, key];
  updateExcludeButton();
};
$('iso').addEventListener('input', updateExcludeButton);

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
    fits.forEach(({ config, model, keep, xwave, excluded }, i) => {
      sessionFits.delete(keys[i]);          // (to the end: the order of the list is that of LENS_ID)
      sessionFits.set(keys[i], { config, model, keep, xwave, excluded });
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
$('expCap').oninput = renderExport;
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
  if (e.target.classList.contains('expRestore')) {
    sessionFitSet(r.config, { excluded: [] });
    updateExcludeButton();
    renderExport();
  }
  if (e.target.classList.contains('expRemove')) { sessionFits.delete(r.key); renderExport(); }
};
