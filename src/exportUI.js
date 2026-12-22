// ===========================================================================
// exportUI.js — the fits made in this visit, and the export popup that puts a choice of them into one shader pack.
//
// Every fit is kept in memory (not stored: it is lost on reload), one per lens and size: the lens as it is and the
// same lens scaled to the 70° field of view are two entries. Fitting a lens again with other settings replaces its
// entry. loadLens (main.js) reuses an entry whose configuration is the one asked for. An entry also has its own
// "keep brightest ghosts" share: the slider shows and changes the one of the loaded lens.
// ===========================================================================
const sessionFits = new Map();        // key -> { config, model, keep (%) }
const exportSkipped = new Set();      // keys unticked in the popup

const sessionFitKey = config => `${config.fov70 ? 'scaled' : 'native'}\u0000${config.lens}`;

// The fitted model for exactly this configuration that covers at least `roi` mm of the sensor, or null
function sessionFitLoad(config, roi) {
  const entry = sessionFits.get(sessionFitKey(config));
  return entry && JSON.stringify(entry.config) === JSON.stringify(config) && entry.model.roi >= roi - 0.5 ? entry.model : null;
}
// Stores a fit and returns its ghost share: the one the entry it replaces had, else `keep` (what the slider shows)
function sessionFitSave(config, model, keep) {
  const key = sessionFitKey(config);
  const entry = { config, model, keep: sessionFits.get(key)?.keep ?? keep };
  sessionFits.set(key, entry);
  return entry.keep;
}
function sessionFitSetKeep(config, keep) {
  const entry = sessionFits.get(sessionFitKey(config));
  if (entry) entry.keep = keep;
}

const coatingName = model => (model.coatMode === 0 ? 'no coating' : model.coatMode === 1 ? 'single-layer coating' : model.coatName);

// What the popup and the shader menu say about one cached fit
function describeFit({ config, model, keep }) {
  const index = pbrtDatStrings.indexOf(config.lens);
  const size = config.fov70 ? '70° FOV' : 'native size';
  const name = `${lensLabel(config.lens, index).replace(/^\d+\.\s*/, '')} [${size}]`;
  const M = subsetGhosts(model, keep / 100);
  return {
    index, name, M,
    summary: `${M.NUM_GHOSTS} ghosts, ${coatingName(model)}`,
    details: [
      `${M.NUM_GHOSTS} of ${model.ranking.length} ghosts (brightest ${keep} %)`,
      `${model.NUM_SURFACES} surfaces`,
      `focal length ${model.FOCAL_LENGTH.toFixed(1)} mm`,
      coatingName(model),
      `${model.BASE_ZONES} zones to ${(model.MAX_ZONE_ANGLE * 180 / Math.PI).toFixed(1)}° (${config.zauto ? 'auto' : 'manual'})`,
      `${model.NCH} wavelengths`,
      `Abbe numbers ${config.abbe ? 'on' : 'off'}`,
    ].join(' · '),
  };
}

// The controls back to a cached fit's configuration, and that fit back on the GPU
function loadCachedFit(config) {
  const index = pbrtDatStrings.indexOf(config.lens);
  $('lensSel').value = index;
  ['fov70', 'ch5', 'abbe', 'zauto'].forEach(id => { $(id).checked = config[id]; });
  $('coat').value = config.coat;
  if (config.coat === 'custom') $('coatCustom').value = config.coatCustom;
  showCustomCoating();
  if (!config.zauto) { $('zmax').value = config.zmax; $('zcount').value = config.zcount; }
  showExport(false);
  $('info').dataset.b = '';
  loadLens(index);
}

// The entries of the popup, in the order they are exported (the LENS_ID order)
let exportRows = [];

function renderExport() {
  exportRows = [...sessionFits.entries()].map(([key, entry]) => ({ key, config: entry.config, ...describeFit(entry) }));
  const keys = exportRows.map(r => r.key);
  $('expList').innerHTML = exportRows.map((r, i) => `<div class="catRow" data-i="${i}">` +
    `<input type="checkbox" id="exp${i}"${exportSkipped.has(keys[i]) ? '' : ' checked'}>` +
    `<label class="catMain" for="exp${i}"><b>${catEsc(r.name)}</b>` +
    `<div class="expDetails">${catEsc(r.details)}</div></label>` +
    `<div class="catAct"><button class="expLoad" title="Set the controls to this fit and load it, to adjust its settings"${isBusy ? ' disabled' : ''}>Load</button>` +
    '<button class="expRemove" title="Drop this fit from the list">Remove</button></div></div>').join('');
  $('expGlobal').textContent = `For every lens, from the current controls: polynomial degree ${getVal('deg')}, grid ${getVal('grid')}, ` +
    `flare image 1/${getVal('gres')} resolution. ` +
    'Sun size, iris, blades, blade roundness, intensity and upsampling start at their current values and can be changed in the shader menu.';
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
  if (show) { $('expError').textContent = ''; renderExport(); }
}

function runExport() {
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

$('exportFit').onclick = () => { if (M) showExport(true); };
$('expClose').onclick = () => showExport(false);
$('expPopup').onclick = e => { if (e.target === $('expPopup')) showExport(false); };
addEventListener('keydown', e => { if (e.key === 'Escape' && $('expPopup').classList.contains('show')) showExport(false); });
$('expGo').onclick = runExport;
$('expList').onchange = e => {
  const row = e.target.closest('.catRow');
  if (!row) return;
  const { key } = exportRows[+row.dataset.i];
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
