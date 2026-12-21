// ---- Lens catalog popup ------------------------------------------------------------------------------------
// Search and filter the lenses of data/lenses.json (built by tools/buildLensCatalog.js from the LensVisualizer lens data
// files) and add one to the Lens list. Entries are packed as described in lensData.js (catalogLensText).
const CAT_PAGE = 120;           // rows shown at a time
let catData = null;             // { source, lenses }
let catLoad = null;             // the pending fetch
let catList = [];               // the lenses that match the filters, sorted
let catShown = CAT_PAGE;

const catEsc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const catRange = (r, pre = '', post = '') => (r[0] === r[1] ? `${pre}${r[0]}${post}` : `${pre}${r[0]}–${r[1]}${post}`);

function catOptions(id, all, counts) {
  $(id).innerHTML = `<option value="">${all}</option>` + [...counts.entries()].sort((a, b) => a[0].localeCompare(b[0]))
    .map(([k, n]) => `<option value="${catEsc(k)}">${catEsc(k)} (${n})</option>`).join('');
}

function catLoadData() {
  if (!catLoad) {
    catLoad = fetch('data/lenses.json').then(r => {
      if (!r.ok) throw new Error(`data/lenses.json: ${r.status}`);
      return r.json();
    }).then(data => {
      catData = data;
      const count = fn => {
        const m = new Map();
        data.lenses.forEach(e => fn(e).forEach(k => k && m.set(k, (m.get(k) || 0) + 1)));
        return m;
      };
      catOptions('catBrand', 'All brands', count(e => [e.mk]));
      catOptions('catMount', 'All mounts', count(e => e.mt));
      catOptions('catFormat', 'All formats', count(e => [e.fm]));
      $('catSource').textContent = `${data.lenses.length} lenses from ${data.source}`;
      return data;
    }).catch(err => {
      catLoad = null;   // try again next time
      throw err;
    });
  }
  return catLoad;
}

const catNum = id => {
  const v = parseFloat($(id).value);
  return Number.isFinite(v) ? v : null;
};

function catFilter() {
  const words = $('catText').value.toLowerCase().split(/\s+/).filter(Boolean);
  const brand = $('catBrand').value, mount = $('catMount').value, format = $('catFormat').value;
  const f0 = catNum('catFMin'), f1 = catNum('catFMax');
  const y0 = catNum('catYMin'), y1 = catNum('catYMax');
  const loadable = $('catLoadable').checked;
  catList = catData.lenses.filter(e => {
    if (loadable && e.bad) return false;
    if (brand && e.mk !== brand) return false;
    if (mount && !e.mt.includes(mount)) return false;
    if (format && e.fm !== format) return false;
    if (f0 !== null && e.f[1] < f0) return false;
    if (f1 !== null && e.f[0] > f1) return false;
    if ((y0 !== null || y1 !== null) && (!e.y || (y0 !== null && e.y < y0) || (y1 !== null && e.y > y1))) return false;
    if (words.length) {
      e._hay = e._hay || `${e.nm} ${e.sb} ${e.mk} ${e.k} ${e.y || ''} ${e.mt.join(' ')} ${e.fm}`.toLowerCase();
      if (!words.every(w => e._hay.includes(w))) return false;
    }
    return true;
  });
  const by = {
    name: (a, b) => a.mk.localeCompare(b.mk) || a.nm.localeCompare(b.nm),
    focal: (a, b) => a.f[0] - b.f[0] || a.f[1] - b.f[1],
    year: (a, b) => (b.y || 0) - (a.y || 0),
    yearUp: (a, b) => (a.y || 9999) - (b.y || 9999),
    fno: (a, b) => (a.n[0] || 99) - (b.n[0] || 99),
    surfaces: (a, b) => a.ns - b.ns,
  }[$('catSort').value];
  catList.sort((a, b) => by(a, b) || a.mk.localeCompare(b.mk) || a.nm.localeCompare(b.nm));
}

function catRow(e, i) {
  const flags = [];
  if (e.nt && e.nt.asphere) flags.push(`${e.nt.asphere.length} aspheric surface${e.nt.asphere.length > 1 ? 's' : ''} taken as spherical`);
  if (e.nt && e.nt.diffractive) flags.push('diffractive surface ignored');
  if (e.bad) flags.push('cannot be loaded: ' + e.bad);
  const meta = [e.mk, catRange(e.f, '', ' mm'), e.n[0] ? catRange(e.n, 'f/') : '', e.y || '', e.mt.join(', '), e.fm,
    `${e.el} elements, ${e.ns} surfaces`, ...flags].filter(Boolean).join(' · ');
  const stations = e.st.length > 1
    ? `<select class="catSt" title="Zoom position">${e.st.map((s, k) => `<option value="${k}">${s.e.toFixed(1)} mm${s.n ? ` f/${s.n}` : ''}${s.l ? ` (${catEsc(s.l)})` : ''}</option>`).join('')}</select>`
    : '';
  return `<div class="catRow" data-i="${i}"><div class="catMain"><b>${catEsc(e.nm)}</b>` +
    `<div class="catSub" title="${catEsc(e.sb)}">${catEsc(e.sb)}</div><div class="catMeta" title="${catEsc(meta)}">${catEsc(meta)}</div></div>` +
    `<div class="catAct">${stations}<button class="catAdd"${e.bad ? ` disabled title="${catEsc(e.bad)}"` : ' title="Add to the Lens list and load it"'}>Add</button></div></div>`;
}

function catRender() {
  const stations = catList.reduce((n, e) => n + e.st.length, 0);
  $('catCount').textContent = `${catList.length} of ${catData.lenses.length} lenses match` +
    (stations !== catList.length ? ` (${stations} zoom positions)` : '') +
    (catList.length > catShown ? `, showing the first ${catShown}` : '');
  $('catList').innerHTML = catList.slice(0, catShown).map((e, i) => catRow(e, i)).join('') +
    (catList.length > catShown ? '<button id="catMore">Show more</button>' : '');
}

function catUpdate() {
  if (!catData) return;
  catShown = CAT_PAGE;
  catFilter();
  catRender();
  $('catList').scrollTop = 0;
}

async function catShow(show) {
  $('catPopup').classList.toggle('show', show);
  if (!show) return;
  $('catCount').textContent = 'Loading the catalog…';
  try {
    await catLoadData();
    catUpdate();
  } catch (err) {
    $('catCount').textContent = `Could not load the catalog (${err.message}). It is a file next to the page (data/lenses.json) and needs the page to be served over http.`;
  }
}

function catAdd(row) {
  const e = catList[Number(row.dataset.i)];
  if (!e || e.bad) return;
  if (isBusy) {
    $('catCount').textContent = 'Wait for the current fit to finish, then add the lens.';
    return;
  }
  const sel = row.querySelector('.catSt');
  const [index] = addLenses([catalogLensText(e, sel ? Number(sel.value) : 0)]);
  catShow(false);
  loadLens(index);
}

// The button only shows when the catalog file is there (data/lenses.json is generated, see tools/buildLensCatalog.js)
fetch('data/lenses.json', { method: 'HEAD' }).then(r => { $('catBrowse').hidden = !r.ok; }).catch(() => {});
$('catBrowse').onclick = () => catShow(true);
$('catClose').onclick = () => catShow(false);
$('catPopup').onclick = e => { if (e.target === $('catPopup')) catShow(false); };
addEventListener('keydown', e => { if (e.key === 'Escape' && $('catPopup').classList.contains('show')) catShow(false); });
['catBrand', 'catMount', 'catFormat', 'catSort', 'catLoadable'].forEach(id => { $(id).onchange = catUpdate; });
['catFMin', 'catFMax', 'catYMin', 'catYMax'].forEach(id => { $(id).oninput = catUpdate; });
let catTimer = 0;
$('catText').oninput = () => { clearTimeout(catTimer); catTimer = setTimeout(catUpdate, 120); };
$('catReset').onclick = () => {
  ['catText', 'catBrand', 'catMount', 'catFormat', 'catFMin', 'catFMax', 'catYMin', 'catYMax'].forEach(id => { $(id).value = ''; });
  $('catSort').value = 'name';
  $('catLoadable').checked = true;
  catUpdate();
};
$('catList').onclick = e => {
  if (e.target.id === 'catMore') {
    catShown += CAT_PAGE;
    const top = $('catList').scrollTop;
    catRender();
    $('catList').scrollTop = top;
  } else if (e.target.classList.contains('catAdd')) {
    catAdd(e.target.closest('.catRow'));
  }
};
