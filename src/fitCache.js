// ===========================================================================
// fitCache.js — keeps the fit of the default configuration in IndexedDB, so the default lens does not have to be
// fitted on every page load.
//
// An entry is valid for one fit code version: FIT_VERSION (bump it by hand for a change that the source hash below
// cannot see) plus a hash of the source files that make the fit (optics.js constants, lens.js, coating.js,
// polyFit.js, fitPool.js, fitWorker.js). Editing any of those invalidates the cache by itself. The entry also stores
// the configuration it was made for (lens prescription, scaling, wavelengths, coating, zone layout; see fitConfig in
// main.js) and the region of interest it covers. Any problem (no IndexedDB, no source access, a damaged entry) is a cache miss, never an error.
// ===========================================================================
const FIT_VERSION = 1;
const FIT_SOURCES = ['src/optics.js', 'src/lens.js', 'src/coating.js', 'src/polyFit.js', 'src/fitPool.js', 'src/fitWorker.js'];
const FIT_CACHE_DB = 'lensflare-fit', FIT_CACHE_STORE = 'fits', FIT_CACHE_KEY = 'default';
// What the fit writes into a model (polyFit.js fitGhostPolynomials); the rest of the model is rebuilt from the lens
const FIT_FIELDS = ['roi', 'zoneAuto', 'D_THETA', 'NUM_ZONES', 'BASE_ZONES', 'MAX_ZONE_ANGLE', 'zones', 'zoneFlux', 'coefs', 'maskBase', 'sunJBase', 'ranking', 'fitMs'];

// 53-bit string hash (cyrb53); works without a secure context, unlike crypto.subtle
function hashText(text) {
  let h1 = 0xdeadbeef, h2 = 0x41c6ce57;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 2654435761);
    h2 = Math.imul(h2 ^ c, 1597334677);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  return (4294967296 * (2097151 & h2) + (h1 >>> 0)).toString(36);
}

// Version of the fit code: FIT_VERSION and the hash of the source files (null when a file cannot be read)
let fitCodeVersionPromise = null;
function fitCodeVersion() {
  if (!fitCodeVersionPromise) {
    fitCodeVersionPromise = Promise.all(FIT_SOURCES.map(url => fetch(url).then(r => { if (!r.ok) throw new Error(url); return r.text(); })))
      .then(texts => `${FIT_VERSION}:${hashText(texts.join('\u0000'))}`)
      .catch(() => null);
  }
  return fitCodeVersionPromise;
}

function openFitCache() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') { reject(new Error('no IndexedDB')); return; }
    const req = indexedDB.open(FIT_CACHE_DB, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(FIT_CACHE_STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function fitCacheRun(mode, fn) {
  const db = await openFitCache();
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(FIT_CACHE_STORE, mode);
      const req = fn(tx.objectStore(FIT_CACHE_STORE));
      tx.oncomplete = () => resolve(req.result);
      tx.onerror = tx.onabort = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}

// The cached fit for this configuration (JSON text) that covers at least `roi` mm of the sensor, or null
async function fitCacheLoad(config, roi) {
  try {
    const version = await fitCodeVersion();
    if (!version) return null;
    const entry = await fitCacheRun('readonly', store => store.get(FIT_CACHE_KEY));
    if (!entry || entry.version !== version || entry.config !== config || !(entry.fit.roi >= roi - 0.5)) return null;
    return entry.fit;
  } catch (e) {
    console.warn('Fit cache unavailable:', e);
    return null;
  }
}

// Stores the fit of `model` (made for `config`), replacing whatever was cached
async function fitCacheSave(config, model) {
  try {
    const version = await fitCodeVersion();
    if (!version) return;
    const fit = {};
    FIT_FIELDS.forEach(k => { fit[k] = model[k]; });
    await fitCacheRun('readwrite', store => store.put({ version, config, fit }, FIT_CACHE_KEY));
  } catch (e) {
    console.warn('Could not cache the fit:', e);
  }
}

// Puts a cached fit into a freshly built model (buildLensModel + coating); false if it does not belong to it
function applyCachedFit(model, fit) {
  const nGZ = model.NUM_GHOSTS * fit.NUM_ZONES;
  const fitFloats = nGZ * model.NCH * FIT_DEGREES * FIT_STRIDE;
  const ok = fit.zones && fit.coefs && fit.zones.length === nGZ * 8 && fit.zoneFlux && fit.maskBase === fitFloats &&
    fit.coefs.length === fit.sunJBase + nGZ * model.SUN_J_FLOATS;
  if (!ok) return false;
  FIT_FIELDS.forEach(k => { model[k] = fit[k]; });
  return true;
}
