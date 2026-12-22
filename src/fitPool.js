// ===========================================================================
// fitPool.js — runs the polynomial fit (polyFit.js) on several threads.
//
// The fit is a list of independent jobs of one ghost each; every worker takes the next one as soon as it is done. The
// workers only live as long as one fit. When they cannot be used (e.g. the page is opened from file://) or one of them
// fails, the whole fit runs on the page's own thread instead, which gives the same result.
// ===========================================================================
const FIT_WORKER_MAX = 12;        // more of them gain little: the fit ends up waiting for the last long jobs
const FIT_JOBS_PER_WORKER = 2;    // handed out ahead, so that a worker does not wait for the page in between

class FitPool {
  constructor(size) {
    this.workers = [];
    this.model = null;
    this.fail = () => {};
    this.failed = null;
    try {
      for (let i = 0; i < size; i++) {
        const w = new Worker('src/fitWorker.js');
        this.workers.push(w);
        w.onerror = e => {
          e.preventDefault();
          this.failed = new Error(e.message || 'the fit worker could not be loaded');
          this.fail(this.failed);
        };
      }
    } catch (e) {
      this.close();
      throw e;
    }
  }

  // Same contract as runFitJobsHere (polyFit.js)
  run(model, jobs, onDone) {
    if (this.model !== model) {
      this.workers.forEach(w => w.postMessage({ model }));
      this.model = model;
    }
    return new Promise((resolve, reject) => {
      this.fail = reject;
      if (this.failed) { reject(this.failed); return; }
      if (!jobs.length) { resolve(); return; }
      let next = 0, left = jobs.length;
      const give = w => { if (next < jobs.length) { w.postMessage({ id: next, job: jobs[next] }); next++; } };
      this.workers.forEach(w => {
        w.onmessage = ({ data }) => {
          give(w);
          try {
            onDone(data.result, data.id);
          } catch (e) {
            reject(e);
            return;
          }
          if (--left === 0) resolve();
        };
      });
      for (let k = 0; k < FIT_JOBS_PER_WORKER; k++) this.workers.forEach(give);
    });
  }

  close() {
    this.workers.forEach(w => w.terminate());
  }
}

// fitGhostPolynomials (same arguments) on as many threads as the machine offers, two of them left to the page and the system
async function fitGhostsInWorkers(M, onProgress, opts = {}) {
  const size = Math.min(FIT_WORKER_MAX, (navigator.hardwareConcurrency || 4) - 2);
  if (size >= 2) {
    let pool = null;
    try {
      pool = new FitPool(size);
      await fitGhostPolynomials(M, onProgress, { ...opts, runJobs: (model, jobs, onDone) => pool.run(model, jobs, onDone) });
      return;
    } catch (e) {
      console.warn('Fitting without workers:', e);
    } finally {
      if (pool) pool.close();
    }
  }
  await fitGhostPolynomials(M, onProgress, opts);
}
