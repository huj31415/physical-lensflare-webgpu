// Worker side of fitPool.js: receives the model once, then runs fit jobs (see runFitJob in polyFit.js) one at a time.
importScripts('optics.js', 'lens.js', 'coating.js', 'polyFit.js');

let jobModel = null;
onmessage = ({ data }) => {
  if (data.model) { jobModel = data.model; return; }
  const result = runFitJob(jobModel, data.job);
  postMessage({ id: data.id, result }, result.coefs ? [result.zones.buffer, result.zoneFlux.buffer, result.coefs.buffer] : []);
};
