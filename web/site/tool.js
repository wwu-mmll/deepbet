import {gzip, startWorker} from './formats.js';

const nv = window.niftiview;
let last = null;

function start() {
  return start.client ||= window.coiReady.then(async () => {
    const client = startWorker();
    try { return {...client, ...await client.ready}; } catch (e) { client.worker.terminate(); throw e; }
  }).catch(e => { start.client = null; throw e; });
}

nv.registerTool('Brain extraction (deepbet)', async ({name, data}) => {
  nv.status('deepbet: loading models...');
  const {job, backend, threads} = await start();
  nv.status('deepbet: running...');
  const t0 = performance.now();
  const r = await job({files: [{name: 'image.nii', data}]});
  const base = name.replace(/(\.(nii|gz|zst|hdr|img))+$/i, '').replace(/[^\w.+-]+/g, '_') || 'image';
  last = {base, brain: r.brainNii, mask: r.maskNii};
  await nv.addImage(r.brainNii.slice(), base + '_brain.nii');
  await nv.addOverlay(r.maskNii.slice(), base + '_mask.nii');
  const where = backend === 'GPU' ? 'WebGPU' : `CPU x${threads}`;
  nv.status(`TIV ${r.tiv.toFixed(1)} mL (${((performance.now() - t0) / 1000).toFixed(1)} s, ${where})`);
});

nv.registerTool('Save brain and mask', async () => {
  if (!last) return nv.status('run the brain extraction first');
  for (const k of ['brain', 'mask']) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([await gzip(last[k])])); a.download = `${last.base}_${k}.nii.gz`; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
});
