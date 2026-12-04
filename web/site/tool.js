import {gzip, startWorker} from './formats.js';

const nv = window.niftiview;
let last = [];

function start() {
  return start.client ||= window.coiReady.then(async () => {
    const client = startWorker();
    try { return {...client, ...await client.ready}; } catch (e) { client.worker.terminate(); throw e; }
  }).catch(e => { start.client = null; throw e; });
}

const baseName = name =>
  name.replace(/(\.(nii|gz|zst|hdr|img))+$/i, '').replace(/[^\w.+-]+/g, '_') || 'image';

nv.registerTool('Brain extraction (deepbet)', async ({name, data}) => {
  nv.status('deepbet: loading models...');
  const client = await start();
  const {job, backend, threads} = client;
  const where = backend === 'GPU' ? 'WebGPU' : `CPU x${threads}`;
  const n = nv.cellCount ? nv.cellCount() : 1;
  const t0 = performance.now();
  try {
    if (n <= 1) {
      nv.status('deepbet: running...');
      const r = await job({files: [{name: 'image.nii', data}]});
      const base = baseName(name);
      last = [{base, brain: r.brainNii, mask: r.maskNii}];
      await nv.addImage(r.brainNii.slice(), base + '_brain.nii');
      await nv.addOverlay(r.maskNii.slice(), base + '_mask.nii');
      nv.status(`TIV ${r.tiv.toFixed(1)} mL (${((performance.now() - t0) / 1000).toFixed(1)} s, ${where})`);
      return;
    }
    const results = [];
    let slot = -1;
    for (let k = 0; k < n; k++) {
      nv.status(`deepbet: ${k + 1}/${n}...`);
      const cell = nv.cell(k);
      const r = await job({files: [{name: 'image.nii', data: cell.data}]});
      const base = baseName(cell.name);
      results.push({base, brain: r.brainNii, mask: r.maskNii});
      if (k === 0) slot = await nv.addOverlay(r.maskNii.slice(), base + '_mask.nii');
      else if (slot >= 0) await nv.setCellOverlay(slot, k, r.maskNii.slice(), base + '_mask.nii');
    }
    last = results;
    nv.status(`Done: ${n} scans (${((performance.now() - t0) / 1000).toFixed(1)} s, ${where})`);
  } catch (e) {
    client.worker.terminate();
    start.client = null;
    throw e;
  }
});

nv.registerTool('Save brain and mask', async () => {
  if (!last.length) return nv.status('run the brain extraction first');
  for (let i = 0; i < last.length; i++) {
    const item = last[i];
    if (last.length > 1) nv.status(`Saving ${i + 1}/${last.length}...`);
    for (const k of ['brain', 'mask']) {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([await gzip(item[k])]));
      a.download = `${item.base}_${k}.nii.gz`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
      if (last.length > 1) await new Promise(r => setTimeout(r, 150));
    }
  }
  if (last.length > 1) nv.status(`Saved ${last.length} scans`);
});
