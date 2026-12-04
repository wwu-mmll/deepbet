import {init} from './vendor/niio/niio.js';
export {gzip} from './vendor/niio/niio.js';

let nio = null;
export const niio = () => nio ||= init(new URL('./vendor/niio/niio.wasm', import.meta.url));
// sniffed, not trusted from the extension: some .nii.gz are plain NIfTI (8 of 208 OpenNeuro datasets)
const isGzip = u8 => u8[0] === 0x1f && u8[1] === 0x8b;

export function reorder(x, [nx, ny, nz], toC, Out = x.constructor, conv = null) {
  const out = new Out(nx * ny * nz);
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const o = (i * ny + j) * nz;
    for (let k = 0, q = i + nx * j; k < nz; k++, q += nx * ny) {
      if (toC) out[o + k] = conv ? conv(x[q]) : x[q];
      else out[q] = x[o + k];
    }
  }
  return out;
}

function toVolume(v) {
  const shape = v.shape.slice(0, 3), n = shape[0] * shape[1] * shape[2];
  const {spacing, affine} = v, nVolumes = v.nVolumes ?? v.shape[3] ?? 1, f = v.toFloat32();
  v.free();
  return {x: reorder(n === f.length ? f : f.subarray(0, n), shape, true), shape, spacing: spacing.slice(0, 3), affine,
          ndim: nVolumes > 1 ? 4 : 3};
}

async function niftiNdim(bytes) {
  let head = bytes;
  if (isGzip(bytes)) {
    const reader = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip')).getReader();
    const {value} = await reader.read();
    reader.cancel().catch(() => {});
    head = value || new Uint8Array(0);
  }
  if (head.length < 48) return 3;
  const dv = new DataView(head.buffer, head.byteOffset, head.byteLength);
  const le = dv.getInt32(0, true) === 348, n = dv.getInt16(40, le);
  return n >= 3 && n <= 7 ? n : 3;
}

async function loadNifti(bytes, hdr) {
  const vol = toVolume((await niio()).loadNifti(bytes, {firstVolume: true, hdr}));
  vol.ndim = await niftiNdim(hdr || bytes);
  return vol;
}

const latin1 = u8 => {
  let s = '';
  for (let i = 0; i < u8.length; i += 8192) s += String.fromCharCode.apply(null, u8.subarray(i, i + 8192));
  return s;
};

const toU8 = d => d instanceof Uint8Array ? d : new Uint8Array(d);
const isDicom = ({name, data}) => /\.(dcm|ima)$/i.test(name) || !/\.[^./]*$/.test(name) ||
  (data.length > 132 && latin1(toU8(data).subarray(128, 132)) === 'DICM');
const dicomFiles = files => files.filter(isDicom).map(({data}) => toU8(data));

export async function scanDicom(files) {
  const dcm = dicomFiles(files);
  if (!dcm.length) return {series: [], pick: -1};
  const res = (await niio()).loadDicom(dcm);
  const series = Array.from(res, s => ({seriesNumber: s.seriesNumber, name: s.name, shape: s.shape.slice(0, 3),
                                        spacing: s.spacing.slice(0, 3), nVolumes: s.nVolumes, nSlices: s.nSlices}));
  res.free();
  const aniso = s => Math.max(...s.spacing) / Math.min(...s.spacing), score = s => s.nSlices * (aniso(s) < 1.5 ? 2 : 1);
  const pick = series.reduce((b, s, i) => (b < 0 || score(s) > score(series[b]) ? i : b), -1);
  return {series, pick};
}

async function loadDicom(files, series) {
  let n = series;
  if (n === undefined) { const {series: l, pick} = await scanDicom(files); n = l[pick]?.seriesNumber; }
  const res = (await niio()).loadDicom(dicomFiles(files), n === undefined ? {} : {series: n});
  const s = res.find(v => v.seriesNumber === n) || res[0];
  if (!s) throw new Error('no DICOM series could be decoded');
  const vol = toVolume(s);
  res.free();
  return vol;
}

export async function loadVolume(files, {series} = {}) {
  if (files.some(isDicom)) return loadDicom(files, series);
  const fs = files.map(({name, data}) => ({name, base: name.toLowerCase().replace(/\.gz$/, ''), data: toU8(data)}));
  const find = re => fs.find(x => re.test(x.base));
  if (find(/\.mat$/)) {
    throw new Error('SPM .mat sidecar files (which override the header affine) are not supported; ' +
                    'deselect the .mat file');
  }
  const hdr = find(/\.hdr$/), img = find(/\.img$/);
  if (hdr || img) {
    if (!hdr || !img) throw new Error('This format needs both the .hdr and .img file');
    return loadNifti(img.data, hdr.data);
  }
  if (!fs[0]) throw new Error('no file given');
  return loadNifti(fs[0].data);
}

export function startWorker() {
  const worker = new Worker(new URL('./worker.js', import.meta.url), {type: 'module'});
  let pending = null;
  const ready = new Promise((res, rej) => {
    worker.onmessage = ({data: d}) => {
      if (d.ready) return res(d);
      const p = pending;
      pending = null;
      if (p) d.error ? p.rej(new Error(d.error)) : p.res(d);
      else if (d.error) rej(new Error(d.error));
    };
    const fail = e => {
      const p = pending; pending = null;
      const err = new Error(e?.message || 'worker failed');
      p?.rej(err); rej(err);
    };
    worker.onerror = fail;
    worker.onmessageerror = fail;
  });
  const job = msg => new Promise((res, rej) => { pending = {res, rej}; worker.postMessage(msg); });
  return {worker, ready, job};
}
