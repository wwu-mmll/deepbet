// niio.wasm exports the C ABI of bindings/c/niio.h (memory rules: README.md, API:
// niio.d.ts). No dependencies; main thread, Workers, Node >= 20

const raise = (msg, Err = Error) => { throw new Err(`niio: ${msg}`); };

export const DTYPES = [ // indexed by the C ABI dtype code
  ['u8', Uint8Array, 1], ['i8', Int8Array, 1], ['u16', Uint16Array, 2], ['i16', Int16Array, 2],
  ['u32', Uint32Array, 4], ['i32', Int32Array, 4], ['u64', BigUint64Array, 8],
  ['i64', BigInt64Array, 8], ['f32', Float32Array, 4], ['f64', Float64Array, 8],
  ['rgb24', Uint8Array, 3], // 3 interleaved bytes
].map(([name, ctor, bytes], code) => ({ code, name, ctor, bytes }));

const dtypeNamed = (name) => DTYPES.find((x) => x.name === name) ?? raise(`unknown dtype ${name}`,
                                                                          TypeError);

export function dtypeOf(array) {
  return DTYPES.find((x) => x.ctor === array.constructor && x.name !== 'rgb24') ??
    raise('not a supported typed array', TypeError);
}

export async function init(wasm) {
  let src = wasm;
  if (![WebAssembly.Module, Uint8Array, ArrayBuffer].some((T) => src instanceof T)) {
    src = await src; // a fetch() promise or similar
    if (typeof Response === 'undefined' || !(src instanceof Response)) {
      const url = new URL(src ?? './niio.wasm', import.meta.url);
      src = url.protocol === 'file:' && globalThis.process?.versions?.node
        ? await (await import('node:fs/promises')).readFile(url)
        : await fetch(url);
    }
  }
  const isResponse = typeof Response !== 'undefined' && src instanceof Response;
  const isWasm = isResponse && src.headers.get('content-type')?.includes('application/wasm');
  const result = await (isWasm && WebAssembly.instantiateStreaming
    ? WebAssembly.instantiateStreaming(src, {})
    : WebAssembly.instantiate(isResponse ? await src.arrayBuffer() : src, {}));
  return new Niio((result.instance ?? result).exports);
}

export async function gzip(bytes) { // the wasm module has no encoder
  if (typeof CompressionStream === 'undefined') raise('no CompressionStream here');
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

const flatten4x4 = (m) => (m.length === 16 && typeof m[0] === 'number' ? Array.from(m) : m.flat());
const unflatten4x4 = (a) => [0, 1, 2, 3].map((r) => a.slice(4 * r, 4 * r + 4));
const matmul = (a, b) => Array.from({ length: 16 }, (_, i) =>
  [0, 1, 2, 3].reduce((s, k) => s + a[4 * (i >> 2) + k] * b[4 * k + (i & 3)], 0));
const padOnes = (xs, n) => Array.from({ length: n }, (_, i) => xs[i] ?? 1);

export const defaultHeader = () => ({ // `writeNifti` fills missing fields from it
  sformCode: 1, qformCode: 1, qform: null, dimInfo: 0, sliceCode: 0, sliceStart: 0, sliceEnd: 0,
  sliceDuration: 0, toffset: 0, xyztUnits: 10, descrip: '', extensions: [],
});

// the qform moves with the grid of `plan` (orientPlan), dimInfo names the new axes
export function regridHeader(header, plan) {
  // dimInfo: 1-based stored axes, 0 unknown
  const d = header.dimInfo ?? 0, axis = (a) => (a ? plan.perm.indexOf(a - 1) + 1 : 0);
  const dimInfo = axis(d & 3) | (axis((d >> 2) & 3) << 2) | (axis((d >> 4) & 3) << 4);
  const qform = header.qform && unflatten4x4(matmul(flatten4x4(header.qform), flatten4x4(plan.t)));
  return { ...header, qform, dimInfo };
}

// "Info 512: dtype@0 ...; Series ..." (niio_abi_layout) -> { Info: { size: 512, dtype: 0, ... }, ... }
function parseLayout(text) {
  return Object.fromEntries(text.split('; ').map((part) => {
    const [head, fields] = part.split(': '), [name, size] = head.split(' ');
    const offsets = fields.split(' ').map((f) => f.split('@')).map(([k, at]) => [k, Number(at)]);
    return [name, { size: Number(size), ...Object.fromEntries(offsets) }];
  }));
}

function packExtensions(exts) { // (i32 esize, i32 code, data) padded to 16, LE
  const sizes = exts.map((e) => (8 + e.data.length + 15) & ~15);
  const out = new Uint8Array(sizes.reduce((a, b) => a + b, 0)), dv = new DataView(out.buffer);
  let o = 0;
  exts.forEach((e, i) => {
    dv.setInt32(o, sizes[i], true); dv.setInt32(o + 4, e.code, true);
    out.set(e.data, o + 8); o += sizes[i];
  });
  return out;
}

const ALL_SERIES = -(2 ** 31); // NIIO_ALL_SERIES
// to move elements of any type
const ELEMENT_DTYPE = { 1: 'u8', 2: 'u16', 3: 'rgb24', 4: 'u32', 8: 'u64' };

class Niio {
  constructor(exports) {
    this.exports = exports;
    this._layout = parseLayout(this._string(exports.niio_abi_layout()));
  }

  get memoryBytes() { return this.exports.memory.buffer.byteLength; }

  // ── wasm memory helpers: views die with any call that grows the memory ──
  _bytes(ptr, len) { return new Uint8Array(this.exports.memory.buffer, ptr, len); }
  _dv(ptr) { return new DataView(this.exports.memory.buffer, ptr); }
  _f64(ptr, n) { return Array.from(new Float64Array(this.exports.memory.buffer.slice(ptr, ptr + 8 * n))); }
  _free(...ptrs) { for (const p of ptrs) if (p) this.exports.free(p); }
  _alloc(len) {
    const p = this.exports.malloc(Math.max(len, 1));
    if (!p) raise(`out of memory (${len} bytes)`);
    return p;
  }
  _copyIn(bytes) {
    if (bytes.buffer === this.exports.memory.buffer) bytes = bytes.slice(); // malloc may detach it
    const p = this._alloc(bytes.length);
    this._bytes(p, bytes.length).set(bytes);
    return p;
  }
  _string(ptr, latin1 = false) { // NUL-terminated
    const b = new Uint8Array(this.exports.memory.buffer, ptr);
    return new TextDecoder(latin1 ? 'latin1' : 'utf-8').decode(b.subarray(0, b.indexOf(0)));
  }
  _fail(what) { raise(`${what} (${this._string(this.exports.niio_error())})`); }

  _readInfo(ptr) { // extensions are copied, trailing NULs dropped
    const o = this._layout.Info, dv = this._dv(ptr), ndim = dv.getUint32(o.ndim, true);
    const u64 = (at) => Number(dv.getBigUint64(at, true)), i32 = (at) => dv.getInt32(at, true);
    const f64 = (at) => dv.getFloat64(at, true);
    const q = this._f64(ptr + o.qform, 16);
    const ext = this._bytes(u64(o.extensions), u64(o.extensions_len)), edv = new DataView(ext.buffer, ext.byteOffset);
    const extensions = [];
    for (let at = 0; at + 8 <= ext.length;) { // records were checked by the loader
      const size = edv.getInt32(at, true);
      let end = at + size;
      while (end > at + 8 && ext[end - 1] === 0) end--;
      extensions.push({ code: edv.getInt32(at + 4, true), data: ext.slice(at + 8, end) });
      at += size;
    }
    const descrip = this._bytes(ptr + o.descrip, 80), nul = descrip.indexOf(0);
    return {
      dtype: DTYPES[dv.getUint32(o.dtype, true)].name,
      ndim,
      shape: Array.from({ length: ndim }, (_, i) => u64(o.shape + 8 * i)),
      spacing: this._f64(ptr + o.spacing, ndim),
      affine: unflatten4x4(this._f64(ptr + o.affine, 16)),
      sclSlope: f64(o.scl_slope),
      sclInter: f64(o.scl_inter),
      calMin: f64(o.cal_min),
      calMax: f64(o.cal_max),
      header: {
        sformCode: i32(o.sform_code),
        qformCode: i32(o.qform_code),
        qform: q.some((x) => x !== 0) ? unflatten4x4(q) : null, // all zeros = the affine
        dimInfo: i32(o.dim_info),
        sliceCode: i32(o.slice_code),
        sliceStart: Number(dv.getBigInt64(o.slice_start, true)),
        sliceEnd: Number(dv.getBigInt64(o.slice_end, true)),
        sliceDuration: f64(o.slice_duration),
        toffset: f64(o.toffset),
        xyztUnits: i32(o.xyzt_units),
        descrip: new TextDecoder().decode(nul < 0 ? descrip : descrip.subarray(0, nul)),
        extensions,
      },
      _data: [u64(o.data), u64(o.data_len)],
      _readOnly: i32(o.read_only) !== 0,
    };
  }

  _newInfo(dtype, shape, [dataPtr, dataLen]) {
    const o = this._layout.Info, p = this._alloc(o.size);
    this.exports.niio_info_init(p);
    const dv = this._dv(p);
    dv.setUint32(o.dtype, dtype.code, true);
    dv.setUint32(o.ndim, shape.length, true);
    padOnes(shape, 7).forEach((x, i) => dv.setBigUint64(o.shape + 8 * i, BigInt(x), true));
    dv.setBigUint64(o.data, BigInt(dataPtr), true);
    dv.setBigUint64(o.data_len, BigInt(dataLen), true);
    return p;
  }

  _writeFields(ptr, v, h, [extPtr, extLen]) { // `extPtr`: packed extensions already in wasm
    const o = this._layout.Info, dv = this._dv(ptr);
    const int = (what, lo, hi) => {
      const x = h[what];
      if (!Number.isSafeInteger(x) || x < lo || x > hi)
        raise(`header.${what} must be an integer in ${lo}..${hi}`, RangeError);
      return x;
    };
    const f64 = (at, x) => dv.setFloat64(at, x, true);
    padOnes(v.spacing, 7).forEach((x, i) => f64(o.spacing + 8 * i, x));
    v.affine.forEach((x, i) => f64(o.affine + 8 * i, x));
    const q = h.qform ? flatten4x4(h.qform) : new Array(16).fill(0);
    if (q.length !== 16) raise('header.qform must be 4x4', TypeError);
    q.forEach((x, i) => f64(o.qform + 8 * i, x));
    [['scl_slope', v.sclSlope], ['scl_inter', v.sclInter], ['cal_min', v.calMin],
     ['cal_max', v.calMax],
     ['slice_duration', h.sliceDuration], ['toffset', h.toffset]].forEach(([k, x]) => f64(o[k], x));
    dv.setInt32(o.sform_code, int('sformCode', -(2 ** 31), 2 ** 31 - 1), true);
    dv.setInt32(o.qform_code, int('qformCode', -(2 ** 31), 2 ** 31 - 1), true);
    dv.setInt32(o.dim_info, int('dimInfo', 0, 255), true);
    dv.setInt32(o.slice_code, int('sliceCode', 0, 255), true);
    dv.setInt32(o.xyzt_units, int('xyztUnits', 0, 255), true);
    dv.setBigInt64(o.slice_start, BigInt(int('sliceStart', -(2 ** 53), 2 ** 53)), true);
    dv.setBigInt64(o.slice_end, BigInt(int('sliceEnd', -(2 ** 53), 2 ** 53)), true);
    this._bytes(ptr + o.descrip, 80).set(new TextEncoder().encode(h.descrip).subarray(0, 80));
    dv.setBigUint64(o.extensions, BigInt(extPtr), true);
    dv.setBigUint64(o.extensions_len, BigInt(extLen), true);
  }

  _volume({ _data: [ptr, len], _readOnly, ...info }, release) { // `release` runs once, on free()
    const niio = this, t = dtypeNamed(info.dtype);
    let freed = false;
    const v = {
      ...info,
      get alive() { return !freed; },
      get data() { // a fresh view on every access
        if (freed) raise('volume was freed');
        return niio._bytes(ptr, len);
      },
      get array() { // a typed view if aligned, else a copy (rgb24: Uint8Array, 3 values per voxel)
        const d = v.data;
        if (d.byteOffset % t.bytes) return new t.ctor(d.slice().buffer);
        return new t.ctor(d.buffer, d.byteOffset, d.byteLength / t.bytes);
      },
      toFloat32() { return niio._toFloat32(v); },
      copyData() { return v.data.slice(); },
      free() { if (!freed) { freed = true; release(); } },
    };
    return v;
  }

  _toFloat32(v) {
    if (v.dtype === 'rgb24') raise('rgb24 cannot be converted to float32');
    const f = Math.fround, slope = f(v.sclSlope), inter = f(v.sclInter); // normalised by the loader
    if (slope === 1 && inter === 0) return Float32Array.from(v.array, Number);
    // separate mul and add (no fma), like native
    return Float32Array.from(v.array, (x) => f(f(f(Number(x)) * slope) + inter));
  }

  loadNifti(bytes, opts = {}) {
    if (!(bytes instanceof Uint8Array)) raise('loadNifti wants a Uint8Array', TypeError);
    const { hdr } = opts;
    if (hdr !== undefined && !(hdr instanceof Uint8Array)) raise('hdr wants a Uint8Array',
                                                                 TypeError);
    const p = this._copyIn(bytes), hp = hdr ? this._copyIn(hdr) : 0, wasm = this.exports;
    const img = wasm.niio_open_memory(p, BigInt(bytes.length), hp, BigInt(hdr?.length ?? 0),
                                      opts.firstVolume ? 1 : 0);
    this._free(hp);
    if (!img) {
      this._free(p);
      this._fail(hdr ? 'not a readable NIfTI pair / Analyze image (.hdr + .img)'
                     : 'not a readable NIfTI file (.nii, .nii.gz, .nii.zst)');
    }
    const info = this._readInfo(wasm.niio_get_info(img));
    const keep = info._readOnly; // the voxels are a view of the input
    if (!keep) this._free(p);
    return this._volume(info, () => { wasm.niio_close(img); if (keep) this._free(p); });
  }

  writeNifti(v) {
    const t = dtypeNamed(v.dtype), d = v.data, len = d.byteLength;
    if (v.shape.length < 1 || v.shape.length > 7) raise('1 to 7 dimensions', RangeError);
    const spacing = padOnes(v.spacing ?? [], 7);
    const affine = v.affine ? flatten4x4(v.affine) : [
      spacing[0], 0, 0, 0, 0, spacing[1], 0, 0, 0, 0, spacing[2], 0, 0, 0, 0, 1];
    if (affine.length !== 16) raise('affine must be 4x4', TypeError);
    // an explicit undefined also takes the default
    const h = Object.fromEntries(Object.entries(defaultHeader()).map(([k, x]) => [k, v.header?.[k] ?? x]));
    const ext = packExtensions(h.extensions);
    // first: other allocations can detach a wasm view
    const pb = this._copyIn(new Uint8Array(d.buffer, d.byteOffset, len)), pe = this._copyIn(ext);
    let pm = 0, pl = 0;
    try {
      pm = this._newInfo(t, v.shape, [pb, len]); pl = this._alloc(8);
      const fields = { spacing, affine, sclSlope: v.sclSlope ?? 1, sclInter: v.sclInter ?? 0,
                       calMin: v.calMin ?? 0, calMax: v.calMax ?? 0 };
      this._writeFields(pm, fields, h, [pe, ext.length]);
      const b = this.exports.niio_save_memory(pm, 0, 0, pl); // NIIO_NII, default options
      if (!b) this._fail('cannot write NIfTI (data must be shape x dtype, dimensions <= 32767)');
      const out = this._bytes(b, Number(this._dv(pl).getBigUint64(0, true))).slice();
      this.exports.niio_free(b);
      return out;
    } finally { this._free(pm, pl, pe, pb); }
  }

  orientPlan(affine, shape, codes = 'RAS') {
    const a = flatten4x4(affine), c = new TextEncoder().encode(codes);
    if (a.length !== 16) raise('affine must be 4x4', TypeError);
    const badCodes = () => raise(`bad axis codes ${codes}: one of R/L, A/P, S/I each, e.g. 'LPS'`,
                                 RangeError);
    if (c.length !== 3) badCodes();
    const [pa, ps, pc, pp, pf, pt] = [128, 24, 4, 12, 12, 128].map((n) => this._alloc(n));
    try {
      const mem = this.exports.memory.buffer;
      new Float64Array(mem, pa, 16).set(a);
      new BigUint64Array(mem, ps, 3).set(shape.slice(0, 3).map(BigInt));
      this._bytes(pc, 4).set([...c, 0]);
      if (this.exports.niio_orient_plan(pa, ps, pc, pp, pf, pt) !== 0) badCodes();
      const perm = Array.from(new Int32Array(this.exports.memory.buffer, pp, 3)), t = this._f64(pt,
                                                                                                16);
      return {
        perm,
        flip: Array.from(new Int32Array(this.exports.memory.buffer, pf, 3), Boolean),
        affine: unflatten4x4(matmul(a, t)),
        shape: perm.map((s) => shape[s]),
        t: unflatten4x4(t),
      };
    } finally { this._free(pa, ps, pc, pp, pf, pt); }
  }

  reorient(array, shape, plan, opts = {}) {
    const esize = opts.elementSize ?? array.BYTES_PER_ELEMENT, len = array.byteLength;
    const dtype = ELEMENT_DTYPE[esize] ?? raise(`element size ${esize}: 1, 2, 3, 4 or 8`,
                                                RangeError);
    if (shape.length < 3 || shape.length > 7) raise('shape needs 3 to 7 entries', RangeError);
    if (shape.reduce((a, b) => a * b, 1) * esize !== len)
      raise(`shape ${shape} x ${esize} bytes != ${len} bytes`, RangeError);
    const out = opts.out ?? new array.constructor(array.length);
    if (out.byteLength !== len) raise('`out` has the wrong size', RangeError);
    const pi = this._copyIn(new Uint8Array(array.buffer, array.byteOffset, len));
    let po = 0, pn = 0, pp = 0, pf = 0;
    try {
      po = this._alloc(len); pn = this._newInfo(dtypeNamed(dtype), shape, [pi, len]);
      pp = this._alloc(12); pf = this._alloc(12);
      new Int32Array(this.exports.memory.buffer, pp, 3).set(plan.perm);
      new Int32Array(this.exports.memory.buffer, pf, 3).set(plan.flip.map(Number));
      const failed = this.exports.niio_transform(pn, pp, pf, opts.inverse ? 1 : 0, po, BigInt(len));
      if (failed !== 0) this._fail('reorient failed');
      new Uint8Array(out.buffer, out.byteOffset, len).set(this._bytes(po, len));
    } finally { this._free(pi, po, pn, pp, pf); }
    return out;
  }

  loadDicom(files, opts = {}) {
    if (!Array.isArray(files) || !files.every((f) => f instanceof Uint8Array)) {
      raise('loadDicom wants an array of Uint8Array (one per file)', TypeError);
    }
    const wasm = this.exports, n = files.length, ptrs = [];
    let d = 0, pf = 0, ps = 0;
    try { // the files are needed only during the conversion
      for (const f of files) ptrs.push(this._copyIn(f));
      pf = this._alloc(4 * n); ps = this._alloc(8 * n);
      new Uint32Array(wasm.memory.buffer, pf, n).set(ptrs);
      new BigUint64Array(wasm.memory.buffer, ps, n).set(files.map((f) => BigInt(f.length)));
      d = wasm.niio_dicom_open_memory(pf, ps, n, opts.series ?? ALL_SERIES);
    } finally { this._free(pf, ps, ...ptrs); }
    if (!d) this._fail('DICOM conversion failed');
    const list = [], count = wasm.niio_dicom_count(d); // freed with the list or all of its series
    let open = count, closed = false;
    const close = () => { if (!closed) { closed = true; wasm.niio_dicom_close(d); } };
    const release = () => { if (--open === 0) close(); };
    for (let i = 0; i < count; i++) list.push(this._series(wasm.niio_dicom_get(d, i), release));
    list.skipped = Array.from({ length: wasm.niio_dicom_skipped_count(d) }, (_, i) => {
      const p = wasm.niio_dicom_get_skipped(d, i), o = this._layout.Skipped, dv = this._dv(p);
      const str = (k) => this._string(Number(dv.getBigUint64(o[k], true)));
      return { seriesNumber: dv.getInt32(o.series_number, true), name: str('name'),
              reason: str('reason') };
    });
    list.free = () => { for (const s of list) s.free(); close(); };
    if (count === 0) close();
    return list;
  }

  _series(sp, release) {
    const o = this._layout.Series, info = this._readInfo(sp), dv = this._dv(sp);
    const u64 = (k) => Number(dv.getBigUint64(o[k], true));
    const nVolumes = dv.getUint32(o.n_volumes, true), nSlices = info.shape[2] ?? 1;
    const nTotal = nSlices * (info.shape[3] ?? 1);
    const u32s = (k) => Array.from(new Uint32Array(this.exports.memory.buffer.slice(u64(k), u64(k) + 4 * nTotal)));
    const sopUids = new TextDecoder('latin1').decode(this._bytes(u64('sop_uids'),
                                                                 u64('sop_uids_len')));
    const bVectors = Array.from({ length: nVolumes },
                                (_, k) => this._f64(u64('b_vectors') + 24 * k, 3));
    const niio = this, s = Object.assign(this._volume(info, release), {
      seriesNumber: dv.getInt32(o.series_number, true),
      name: this._string(u64('name')),
      nVolumes,
      bValues: this._f64(u64('b_values'), nVolumes),
      bVectors,
      unevenSpacing: dv.getInt32(o.uneven_spacing, true) !== 0,
      trMs: dv.getFloat64(o.tr_ms, true),
      teMs: dv.getFloat64(o.te_ms, true),
      nSlices,
      nFiles: dv.getUint32(o.n_files, true),
      sourceFiles: u32s('src_files'),
      sourceFrames: u32s('src_frames'),
      sopUids: sopUids.split('\0').slice(0, -1),
      bvecsFsl() { return niio._bvecsFsl(s.affine, s.bVectors); },
    });
    return s;
  }

  _bvecsFsl(affine, dirs) { // FSL .bvec rows (3 x n)
    const n = dirs.length, pa = this._alloc(128), pd = this._alloc(24 * n), po = this._alloc(24 * n);
    try {
      new Float64Array(this.exports.memory.buffer, pa, 16).set(flatten4x4(affine));
      new Float64Array(this.exports.memory.buffer, pd, 3 * n).set(dirs.flat());
      this.exports.niio_bvecs_fsl(pa, pd, BigInt(n), po);
      const out = this._f64(po, 3 * n);
      return [0, 1, 2].map((c) => Array.from({ length: n }, (_, k) => out[3 * k + c]));
    } finally { this._free(pa, pd, po); }
  }
}

export { Niio };
