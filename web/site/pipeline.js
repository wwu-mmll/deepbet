import {loadVolume, niio, reorder} from './formats.js';
const f = Math.fround;
const FLOAT_MAX = 3.4028234663852886e38;

const nanToNum = x => Float32Array.from(x, v => v !== v ? 0 : Math.max(-FLOAT_MAX, Math.min(FLOAT_MAX, v)));

async function predictMask(x, shape, {bboxNet, maskNet}) {
  const bboxGrid = Array(3).fill(bboxNet.side), grid = Array(3).fill(maskNet.side);
  if (x.some(v => !isFinite(v))) x = nanToNum(x);
  const small = resize(x, shape, bboxGrid);
  const [low, high] = quantiles(small, [.005, .995]);
  const bboxMask = Uint8Array.from(await bboxNet(small, new Float32Array([low, high, .5])));
  largestComponent(bboxMask, bboxGrid);
  const bbox = bboxWithMargin(bboxMask, bboxGrid, shape);
  const cropShape = bbox.map(b => b[1] - b[0]), crop = resize(x, shape, grid, bbox);
  const cropMask = resize(await maskNet(crop, new Float32Array([low, high, .5])), grid, cropShape, null, Uint8Array);
  fillHoles(largestComponent(cropMask, cropShape), cropShape);
  const mask = new Uint8Array(x.length);
  for (let i = 0, p = 0; i < cropShape[0]; i++) for (let j = 0; j < cropShape[1]; j++) {
    let q = ((bbox[0][0] + i) * shape[1] + bbox[1][0] + j) * shape[2] + bbox[2][0];
    for (let k = 0; k < cropShape[2]; k++) mask[q++] = cropMask[p++];
  }
  return mask;
}

// volumes stay C-ordered ([x][y][z], z fastest), so niio's reorientation plan runs on the reversed axes
const cPlan = ({perm, flip}) => ({perm: perm.map((_, w) => 2 - perm[2 - w]), flip: flip.map((_, w) => flip[2 - w])});

export async function bet(files, nets, opts = {}) {
  const vol = await loadVolume(files, opts);
  const nio = await niio(), {shape, spacing, affine} = vol, plan = nio.orientPlan(affine, shape), cp = cPlan(plan);
  const rev = s => s.slice().reverse(), rasShape = plan.shape;
  const isRas = plan.perm.every((a, w) => a === w) && !plan.flip.some(Boolean);
  const reorient = (a, sh, inverse) => isRas ? a : nio.reorient(a, rev(sh), cp, {inverse});
  let x = reorient(vol.x, shape, false);
  vol.x = null;
  const mask = await predictMask(x, rasShape, nets);
  let count = 0;
  for (let i = 0; i < mask.length; i++) if (mask[i]) count++; else x[i] = 0;
  const maskOut = reorient(mask, rasShape, true);
  x = reorient(x, rasShape, true);
  const outShape = [...shape, ...Array(vol.ndim - 3).fill(1)];
  const spec = {shape: outShape, spacing, affine, header: {descrip: 'deepbet'}};
  const brainNii = nio.writeNifti({...spec, dtype: 'f32', data: reorder(x, shape, false)});
  const maskNii = nio.writeNifti({...spec, dtype: 'u8', data: reorder(maskOut, shape, false)});
  return {brainNii, maskNii, tiv: 1e-3 * count * spacing[0] * spacing[1] * spacing[2]};
}

// torch's nearest-exact, with float32 arithmetic like torch
function nearestIdx(inN, outN) {
  const idx = new Int32Array(outN), scale = f(inN / outN);
  for (let o = 0; o < outN; o++) idx[o] = Math.min(Math.floor(f(f(o + .5) * scale)), inN - 1);
  return idx;
}

function resize(src, inShape, outShape, crop = null, Out = Float32Array) {
  const o0 = crop ? crop.map(c => c[0]) : [0, 0, 0], e = crop ? crop.map(c => c[1] - c[0]) : inShape;
  const [ix, iy, iz] = [0, 1, 2].map(a => nearestIdx(e[a], outShape[a]));
  const out = new Out(outShape[0] * outShape[1] * outShape[2]);
  let p = 0;
  for (let i = 0; i < outShape[0]; i++) for (let j = 0; j < outShape[1]; j++) {
    const row = ((o0[0] + ix[i]) * inShape[1] + (o0[1] + iy[j])) * inShape[2] + o0[2];
    for (let k = 0; k < outShape[2]; k++) out[p++] = src[row + iz[k]];
  }
  return out;
}

function sortableKeys(x) {
  const u = new Uint32Array(x.buffer, x.byteOffset, x.length), k = new Uint32Array(x.length);
  for (let i = 0; i < u.length; i++) k[i] = u[i] & 0x80000000 ? ~u[i] : u[i] | 0x80000000;
  return k;
}

function selectRanks(x, ranks) {
  const keys = sortableKeys(x), hist = new Uint32Array(65536), out = new Map();
  const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
  for (let i = 0; i < keys.length; i++) hist[keys[i] >>> 16]++;
  for (const r of ranks) {
    let acc = 0, b = 0;
    while (acc + hist[b] <= r) acc += hist[b++];
    const bucket = new Uint32Array(hist[b]);
    for (let i = 0, n = 0; i < keys.length; i++) if (keys[i] >>> 16 === b) bucket[n++] = keys[i];
    const key = bucket.sort()[r - acc];
    u32[0] = key & 0x80000000 ? key & 0x7fffffff : ~key;
    out.set(r, f32[0]);
  }
  return out;
}

// exact quantiles like deepbet's, not approximations
function quantiles(x, qs) {
  const n = x.length, p = qs.map(q => {
    const pos = f(f(q) * (n - 1)), lo = Math.floor(pos);
    return {pos, lo, hi: Math.min(lo + 1, n - 1)};
  });
  const v = selectRanks(x, [...new Set(p.flatMap(e => [e.lo, e.hi]))]);
  return p.map(({pos, lo, hi}) => {
    const w = f(pos - lo), a = v.get(lo), b = v.get(hi);
    return w < .5 ? f(a + f(w * f(b - a))) : f(b - f(f(b - a) * f(1 - w)));
  });
}

function findRuns(m, [nx, ny, nz], val) {
  const rows = nx * ny, rowStart = new Int32Array(rows + 1), start = [], end = [];
  for (let r = 0; r < rows; r++) {
    rowStart[r] = start.length;
    for (let k = 0, o = r * nz; k < nz;) {
      if (m[o + k] !== val) { k++; continue; }
      start.push(k);
      while (k < nz && m[o + k] === val) k++;
      end.push(k - 1);
    }
  }
  rowStart[rows] = start.length;
  return {rowStart, start: Int32Array.from(start), end: Int32Array.from(end), n: start.length};
}

const unionFind = n => Int32Array.from({length: n}, (_, i) => i);
function find(p, x) {
  while (p[x] !== x) x = p[x] = p[p[x]];
  return x;
}
function union(p, a, b) {
  a = find(p, a); b = find(p, b);
  if (a !== b) p[Math.max(a, b)] = Math.min(a, b);
}

function unionRuns({rowStart, start, end}, [nx, ny], uf, nbrs, slack) {
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) for (const [di, dj] of nbrs) {
    const i2 = i + di, j2 = j + dj;
    if (i2 < 0 || i2 >= nx || j2 < 0 || j2 >= ny) continue;
    const r = i * ny + j, r2 = i2 * ny + j2, ae = rowStart[r + 1], be = rowStart[r2 + 1];
    let a = rowStart[r], b = rowStart[r2];
    while (a < ae && b < be) {
      if (start[a] <= end[b] + slack && start[b] <= end[a] + slack) union(uf, a, b);
      if (end[a] < end[b]) a++; else b++;
    }
  }
}

// 26-connected, like deepbet (cc3d)
function largestComponent(m, shape) {
  const nz = shape[2], {rowStart, start, end, n} = findRuns(m, shape, 1), uf = unionFind(n), size = new Float64Array(n);
  unionRuns({rowStart, start, end}, shape, uf, [[0, 1], [1, -1], [1, 0], [1, 1]], 1);
  for (let a = 0; a < n; a++) size[find(uf, a)] += end[a] - start[a] + 1;
  let best = -1, bestSize = 0;
  for (let a = 0; a < n; a++) if (size[a] > bestSize) [bestSize, best] = [size[a], a];
  m.fill(0);
  for (let r = 0; r < shape[0] * shape[1]; r++) for (let a = rowStart[r]; a < rowStart[r + 1]; a++) {
    if (find(uf, a) === best) m.fill(1, r * nz + start[a], r * nz + end[a] + 1);
  }
  return m;
}

// 6-connected, like scipy's binary_fill_holes
function fillHoles(m, shape) {
  const [nx, ny, nz] = shape, runs = findRuns(m, shape, 0), {rowStart, start, end, n} = runs;
  const uf = unionFind(n + 1), OUTSIDE = n;
  unionRuns(runs, shape, uf, [[0, 1], [1, 0]], 0);
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const r = i * ny + j, edge = i === 0 || j === 0 || i === nx - 1 || j === ny - 1;
    for (let a = rowStart[r]; a < rowStart[r + 1]; a++) {
      if (edge || start[a] === 0 || end[a] === nz - 1) union(uf, a, OUTSIDE);
    }
  }
  const outside = find(uf, OUTSIDE);
  for (let r = 0; r < nx * ny; r++) for (let a = rowStart[r]; a < rowStart[r + 1]; a++) {
    if (find(uf, a) !== outside) m.fill(1, r * nz + start[a], r * nz + end[a] + 1);
  }
  return m;
}

const roundHalfEven = v => {
  const r = Math.round(v);
  return Math.abs(v % 1) === .5 && r % 2 !== 0 ? r - 1 : r;
};

function bboxWithMargin(mask, grid, shape) {
  const [nx, ny, nz] = grid, cnt = grid.map(n => new Float64Array(n)), thr = f(.02), margin = .1, out = [];
  for (let i = 0, p = 0; i < nx; i++) for (let j = 0; j < ny; j++) for (let k = 0; k < nz; k++, p++) {
    if (mask[p]) { cnt[0][i]++; cnt[1][j]++; cnt[2][k]++; }
  }
  for (let a = 0; a < 3; a++) {
    const N = grid[(a + 1) % 3] * grid[(a + 2) % 3];
    let lo = -1, hi = -1;
    for (let i = 0; i < grid[a]; i++) if (f(cnt[a][i] / N) > thr) { if (lo < 0) lo = i; hi = i; }
    if (lo < 0) throw new Error('Not enough foreground to calculate bounding box');
    const sc = f(shape[a] / grid[a]), c = f(sc * f((hi + 1 + lo) / 2));
    const s = f(f(sc * (hi + 1 - lo)) * f(1 + f(2 * f(margin))));
    const cr = roundHalfEven(c), sr = roundHalfEven(s);
    out.push([Math.max(0, Math.trunc(f(cr - f(sr / 2)))), Math.min(shape[a], Math.trunc(f(cr + f(sr / 2))))]);
  }
  return out;
}
