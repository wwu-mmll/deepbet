function readSafetensors(buf) {
  const u8 = new Uint8Array(buf), n = Number(new DataView(buf).getBigUint64(0, true));
  const head = JSON.parse(new TextDecoder().decode(u8.subarray(8, 8 + n))), base = 8 + n;
  return name => {
    const e = head[name], bytes = e && u8.slice(base + e.data_offsets[0], base + e.data_offsets[1]);
    if (e?.dtype === 'F32') return bytes;
    if (e?.dtype === 'F16') return new Uint8Array(f16ToF32(new Uint16Array(bytes.buffer)).buffer);
    throw new Error('missing/unsupported weight ' + name);
  };
}

function f16ToF32(h) {
  const out = new Uint32Array(h.length);
  for (let i = 0; i < h.length; i++) {
    const sign = (h[i] & 0x8000) << 16, exp = (h[i] >> 10) & 0x1f;
    let man = h[i] & 0x3ff;
    if (exp === 0x1f) out[i] = sign | 0x7f800000 | (man << 13);
    else if (exp) out[i] = sign | ((exp + 112) << 23) | (man << 13);
    else if (!man) out[i] = sign;
    else {
      let e = 113;
      while (!(man & 0x400)) { man <<= 1; e--; }
      out[i] = sign | (e << 23) | ((man & 0x3ff) << 13);
    }
  }
  return new Float32Array(out.buffer);
}

const fetchAs = (url, as) => fetch(url).then(r => r[as]());
const align = v => (v + 15) & ~15;
const STACK_BYTES = 1 << 18;

function layoutMemory(mem, ex, info, weight, nt) {
  let ptr = align(ex.__heap_base.value);
  const place = bytes => { const p = ptr; ptr = align(ptr + bytes); return p; };
  const nvox = info.side ** 3;
  const weights = info.weights.map(weight);
  const layout = {
    weights: weights.map(w => place(w.length)),
    inPtr: place(nvox * 4), outPtr: place(nvox * 4), paramsPtr: place(16), ctlPtr: place(64),
    stacks: Array.from({length: nt - 1}, () => place(STACK_BYTES) + STACK_BYTES),
  };
  if (ptr > mem.buffer.byteLength) mem.grow(Math.ceil((ptr - mem.buffer.byteLength) / 65536));
  weights.forEach((w, i) => {
    new Uint8Array(mem.buffer, layout.weights[i], w.length).set(w);
    ex.set_buf(i, layout.weights[i]);
  });
  return layout;
}

function startThreads(module, mem, nt, {stacks, ctlPtr}) {
  return Promise.all(stacks.map((stackTop, i) => new Promise((res, rej) => {
    const w = new Worker(new URL('./worker.js', import.meta.url), {type: 'module', name: 'wasm-thread'});
    w.onmessage = () => res(w);
    w.onerror = e => rej(new Error('wasm thread failed: ' + (e.message || e)));
    w.postMessage({module, mem, tid: i + 1, nt, stackTop, ctlPtr});
  })));
}

export async function loadWasmNet(dir, name, nt = 0, manifest = null) {
  const mt = nt > 0;
  const [wasmBytes, weightsBuf] = await Promise.all([fetchAs(dir + name + (mt ? '_mt' : '') + '.wasm', 'arrayBuffer'),
                                                     fetchAs(`${dir}${name}.safetensors`, 'arrayBuffer')]);
  manifest ||= await fetchAs(dir + 'manifest.json', 'json');
  const info = {...manifest[name], weights: manifest.weights}, module = await WebAssembly.compile(wasmBytes);
  const weight = readSafetensors(weightsBuf);
  const shared = mt && new WebAssembly.Memory({initial: info.mt.pages, maximum: info.mt.maxPages, shared: true});
  const {exports: ex} = await WebAssembly.instantiate(module, mt ? {env: {memory: shared}} : {});
  const mem = shared || ex.memory, nvox = info.side ** 3;
  const layout = layoutMemory(mem, ex, info, weight, nt), {inPtr, outPtr, paramsPtr, ctlPtr} = layout;
  const ctl = mt && new Int32Array(mem.buffer, ctlPtr, 4);
  if (mt) {
    ex.set_io(outPtr, inPtr, paramsPtr);
    await startThreads(module, mem, nt, layout);
  }
  const net = async (x, p) => {
    new Float32Array(mem.buffer, inPtr, nvox).set(x);
    new Float32Array(mem.buffer, paramsPtr, 3).set(p);
    await new Promise(r => setTimeout(r));
    if (mt) {
      Atomics.store(ctl, 1, 0); Atomics.add(ctl, 0, 1); Atomics.notify(ctl, 0);
      ex.run_all(0, nt);
      for (let v; (v = Atomics.load(ctl, 1)) < nt - 1;) Atomics.wait(ctl, 1, v);
    } else ex.net(outPtr, inPtr, paramsPtr);
    return new Float32Array(mem.buffer.slice(outPtr, outPtr + nvox * 4));
  };
  net.side = info.side;
  return net;
}

// fp32 compute only: shader-f16 is not dependable across browsers and GPUs
async function loadGpuNet(dir, name, device, manifest) {
  const url = new URL(`${dir}${name}_gpu.js`, globalThis.location?.href ?? import.meta.url);
  const [{default: model}, weightsBuf] = await Promise.all([import(url.href),
                                                           fetchAs(`${dir}${name}.safetensors`, 'arrayBuffer')]);
  const run = await model.load(device, readSafetensors(weightsBuf));
  const net = async (x, p) => (await run(x, p))[0];
  net.side = manifest[name].side;
  return net;
}

export async function loadNets(dir, log = () => {}) {
  // beyond ~16 threads read, resize and gzip (~0.8 s) dominate
  const nt = Math.min(navigator.hardwareConcurrency || 4, 16);
  // threads need SharedArrayBuffer, i.e. COOP/COEP headers (coi-worker.js adds them on static hosts)
  const canThread = typeof SharedArrayBuffer !== 'undefined' && globalThis.crossOriginIsolated === true &&
    typeof Worker !== 'undefined' && typeof document === 'undefined';
  const manifest = await fetchAs(dir + 'manifest.json', 'json');
  const loadBoth = load => Promise.all([load('bbox'), load('mask')]).then(([bboxNet, maskNet]) => ({bboxNet, maskNet}));
  const backends = [
    {backend: 'GPU', load: async () => {
      const adapter = await navigator.gpu?.requestAdapter();
      if (!adapter) throw new Error('WebGPU is not available in this browser.');
      const device = await adapter.requestDevice();
      return loadBoth(name => loadGpuNet(dir, name, device, manifest));
    }},
    canThread && {backend: 'CPU', threads: nt, load: () => loadBoth(name => loadWasmNet(dir, name, nt, manifest))},
    {backend: 'CPU', threads: 1, load: () => loadBoth(name => loadWasmNet(dir, name, 0, manifest))},
  ].filter(Boolean);
  for (const [i, {load, ...info}] of backends.entries()) {
    try { return {...info, nets: await load()}; }
    catch (e) { if (i === backends.length - 1) throw e; log(`${e.message} Trying the next backend`); }
  }
}
