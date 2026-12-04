# deepbet in the browser

Skull stripping that runs client-side; nothing is uploaded. Uses WebGPU (~1 s/scan), or falls back to WASM on the CPU (~2 s with threads, ~15 s without).
Inputs: `.nii`, `.nii.gz`, `.nii.zst` (4D: first volume), DICOM (a list if there are several series), `.hdr`/`.img`.
Output: brain (float32) and mask (uint8) as NIfTI. deepbet's `n_dilate` is not ported.
WASM threads need COOP/COEP headers and HTTPS (or localhost); `site/coi-worker.js` adds the headers on static hosts.

```
site/    the web app (index.html) and niftiview plugin (tool.js, plugin.html)
build/   exports the models to site/models with tinygrad
tests/   browser tests (playwright + headless Chromium)
```

## Run
`cd site && python -m http.server`

As a [niftiview](https://github.com/codingfisch/niftiview-app) plugin (`git clone https://github.com/codingfisch/niftiview-app ../../niftiview-app`): `cd ../../niftiview-app && zig build wasm && node web/build.mjs --plugin ../deepbet/web/site --serve` (deployed by `../.github/workflows/pages.yml`).

## Setup
```
uv venv && uv pip install -e .. nibabel numpy scipy playwright h5py torch && .venv/bin/playwright install chromium
uv pip install git+https://github.com/tinygrad/tinygrad@07821caeade16a3e954f28af9263666ab0c1bd53  # only to rebuild the models
```

## Rebuild the models
- `python build/build.py wasm` / `wasm-mt` (needs clang + wasm-ld)
- `WEBGPU_PATH=/path/libwebgpu_dawn.so python build/build.py webgpu` (Dawn, e.g. from the `wpmed92/pydawn` release; default path `build/libwebgpu_dawn_x86_64.so`)
- [niio](https://github.com/codingfisch/niio) (`site/vendor/niio/`, commit `0761647`): `cd ../niio && zig build wasm && cd bindings/js && npm run build`, then copy `niio.js`, `niio.wasm` and the licenses

## Tests
- `python tests/gen_refs.py` creates the test inputs and references with CPU torch (reads deepbet's `data/niftis/t1w.nii.gz`, which the PyPI wheel does not ship).
- `pytest tests` (WebGPU) or `pytest tests --cpu` (single-threaded WASM).
