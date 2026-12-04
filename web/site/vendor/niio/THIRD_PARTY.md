# Third-party code

niio vendors two unmodified C libraries in `src/vendor/`. `src/dicom/ge_timing.zig` is derived from
[dcm2niix](https://github.com/rordenlab/dcm2niix) (Copyright (c) 2014-2025 Chris Rorden,
BSD license, `src/dicom/DCM2NIIX-LICENSE`).

| Library | Version | Where | License |
|---|---|---|---|
| [Zstandard](https://github.com/facebook/zstd) | 1.5.7 | `src/vendor/zstd.c` (full), `src/vendor/zstddeclib.c` (decoder only, used for wasm) | BSD-3-Clause, `src/vendor/ZSTD-LICENSE` |
| [libdeflate](https://github.com/ebiggers/libdeflate) | 1.26 | `src/vendor/libdeflate/` (native builds) | MIT, `src/vendor/libdeflate/COPYING` |

`src/vendor/shim/` holds two tiny libc header stubs used only to compile Zstandard for `wasm32-freestanding`.

`zstd.c` / `zstddeclib.c` are the official single-file amalgamations (`build/single_file_libs/` of the zstd release).
