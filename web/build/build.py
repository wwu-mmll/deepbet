import re
import sys
import json
import time
import subprocess
import numpy as np
from pathlib import Path
from tinygrad import Tensor
from tinygrad.helpers import DEV
from tinygrad.nn.state import safe_save

from linknet import LinkNet3d
from export import export_model
from wasm_mt import make_threaded, memory_limits
BUILD_DIR = Path(__file__).parent.resolve()
SITE_DIR = BUILD_DIR.parent / 'site'
MODELS_DIR = SITE_DIR / 'models'
NETS = {'bbox': 128, 'mask': 256}
LIBC = '''
void* memset(void* d, int c, __SIZE_TYPE__ n) {
    unsigned char* p = d;
    while (n--) *p++ = (unsigned char)c;
    return d;
}
void* memcpy(void* d, const void* s, __SIZE_TYPE__ n) {
    unsigned char* p = d;
    const unsigned char* q = s;
    while (n--) *p++ = *q++;
    return d;
}
'''
CLANG_FLAGS = ['--target=wasm32', '-O3', '-msimd128', '-ffreestanding', '-nostdlib', '-fno-builtin', '-Wno-everything',
               '-Wl,--no-entry', '-Wl,--export=set_buf', '-Wl,--export=__heap_base', '-Wl,--max-memory=4294967296',
               '-Wl,-z,stack-size=1048576']
ST_FLAGS = ['-Wl,--export=net']
MT_FLAGS = ['-matomics', '-mbulk-memory', '-Wl,--shared-memory', '-Wl,--import-memory', '-Wl,--export=run_all',
            '-Wl,--export=set_io', '-Wl,--export=__stack_pointer']


class MaskNet:
    def __init__(self, net):
        self.net = net

    def __call__(self, x, params):
        low, high, threshold = params[0], params[1], params[2]
        x = ((x - low) / (high - low)).clip(0, 1)
        x = (x - x.mean()) / x.std()
        x = 0.226 * x + 0.449
        # the weights have the last conv folded to the foreground channel (softmax of 2 == sigmoid of the difference)
        return (self.net(x)[:, 0] > threshold).cast('float32')


def build_webgpu(name, side, export_args):
    js, state = export_model(*export_args, name=name)
    (MODELS_DIR / f'{name}_gpu.js').write_text(js)
    safe_save({k: half_if_exact(v) for k, v in state.items()}, f'{MODELS_DIR}/{name}.safetensors')
    update_manifest(name, side)


# fp16 only where exact, so the file holds the fp32 weights losslessly (fp16 activations flip 20-50 voxels, int8 ~500)
def half_if_exact(t):
    a = t.numpy()
    return Tensor(a.astype(np.float16), device='CPU') if (a.astype(np.float16) == a).all() else t


def update_manifest(name, side, **fields):
    path = MODELS_DIR / 'manifest.json'
    manifest = json.loads(path.read_text()) if path.exists() else {}
    if 'weights' in fields:
        manifest['weights'] = fields.pop('weights')
    manifest.setdefault(name, {}).update(side=side, **fields)
    path.write_text(json.dumps(manifest))


def build_wasm(name, side, export_args, mt):
    c_code, weights = export_model(*export_args)
    src, flags = (make_threaded(c_code), MT_FLAGS) if mt else (c_code.replace('#include <tgmath.h>', ''), ST_FLAGS)
    wasm = MODELS_DIR / f'{name}{"_mt" if mt else ""}.wasm'
    subprocess.run(['clang', *CLANG_FLAGS, *flags, '-x', 'c', '-', '-o', wasm], input=src + LIBC, text=True, check=True)
    fields = {'weights': weights}
    if mt:
        fields['mt'] = dict(zip(('pages', 'maxPages'), memory_limits(wasm.read_bytes())))
    update_manifest(name, side, **fields)


# every export gets a new cache version so clients refetch the models; with the same toolchain the files are byte-identical
def bump_cache():
    path = SITE_DIR / 'coi-worker.js'
    path.write_text(re.sub(r"CACHE_VERSION = '[^']*'", f"CACHE_VERSION = '{int(time.time())}'", path.read_text()))


def main(target):
    DEV.value = 'WEBGPU' if target == 'webgpu' else 'CPU'
    for name, side in NETS.items():
        net = MaskNet(LinkNet3d(MODELS_DIR / f'{name}.safetensors').realize())
        export_args = (net, target.split('-')[0], Tensor.zeros(1, 1, side, side, side), Tensor.zeros(3))
        if target == 'webgpu':
            build_webgpu(name, side, export_args)
        else:
            build_wasm(name, side, export_args, mt=target == 'wasm-mt')
        print(name, 'done')
    bump_cache()


if __name__ == '__main__':
    assert sys.argv[1:2] and sys.argv[1] in ('webgpu', 'wasm', 'wasm-mt'), 'Usage: python build.py webgpu|wasm|wasm-mt'
    main(sys.argv[1])
