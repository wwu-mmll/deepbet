import gzip
import base64
import threading
import contextlib
import http.server
import numpy as np
import urllib.parse
import nibabel as nib
from pathlib import Path
from playwright.sync_api import sync_playwright
TESTS = Path(__file__).parent.resolve()
ROOT = TESTS.parent
NIFTI, ANALYZE = f'{TESTS}/nifti', f'{TESTS}/analyze'
GPU_ARGS = ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--use-angle=vulkan', '--ignore-gpu-blocklist',
            '--disable-vulkan-surface']


class Handler(http.server.SimpleHTTPRequestHandler):
    mount = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    def translate_path(self, path):
        if self.mount and path.startswith('/mount/'):
            return f'{self.mount}/{Path(urllib.parse.unquote(path.split("?")[0])).name}'
        return super().translate_path(path)

    def log_message(self, *args):
        pass

    def end_headers(self):
        self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
        self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
        super().end_headers()


@contextlib.contextmanager
def server(mount=None):
    handler = type('MountedHandler', (Handler,), {'mount': mount})
    httpd = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield f'http://127.0.0.1:{httpd.server_address[1]}'
    finally:
        httpd.shutdown()


@contextlib.contextmanager
def open_page(path='tests/harness.html', cpu=False, timeout=300000, mount=None):
    with server(mount) as url, sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, args=[] if cpu else GPU_ARGS)
        page = browser.new_page(accept_downloads=True)
        page.on('pageerror', lambda err: print('pageerror', err))
        page.on('console', lambda msg: print('console:', msg.text) if msg.type == 'error' else None)
        page.goto(f'{url}/{path}' + ('?cpu' if cpu else ''))
        page.wait_for_function('window.ready===true', timeout=timeout)
        try:
            yield page
        finally:
            browser.close()


def bet(page, directory, names, **opts):
    names = [names] if isinstance(names, str) else names
    result = page.evaluate('([d, n, o]) => bet(d, n, o)', [directory, names, opts])
    if not result['ok']:
        return result, None, None

    def load(key):
        return nib.Nifti1Image.from_bytes(gzip.decompress(base64.b64decode(result[key])))

    return result, load('brain'), load('mask')


def vox(img, dtype=None):
    return np.asarray(img.dataobj, dtype).reshape(img.shape[:3])
