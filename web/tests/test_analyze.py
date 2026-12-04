import os
import json
import pytest
import numpy as np
import nibabel as nib

from helpers import ANALYZE, bet, vox
CASES = json.load(open(f'{ANALYZE}/list.json')) if os.path.exists(f'{ANALYZE}/list.json') else {}


@pytest.mark.parametrize('name', CASES)
def test_analyze(page, name):
    res, js_brain, js_mask = bet(page, 'analyze', CASES[name])
    assert res['ok'], res.get('err')
    ref_brain, ref_mask = nib.load(f'{ANALYZE}/ref_brain_{name}.nii.gz'), nib.load(f'{ANALYZE}/ref_mask_{name}.nii.gz')
    assert js_brain.shape == ref_brain.shape
    assert np.abs(js_brain.affine - ref_brain.affine).max() < 1e-4
    flips = (vox(js_mask) != vox(ref_mask)).sum()
    # WASM sums in another order than torch; Metal WebGPU and macOS torch differ by ~1 voxel
    assert flips <= 5
    voxel_ml = 1e-3 * np.prod(ref_brain.header.get_zooms()[:3])
    assert abs(res['tiv'] - json.load(open(f'{ANALYZE}/tiv.json'))[name]) < 1e-3 + flips * voxel_ml
    same = vox(js_mask) == vox(ref_mask)
    diff = np.abs(vox(js_brain, np.float64) - vox(ref_brain, np.float64))
    assert np.nanmax(diff[same]) < .05
