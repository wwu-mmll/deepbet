import os
import json
import pytest
import numpy as np
import nibabel as nib

from helpers import NIFTI, bet, vox
VARIANTS = json.load(open(f'{NIFTI}/list.json')) if os.path.exists(f'{NIFTI}/list.json') else {'files': [], 'tiv': {}}


@pytest.mark.parametrize('name', VARIANTS['files'])
def test_nifti(page, name):
    res, js_brain, js_mask = bet(page, 'nifti', name)
    assert res['ok'], res.get('err')
    ref_brain, ref_mask = nib.load(f'{NIFTI}/ref_brain_{name}'), nib.load(f'{NIFTI}/ref_mask_{name}')
    assert js_brain.shape == ref_brain.shape and js_mask.shape == ref_mask.shape
    assert np.allclose(ref_brain.affine, js_brain.affine, atol=1e-4)
    assert abs(res['tiv'] - VARIANTS['tiv'][name]) < 1e-3
    assert (vox(ref_mask) != vox(js_mask)).sum() == 0
    ref_data, js_data = vox(ref_brain, np.float64), vox(js_brain, np.float64)
    # deepbet saves integer inputs with nibabel's float->int rescale: up to one slope step of error
    slope = float(ref_brain.dataobj.slope)
    tol = max(slope, 1e-3) if np.isfinite(slope) and slope != 1 else 0
    assert np.all((np.abs(ref_data - js_data) <= tol) | (np.isnan(ref_data) & np.isnan(js_data)))
