import os
import pytest
import shutil
import struct
import subprocess
import numpy as np
import nibabel as nib

from helpers import NIFTI, bet, vox
SRC = f'{NIFTI}/int16_orig.nii.gz'


@pytest.fixture
def tmp_dir():
    d = f'{NIFTI}/_tmp_inputs'
    os.makedirs(d, exist_ok=True)
    yield d
    shutil.rmtree(d)


@pytest.mark.skipif(shutil.which('zstd') is None, reason='zstd is not installed')
def test_zstd(page, tmp_dir):
    raw = f'{tmp_dir}/in.nii'
    nib.save(nib.load(SRC), raw)
    subprocess.run(['zstd', '-q', raw, '-o', raw + '.zst'], check=True)
    res, _, mask = bet(page, 'nifti/_tmp_inputs', 'in.nii.zst')
    assert res['ok'], res.get('err')
    ref = nib.load(f'{NIFTI}/ref_mask_int16_orig.nii.gz')
    assert (vox(mask) != vox(ref)).sum() == 0


def element(group, elem, vr, value):
    if vr in ('OB', 'OW', 'OF'):
        return struct.pack('<HH2sHI', group, elem, vr.encode(), 0, len(value)) + value
    return struct.pack('<HH2sH', group, elem, vr.encode(), len(value)) + value


def pad(s, c=b' '):
    s = s.encode() if isinstance(s, str) else s
    return s + (c if len(s) % 2 else b'')


def write_series(path, img):
    data = np.asarray(img.dataobj).astype('<i2')
    nx, ny, nz = data.shape[:3]
    A, zooms = img.affine, img.header.get_zooms()[:3]
    lps = np.diag([-1, -1, 1, 1]) @ A
    row_dir, col_dir = lps[:3, 0] / zooms[0], lps[:3, 1] / zooms[1]
    uid = '1.2.826.0.1.3680043.8.498.'
    for k in range(nz):
        pos = lps @ np.array([0, 0, k, 1])
        ds = b''.join([
            element(0x0008, 0x0016, 'UI', pad('1.2.840.10008.5.1.4.1.1.4', b'\0')),
            element(0x0008, 0x0018, 'UI', pad(f'{uid}9.{k + 1}', b'\0')),
            element(0x0008, 0x0060, 'CS', pad('MR')),
            element(0x0008, 0x103E, 'LO', pad('T1 MPRAGE')),
            element(0x0010, 0x0010, 'PN', pad('Test')),
            element(0x0018, 0x0050, 'DS', pad(f'{zooms[2]:.6f}')),
            element(0x0020, 0x000D, 'UI', pad(uid + '7', b'\0')),
            element(0x0020, 0x000E, 'UI', pad(uid + '8', b'\0')),
            element(0x0020, 0x0011, 'IS', pad('3')),
            element(0x0020, 0x0013, 'IS', pad(str(k + 1))),
            element(0x0020, 0x0032, 'DS', pad('\\'.join(f'{v:.6f}' for v in pos))),
            element(0x0020, 0x0037, 'DS', pad('\\'.join(f'{v:.6f}' for v in [*row_dir, *col_dir]))),
            element(0x0028, 0x0002, 'US', struct.pack('<H', 1)),
            element(0x0028, 0x0004, 'CS', pad('MONOCHROME2')),
            element(0x0028, 0x0010, 'US', struct.pack('<H', ny)),
            element(0x0028, 0x0011, 'US', struct.pack('<H', nx)),
            element(0x0028, 0x0030, 'DS', pad(f'{zooms[1]:.6f}\\{zooms[0]:.6f}')),
            element(0x0028, 0x0100, 'US', struct.pack('<H', 16)),
            element(0x0028, 0x0101, 'US', struct.pack('<H', 16)),
            element(0x0028, 0x0102, 'US', struct.pack('<H', 15)),
            element(0x0028, 0x0103, 'US', struct.pack('<H', 1)),
            element(0x7FE0, 0x0010, 'OW', data[:, :, k].T.tobytes()),
        ])
        meta = element(0x0002, 0x0010, 'UI', pad('1.2.840.10008.1.2.1', b'\0'))
        meta = element(0x0002, 0x0000, 'UL', struct.pack('<I', len(meta))) + meta
        with open(f'{path}/s{k + 1:04d}.dcm', 'wb') as f:
            f.write(b'\0' * 128 + b'DICM' + meta + ds)


@pytest.mark.skipif(shutil.which('dcm2niix') is None, reason='dcm2niix is not installed')
def test_dicom_vs_dcm2niix(page, tmp_dir):
    write_series(tmp_dir, nib.load(SRC))
    names = sorted(f for f in os.listdir(tmp_dir) if f.endswith('.dcm'))
    subprocess.run(['dcm2niix', '-z', 'n', '-f', 'ref', '-o', tmp_dir, tmp_dir], check=True, capture_output=True)
    res, brain, mask = bet(page, 'nifti/_tmp_inputs', names)
    assert res['ok'], res.get('err')
    assert mask.shape == (256, 256, 160)
    ref = nib.as_closest_canonical(nib.load(f'{tmp_dir}/ref.nii'))
    assert np.allclose(nib.as_closest_canonical(mask).affine, ref.affine, atol=1e-3)
    ref_res, ref_brain, ref_mask = bet(page, 'nifti/_tmp_inputs', 'ref.nii')
    assert ref_res['ok'], ref_res.get('err')
    a, b = nib.as_closest_canonical(mask), nib.as_closest_canonical(ref_mask)
    assert (vox(a) != vox(b)).sum() == 0
    assert abs(res['tiv'] - ref_res['tiv']) < 1e-3


def test_dicom_in_the_page(page, tmp_dir, tmp_path):
    write_series(tmp_dir, nib.load(SRC))
    site = page.context.browser.new_page(accept_downloads=True)
    site.goto(page.url.replace('tests/harness.html', 'site/index.html'))
    site.wait_for_function('window.ready===true', timeout=300000)
    site.set_input_files('#file', [f'{tmp_dir}/{f}' for f in sorted(os.listdir(tmp_dir))])
    site.wait_for_selector('#results a[download="T1_MPRAGE_3_mask.nii.gz"][href]', timeout=240000)
    with site.expect_download() as download:
        site.click('a[download$="_mask.nii.gz"]')
    download.value.save_as(tmp_path / 'm.nii.gz')
    site.close()
    res, _, ref = bet(page, 'nifti/_tmp_inputs', sorted(os.listdir(tmp_dir)))
    assert res['ok'], res.get('err')
    assert (vox(nib.load(tmp_path / 'm.nii.gz')) != vox(ref)).sum() == 0
