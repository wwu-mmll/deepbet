import os
import sys
import gzip
import json
import torch
import struct
import warnings
import numpy as np
import nibabel as nib
from deepbet.utils import DATA_PATH
from deepbet.bet import BrainExtraction
from nibabel import orientations as orient
from nibabel.spm2analyze import Spm2AnalyzeImage

from helpers import NIFTI, ANALYZE
T1_PATH = f'{DATA_PATH}/niftis/t1w.nii.gz'
warnings.filterwarnings('ignore')


def reorient(arr, affine, code):
    transform = orient.ornt_transform(orient.io_orientation(affine), orient.axcodes2ornt(code))
    return orient.apply_orientation(arr, transform), affine @ orient.inv_ornt_aff(transform, arr.shape)


def save_nifti(name, arr, affine, dtype, patch=None, endian='<', qform_only=False):
    header = nib.Nifti1Header(endianness=endian)
    header.set_data_dtype(np.dtype(dtype).newbyteorder(endian))
    img = nib.Nifti1Image(arr.astype(np.dtype(dtype).newbyteorder(endian)), affine, header)
    if qform_only:
        img.set_sform(None, code=0)
        img.set_qform(affine, code=1)
    path = f'{NIFTI}/{name}.nii'
    img.to_filename(path)
    with open(path, 'rb') as f:
        raw = bytearray(f.read())
    if patch:
        struct.pack_into(endian + 'ff', raw, 112, *patch)
    with gzip.open(path + '.gz', 'wb') as f:
        f.write(bytes(raw))
    os.remove(path)
    return name + '.nii.gz'


def make_nifti():
    os.makedirs(NIFTI, exist_ok=True)
    src = nib.load(T1_PATH)
    base, affine = np.asarray(src.dataobj).astype(np.int16), src.affine
    names = [save_nifti('int16_orig', base, affine, np.int16), save_nifti('float32', base, affine, np.float32),
             save_nifti('float64', base, affine, np.float64),
             save_nifti('uint8', np.clip(base // 8, 0, 255), affine, np.uint8),
             save_nifti('uint16', np.clip(base, 0, None), affine, np.uint16),
             save_nifti('int32', base.astype(np.int32), affine, np.int32),
             save_nifti('int16_scaled', base, affine, np.int16, patch=(2.0, 10.0)),
             save_nifti('int16_bigendian', base, affine, np.int16, endian='>'),
             save_nifti('int16_qform_only', base, affine, np.int16, qform_only=True)]
    for code in ['LAS', 'RPI', 'PIR', 'SLP']:
        names.append(save_nifti('ornt_' + code, *reorient(base, affine, code), np.int16))
    names.append(save_nifti('vol4d', np.stack([base, base // 2], -1).astype(np.float32), affine, np.float32))
    with_nonfinite = base.astype(np.float32)
    with_nonfinite[:5, :5, :5] = np.nan
    with_nonfinite[10, 10, 10] = np.inf
    with_nonfinite[11, 11, 11] = -np.inf
    names.append(save_nifti('nan_inf', with_nonfinite, affine, np.float32))
    # CPU torch: GPU torch uses TF32 and differs by ~1e-3, which flips voxels
    extractor = BrainExtraction(no_gpu=True)
    tivs = {}
    for name in names:
        with torch.no_grad():
            _, _, tiv = extractor.run(f'{NIFTI}/{name}', f'{NIFTI}/ref_brain_{name}', f'{NIFTI}/ref_mask_{name}')
        tivs[name] = float(tiv)
        print(name, flush=True)
    with open(f'{NIFTI}/list.json', 'w') as f:
        json.dump({'files': names, 'tiv': tivs}, f)


def make_analyze():
    os.makedirs(ANALYZE, exist_ok=True)
    src = nib.load(T1_PATH)
    volume, affine = np.asarray(src.dataobj).astype(np.int16), src.affine
    nib.Nifti1Pair(volume, affine).to_filename(f'{ANALYZE}/pair_ni1.img')
    nib.Nifti1Pair(volume.astype(np.float32), affine).to_filename(f'{ANALYZE}/pair_f32.img')
    analyze = Spm2AnalyzeImage(volume, affine)
    analyze.header['scl_slope'] = 0.5
    analyze.to_filename(f'{ANALYZE}/analyze_spm.img')
    Spm2AnalyzeImage(volume.astype(np.uint8), affine).to_filename(f'{ANALYZE}/analyze_u8.img')
    cases = {name: [f'{name}.img', f'{name}.hdr'] for name in ('pair_ni1', 'pair_f32', 'analyze_spm', 'analyze_u8')}
    with open(f'{ANALYZE}/list.json', 'w') as f:
        json.dump(cases, f)
    for fname in os.listdir(ANALYZE):
        if fname.endswith('.mat'):
            os.remove(f'{ANALYZE}/{fname}')
    extractor = BrainExtraction(no_gpu=True)
    tivs = {}
    for name, files in cases.items():
        img, mask, tiv = extractor.run(f'{ANALYZE}/{files[0]}')
        img.to_filename(f'{ANALYZE}/ref_brain_{name}.nii.gz')
        mask.to_filename(f'{ANALYZE}/ref_mask_{name}.nii.gz')
        tivs[name] = tiv
        print(name, img.shape, img.get_data_dtype(), round(tiv, 2), flush=True)
    with open(f'{ANALYZE}/tiv.json', 'w') as f:
        json.dump(tivs, f)


if __name__ == '__main__':
    which = sys.argv[1:] or ['nifti', 'analyze']
    if 'nifti' in which:
        make_nifti()
    if 'analyze' in which:
        make_analyze()
