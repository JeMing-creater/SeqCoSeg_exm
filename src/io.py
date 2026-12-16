"""Atomic outputs and verified native-grid labels."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import nibabel as nib
import numpy as np

from src.protocol import MODALITIES

def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def atomic_json(path, value):
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix=f'.{path.name}.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.write('\n')
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)

def _sample_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[^\W_][\w.-]{0,127}', value):
        raise ValueError('expected safe string sample ID')
    return value

def _inspect(path):
    image = nib.load(path)
    data = np.asanyarray(image.dataobj)
    if (data.ndim != 3 or min(data.shape) < 1 or not np.isfinite(data).all()
            or not np.isin(data, [0, 1]).all()):
        raise ValueError('expected finite binary 3D source mask')
    affine = np.asarray(image.affine, dtype=np.float64)
    if (affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.allclose(affine[3], [0, 0, 0, 1])
            or abs(np.linalg.det(affine[:3, :3])) < 1e-12):
        raise ValueError('expected valid native affine')
    data = np.ascontiguousarray(data, dtype=np.uint8)
    metadata = dict(shape=list(data.shape), affine=affine.tolist(),
                    binary_array_sha256=hashlib.sha256(data.tobytes()).hexdigest(),
                    foreground_voxels=int(np.count_nonzero(data)))
    data.setflags(write=False)
    affine.setflags(write=False)
    return data, affine, metadata

def read_reference_case(root, sample_id):
    """Return read-only binary arrays, native affines and verified metadata."""
    directory = Path(root)/_sample_id(sample_id)
    metadata_file = directory/'metadata.json'
    if file_sha256(metadata_file) != (directory/'metadata.sha256').read_text().strip():
        raise ValueError('reference metadata checksum mismatch')
    metadata = json.loads(metadata_file.read_text())
    if metadata.get('version') != 1 or metadata.get('sample_id') != sample_id:
        raise ValueError('reference metadata sample/version mismatch')
    if set(metadata['modalities']) != set(MODALITIES):
        raise ValueError('reference modality coverage mismatch')
    labels, affines = {}, {}
    for index, mod in enumerate(MODALITIES):
        item = metadata['modalities'][mod]
        if item['file'] != f'label_{index}.nii.gz':
            raise ValueError('unexpected reference file name')
        path = directory/item['file']
        if file_sha256(path) != item['source_sha256']:
            raise ValueError('reference file checksum mismatch')
        data, affine, actual = _inspect(path)
        for key in ['shape', 'binary_array_sha256', 'foreground_voxels']:
            if actual[key] != item[key]:
                raise ValueError(f'reference semantic checksum/metadata mismatch: {key}')
        if not np.array_equal(affine, item['affine']):
            raise ValueError('reference affine mismatch')
        labels[mod], affines[mod] = data, affine
    return labels, affines, metadata
