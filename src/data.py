"""Read the archived cohort manifest, aligned volumes and native labels."""
import json
from pathlib import Path

from src.io import file_sha256, read_reference_case
from src.protocol import COUNTS, GCNC_FINGERPRINT, MANIFEST_SHA, MODALITIES
from src.slabs import SlabCase


def read_dataset(dataset, manifest, reference_root, image_cache=None):
    digest = file_sha256(manifest)
    if digest != MANIFEST_SHA[dataset]:
        raise ValueError(f'Unexpected manifest for {dataset}: {manifest} ({digest})')
    data = json.loads(manifest.read_text())
    data.update(dataset=dataset, manifest_sha256=digest, reference_root=reference_root)
    if dataset == 'gcnc':
        data['preprocessing_fingerprint'] = GCNC_FINGERPRINT
    seen = set()
    for split, count in zip(('train', 'val', 'test'), COUNTS[dataset], strict=True):
        rows = data['splits'][split]
        if len(rows) != count:
            raise ValueError(f'Unexpected {dataset} {split} size')
        for row in rows:
            sample = row['sample_id']
            if sample in seen or row['split'] != split or Path(sample).name != sample:
                raise ValueError('Split assignment or sample identity mismatch')
            seen.add(sample)
            if image_cache is not None:
                nested = image_cache / 'cases' / sample
                row['common_cache_path'] = str(nested if nested.is_dir() else image_cache / sample)
    if dataset == 'gcnc':
        rows = data['splits']['test']
        # Row 41 is the predefined exclusion in the checksum-verified split.
        data['splits']['test'] = rows[:41] + rows[42:]
    return data


def read_case(row, data):
    reader = SlabCase(row['common_cache_path'])
    provenance = reader.metadata['provenance']
    if (provenance['sample_id'] != row['sample_id']
            or provenance['protocol_fingerprint'] != data['preprocessing_fingerprint']):
        raise ValueError('Aligned image cache and split manifest differ')
    return reader


def native_case(data, row):
    labels, affines, metadata = read_reference_case(data['reference_root'], row['sample_id'])
    if any(metadata['modalities'][key]['source_path'] != row['source_masks'][key] for key in MODALITIES):
        raise ValueError('Native labels and split manifest differ')
    return labels, affines
