"""Build the frozen MARS window features from aligned MRI caches."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model.encoder import sequence_encoder
from model.locator import LesionLocalizationHead, localization_features
from src.cli import cuda_setup, inputs, load_data
from src.data import native_case, read_case
from src.features import FeatureCache
from src.fs_preprocessing import aligned_geometry, crop, encode_single_scans, resize, training_starts
from src.io import atomic_json, file_sha256
from src.protocol import MARS_SHA, MODALITIES, ROI
from src.spatial import clamp_start, get_crop, native_points, proposal_starts

AXIAL_OFFSETS = np.array([-11, 0, 10])


def save_arrays(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial')
    with temporary.open('wb') as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)


def axial_layout(shape, anchor):
    """Place three windows at the in-plane position of the reference window."""
    lo, hi = min(int(shape[2] - ROI[2]), 0), max(int(shape[2] - ROI[2]), 0)
    span = AXIAL_OFFSETS[-1] - AXIAL_OFFSETS[0]
    first = np.clip(anchor[2] + AXIAL_OFFSETS[0], lo, max(lo, hi - span))
    starts = np.tile(anchor, (3, 1))
    starts[:, 2] = np.clip(first + AXIAL_OFFSETS - AXIAL_OFFSETS[0], lo, hi)
    return starts


def map_anchor(anchor, source_affine, shape, affine):
    transform = np.linalg.solve(affine, source_affine)
    half_window = (ROI - 1) / 2
    center = transform[:3, :3] @ (anchor + half_window) + transform[:3, 3]
    return clamp_start(np.rint(center - half_window).astype(int), shape)


def crop_affine(affine, start):
    translated = affine.copy()
    translated[:3, 3] += affine[:3, :3] @ start
    return translated


def native_samples(labels, affine, native, native_affines, foshan):
    arrays = {}
    for i, modality in enumerate(MODALITIES):
        if foshan:
            try:
                grid, y = native_points(native[modality], native_affines[modality], affine, labels[i])
                values = y[1]
            except AssertionError:
                grid, values = np.empty((0, 3), np.float32), np.empty(0, np.uint8)
            arrays.update({f'grid_{i}': grid, f'label_{i}': values})
        else:
            grid, y = native_points(native[modality], native_affines[modality], affine, labels[i],
                                    allow_empty=True)
            arrays.update({f'g{i}': grid, f'y{i}': y[1]})
    return arrays


@torch.inference_mode()
def build_gcnc(cache, data, row, reader, encoder, anchor, device):
    training = row['split'] == 'train'
    starts = axial_layout(np.array(reader.metadata['shape'][1:]), anchor)
    crops = [get_crop(reader, start=start, image_only=not training) for start in starts]
    batch = torch.from_numpy(np.stack([item[0] for item in crops])).to(device)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        raw = F.avg_pool3d(batch, 2).half()
        features = encoder(batch.flatten(0, 1)[:, None], normalize=True)
    levels = [level.half().unflatten(0, (len(crops), 3)).cpu().numpy() for level in features]
    raw = raw.cpu().numpy()
    native, affines = native_case(data, row) if training else (None, None)
    for rank, item in enumerate(crops):
        paths = cache.paths(row, rank, training)
        affine = item[-1]
        save_arrays(paths[0], raw=raw[rank], affine=affine,
                    **{f'l{i}': level[rank] for i, level in enumerate(levels)})
        if training:
            target = item[1]
            save_arrays(paths[1], target=target, **native_samples(target, affine, native, affines, False))
    atomic_json(paths[0].parent / 'ready.json', {'starts': starts.tolist()})


def fs_training_windows(row, shape, center, label, coverage):
    rng = np.random.default_rng(937 + int(row['sample_id']))
    starts = [center]
    for _ in range(2):
        offset = ROI // 4 + rng.integers(ROI // 2)
        starts.append(clamp_start(center + ROI // 2 - offset, shape))
    starts.extend(training_starts(row, label, coverage)[3:])
    return starts


@torch.inference_mode()
def build_foshan(cache, data, row, reader, encoder, source_anchor, device):
    training = row['split'] == 'train'
    shape, affine = aligned_geometry(row)
    source = np.array(reader.metadata['affine'])
    anchor = map_anchor(source_anchor, source, shape, affine)
    starts = axial_layout(shape, anchor)
    image = resize(reader.read('image'), shape)
    if training:
        labels = resize(reader.read('label'), shape, label=True)
        with np.load(reader.path / 'annotation_coverage.npz', allow_pickle=False) as archive:
            coverage = resize(archive['valid'], shape, label=True)
        if np.any(labels & ~coverage.astype(bool)):
            raise ValueError('Lesion annotations extend beyond valid annotation coverage')
        starts = fs_training_windows(row, shape, starts[1], labels, coverage)
        native, native_affines = native_case(data, row)
    for rank, start in enumerate(starts):
        path, = cache.paths(row, rank, training)
        scan = crop(image, start, dtype=None if training else np.float32)
        arrays = encode_single_scans(encoder, scan, device)
        grid = crop_affine(affine, start)
        if training:
            target = crop(labels, start)
            arrays.update(target=target, valid=crop(coverage, start))
            arrays.update(native_samples(target, grid, native, native_affines, True))
        else:
            arrays['affine'] = grid
        save_arrays(path, **arrays)
    atomic_json(path.parent / 'ready.json', {'starts': np.asarray(starts).tolist()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs(parser)
    parser.add_argument('--dataset', choices=('gcnc', 'foshan'), required=True)
    parser.add_argument('--mars', type=Path, required=True, help='Official MARS checkpoint')
    parser.add_argument('--localization-head', '--locator', type=Path, required=True,
                        help='Dataset-specific trained lesion localization head checkpoint')
    parser.add_argument('--feature-cache', type=Path, required=True, help='Destination feature directory')
    parser.add_argument('--splits', nargs='+', choices=('train', 'val', 'test'), default=['train', 'val', 'test'])
    parser.add_argument('--limit', type=int, help='Maximum cases per requested split')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    cuda_setup()
    data = load_data(args, args.dataset)
    device = torch.device('cuda')
    encoder = sequence_encoder(args.mars, device)
    state = torch.load(args.localization_head, map_location='cpu', weights_only=True)
    for name, value in [('manifest_sha256', data['manifest_sha256']),
                        ('mars_sha256', MARS_SHA), ('roi', ROI.tolist())]:
        if state[name] != value:
            raise ValueError(f'Locator checkpoint has an incompatible {name}')
    localization_head = LesionLocalizationHead().to(device).eval()
    localization_head.load_state_dict(state['state_dict'], strict=True)
    cache = FeatureCache(args.dataset, args.feature_cache)
    contract = dict(dataset=args.dataset, manifest_sha256=data['manifest_sha256'],
                    mars_sha256=MARS_SHA, locator_sha256=file_sha256(args.localization_head),
                    axial_offsets=AXIAL_OFFSETS.tolist())
    receipt = cache.root / 'feature_protocol.json'
    if receipt.is_file():
        if json.loads(receipt.read_text()) != contract:
            raise ValueError('Existing feature cache was generated with a different configuration')
    else:
        if cache.root.exists() and any(cache.root.iterdir()):
            raise ValueError('Use a clean directory for a new feature cache')
        cache.root.mkdir(parents=True, exist_ok=True)
        atomic_json(receipt, contract)
    build = build_gcnc if args.dataset == 'gcnc' else build_foshan
    for split in args.splits:
        rows = data['splits'][split][:args.limit]
        for i, row in enumerate(rows, 1):
            rank_zero, *_ = cache.paths(row, 0)
            if (rank_zero.parent / 'ready.json').is_file():
                cache.check([row], training=split == 'train')
                continue
            reader = read_case(row, data)
            features = localization_features(encoder, reader.read('image'), device)
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                lesion_heatmap = localization_head(features[None]).sigmoid()[0, 0].float().cpu().numpy()
            shape = np.array(reader.metadata['shape'][1:])
            reference_window_start = proposal_starts(lesion_heatmap, shape, budget=1)[0]
            build(cache, data, row, reader, encoder, reference_window_start, device)
            if i == 1 or i % 16 == 0 or i == len(rows):
                print(f'{split}: {i}/{len(rows)}', flush=True)


if __name__ == '__main__':
    main()
