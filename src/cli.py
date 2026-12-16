"""Shared command-line arguments for the four dataset entry points."""
import argparse
from pathlib import Path

import torch

from src.data import read_dataset
from src.features import FeatureCache


def inputs(parser):
    parser.add_argument('--manifest', type=Path, required=True, help='Archived split manifest JSON')
    parser.add_argument('--reference-root', type=Path, required=True, help='Native label reference packs')
    parser.add_argument('--image-cache', type=Path, help='Aligned MRI cache override')


def load_data(args, dataset):
    return read_dataset(dataset, args.manifest, args.reference_root, args.image_cache)


def common(parser):
    inputs(parser)
    parser.add_argument('--feature-cache', type=Path, required=True, help='Frozen MARS feature cache directory')
    parser.add_argument('--output', type=Path, required=True)


def cuda_setup():
    if not torch.cuda.is_available():
        raise RuntimeError('The archived BF16 recipes require a CUDA device.')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def train_main(dataset):
    from src.training import fit

    parser = argparse.ArgumentParser(description=f'Train SeqCoSeg on {dataset}')
    common(parser)
    parser.add_argument('--seed', type=int, default=1381)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='One epoch on a tiny train/val subset')
    if dataset == 'foshan':
        parser.add_argument('--fs-extra-cache', type=Path,
                            help='Optional archive directory containing the two supplementary training windows')
    args = parser.parse_args()
    cuda_setup()
    data = load_data(args, dataset)
    cache = FeatureCache(dataset, args.feature_cache, getattr(args, 'fs_extra_cache', None))
    fit(data, cache, args.output, seed=args.seed, smoke=args.smoke, resume=args.resume)


def test_main(dataset):
    from src.evaluation import evaluate, load_checkpoint, write_results

    parser = argparse.ArgumentParser(description=f'Validate or test SeqCoSeg on {dataset}')
    common(parser)
    checkpoint = parser.add_mutually_exclusive_group(required=True)
    checkpoint.add_argument('--run', type=Path, help='Completed training directory with selection.json')
    checkpoint.add_argument('--checkpoint', type=Path, help='Explicit frozen decoder checkpoint')
    parser.add_argument('--sha256', help='Optional expected hash for --checkpoint')
    parser.add_argument('--split', choices=('val', 'test', 'both'), default='both')
    parser.add_argument('--limit', type=int, help='Maximum cases per split for a smoke run')
    parser.add_argument('--visuals', type=int, default=0, help='Number of overlay images per split')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.visuals < 0:
        parser.error('--visuals must be nonnegative')
    if args.run and args.sha256:
        parser.error('--run already verifies the hash recorded during training')
    cuda_setup()
    data = load_data(args, dataset)
    cache = FeatureCache(dataset, args.feature_cache)
    splits = ('val', 'test') if args.split == 'both' else (args.split,)
    for split in splits:
        cache.check(data['splits'][split][:args.limit])
    model, provenance = load_checkpoint(args.checkpoint, args.run, args.sha256)
    for split in splits:
        out = args.output / split
        result = evaluate(model, cache, data['splits'][split][:args.limit], data,
                          visuals=args.visuals, visual_dir=out / 'overlays')
        result.update(provenance, dataset=dataset, split=split, manifest_sha256=data['manifest_sha256'],
                      feature_cache=str(cache.root.resolve()), full_split=args.limit is None)
        write_results(out, result)
