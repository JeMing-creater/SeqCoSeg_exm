"""Read the frozen MARS feature archives used by the main experiments."""
import numpy as np
import torch

from src.losses import read_window
from src.protocol import ARM
from src.spatial import merge_midpoint, merge_spatial


class FeatureCache:
    def __init__(self, dataset, root, fs_extra=None):
        self.dataset = dataset
        self.root = root
        self.fs_extra = fs_extra

    def paths(self, row, rank, training=False):
        key = (row['split'], row['sample_id'])
        if self.dataset == 'gcnc':
            feature = self.root.joinpath('batched', *key, f'{rank}.npz')
            target = self.root.joinpath('targets', *key, f'{rank}.npz')
            return (feature, target) if training else (feature,)
        feature = self.root.joinpath(*key, f'{rank}.npz')
        if training and rank >= 3 and self.fs_extra is not None:
            feature = self.fs_extra.joinpath(*key, f'{rank:03d}.npz')
        return (feature,)

    def check(self, rows, training=False):
        ranks = 5 if training and self.dataset == 'foshan' else 3
        for row in rows:
            for rank in range(ranks):
                for path in self.paths(row, rank, training):
                    if not path.is_file():
                        raise FileNotFoundError(f'Missing feature input: {path}')

    def read(self, row, rank, training=False, flipped=False):
        paths = self.paths(row, rank, training)
        if self.dataset == 'foshan':
            return read_window(paths[0], training)
        with np.load(paths[0], allow_pickle=False) as archive:
            features = [archive[f'l{i}'] for i in range(5)]
            raw = archive['raw']
            if not training:
                return features, raw, archive['affine']
        with np.load(paths[1], allow_pickle=False) as archive:
            target = archive['target']
            points = [(archive[f'g{i}'], archive[f'y{i}']) for i in range(3)]
        if flipped:
            target = np.flip(target, axis=-3).copy()
            for grid, _ in points:
                grid[:, 2] *= -1
        return features, raw, target, points, flipped

    @torch.inference_mode()
    def predict(self, model, row):
        device = next(model.parameters()).device
        outputs, affines = [], []
        for rank in range(3):
            features, raw, affine = self.read(row, rank)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                output = model([torch.from_numpy(item).to(device) for item in features],
                               torch.from_numpy(raw).to(device), ARM)
            outputs.append(output if self.dataset == 'gcnc' else output.cpu())
            affines.append(affine)
        merge = merge_spatial if self.dataset == 'gcnc' else merge_midpoint
        logits, affine = merge(outputs, affines)
        return logits[0], affine
