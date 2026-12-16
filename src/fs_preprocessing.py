"""FS-NPC aligned physical grid and original training window pool."""
import numpy as np
from scipy.ndimage import affine_transform
import torch
from torch.nn import functional as F

from src.protocol import FEATURES, ROI

SPACING = np.array([.72123119, .76171875, 3.], dtype=np.float64)
POOL_SEED = 937


def require(condition, message):
    if not condition:
        raise ValueError(message)

def aligned_geometry(row):
    """Preserve source voxel-footprint FOV, including half-voxel translation."""
    old_shape = np.array(row['common_input_shape'][1:], dtype=np.int64)
    source_affine = np.array(row['common_input_affine'], dtype=np.float64)
    spacing = np.linalg.norm(source_affine[:3, :3], axis=0)
    shape = np.maximum(1, np.round(old_shape * spacing / SPACING)).astype(np.int64)
    scale = old_shape.astype(np.float64) / shape
    transform = np.eye(4)
    transform[:3, :3] = np.diag(scale)
    transform[:3, 3] = (scale - 1) / 2
    return shape, source_affine @ transform

def resize(array, shape, label=False):
    """Match historical scipy resize and the intentional FP16 image intermediate."""
    output = np.empty((len(array), *shape), dtype=np.uint8 if label else np.float16)
    scale = np.array(array.shape[1:]) / np.array(shape)
    for channel, source in enumerate(array):
        source = source if label else source.astype(np.float32)
        destination = output[channel] if label else np.empty(shape, dtype=np.float32)
        affine_transform(source, matrix=scale, offset=(scale - 1) / 2,
                         output=destination, mode='nearest', order=0 if label else 1,
                         prefilter=False)
        if not label:
            output[channel] = destination
    return output

def sliding_windows(shape):
    from monai.data.utils import dense_patch_slices
    padded = tuple(max(int(n), int(r)) for n, r in zip(shape, ROI))
    return dense_patch_slices(padded, tuple(ROI.tolist()), tuple((ROI * .75).astype(int).tolist()))

def training_starts(row, label, observed):
    """Historical deterministic cache pool; independent of new training seed 1381."""
    rng = np.random.default_rng(POOL_SEED + int(row['sample_id']))
    foreground = label.any(0)
    locations = np.argwhere(foreground)
    valid = observed.any(0)
    require(len(locations) > 0, 'No resampled training foreground')
    shape = np.maximum(label.shape[1:], ROI)
    choices = [locations[np.argmin(np.square(locations - locations.mean(0)).sum(1))]]
    choices += [locations[rng.integers(len(locations))] for _ in range(3)]
    starts = [np.clip(choices[0] - ROI // 2, 0, shape - ROI)]
    for location in choices[1:]:
        offset = ROI // 4 + rng.integers(ROI // 2)
        starts.append(np.clip(location - offset, 0, shape - ROI))
    candidates = sliding_windows(label.shape[1:])
    admissible = [window for window in candidates if np.count_nonzero(valid[window]) > 1000]
    if admissible:
        counts = np.array([np.count_nonzero(foreground[window]) for window in admissible])
        indices = np.argsort(counts, kind='stable')[:max(1, len(admissible) // 3)]
        negative = admissible[int(rng.choice(indices))]
        starts.append(np.array([part.start for part in negative]))
    else:
        starts.append(starts[0])
    return np.stack(starts)

def crop(array, start, dtype=None):
    output = np.zeros((3, *ROI), dtype=dtype or array.dtype)
    lower, upper = np.maximum(start, 0), np.minimum(start + ROI, array.shape[1:])
    source = tuple(slice(int(a), int(b)) for a, b in zip(lower, upper))
    target = tuple(slice(int(a), int(b)) for a, b in zip(lower - start, upper - start))
    output[(slice(None), *target)] = array[(slice(None), *source)]
    return output

@torch.inference_mode()
@torch.inference_mode()
def encode_single_scans(encoder, image, device):
    # Train cached FP16 resized crops directly. Historical val allocated a FP32
    # padded crop containing the same FP16-rounded resized image values.
    scan = torch.from_numpy(image).to(device)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        pyramid = [encoder(channel[None, None], normalize=True) for channel in scan]
    arrays = {name: torch.cat(levels).half().cpu().numpy()
              for name, levels in zip(FEATURES, zip(*pyramid))}
    arrays['raw'] = F.avg_pool3d(scan[None].float(), 2)[0].half().cpu().numpy()
    return arrays
