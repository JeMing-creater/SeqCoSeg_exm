"""Dice, HD95 and overlays on the original label grids."""
import numpy as np

from src.data import native_case, read_case
from src.component_postprocessing import largest_connected_component
from src.native_surface_metrics import surface_hd95
from src.physical_grid_logits import resample_logits_to_grid
from src.protocol import MODALITIES

def plot_case(destination, reader, masks):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    raw = reader.read('image').astype(np.float32, copy=False)
    affine = np.asarray(reader.metadata['affine'])
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), squeeze=False)
    for channel, (ax, (truth, pred, grid)) in enumerate(zip(axes[0], masks)):
        target = truth if truth.any() else pred
        z = int(target.sum(axis=(0, 1)).argmax()) if target.any() else truth.shape[2] // 2
        plane = np.eye(4)
        plane[2, 3] = z
        image = resample_logits_to_grid(raw[channel:channel+1], affine,
                                        (*truth.shape[:2], 1), grid @ plane)[0, :, :, 0]
        lo, hi = np.percentile(image, [3, 97])
        ax.imshow(image.T, cmap='gray', origin='lower', vmin=lo, vmax=hi)
        for mask, color in [(truth, '#51d88a'), (pred, '#f46d65')]:
            values = mask[:, :, z]
            if values.any() and not values.all():
                ax.contour(values.T, levels=[.5], colors=[color], linewidths=.8)
        ax.set_title(f'{MODALITIES[channel]}  z={z}')
        ax.set_axis_off()
    fig.suptitle('Reference (green) / Prediction (red)')
    fig.savefig(destination, dpi=135, bbox_inches='tight')
    plt.close(fig)

def score_case(row, data, prediction, threshold, visual, hd95=True):
    logits, source = prediction
    truth, affines = native_case(data, row)
    scores = {'raw': {}, 'largest': {}}
    masks = []
    for channel, sequence in enumerate(MODALITIES):
        target = truth[sequence] == 1
        affine = affines[sequence]
        field = resample_logits_to_grid(logits[channel:channel+1], source, target.shape, affine)[0]
        raw = field >= threshold
        largest = largest_connected_component(raw)
        for variant, pred in [('raw', raw), ('largest', largest)]:
            tp = int(np.count_nonzero(pred & target))
            n_pred, n_target = int(pred.sum()), int(target.sum())
            metrics = dict(dice=(2 * tp + 1e-8) / (n_pred + n_target + 1e-8), tp=tp,
                           fp=n_pred-tp, fn=n_target-tp, empty_prediction=not n_pred,
                           empty_target=not n_target)
            metrics['hd95_mm'] = surface_hd95(pred, target, affine)['hd95_mm'] if hd95 else None
            scores[variant][sequence] = metrics
        masks.append((target, largest, affine))
    for values in scores.values():
        values['dice'] = float(np.mean([values[m]['dice'] for m in MODALITIES]))
    if visual is not None:
        plot_case(visual, read_case(row, data), masks)
    return scores

def summarize(records, variant):
    summary = {}
    for modality in (*MODALITIES, 'macro'):
        rows = []
        for record in records:
            values = record[variant]
            if modality in MODALITIES:
                rows.append(values[modality])
            else:
                hd = [values[m]['hd95_mm'] for m in MODALITIES]
                rows.append(dict(dice=values['dice'], hd95_mm=float(np.mean(hd))
                                 if all(v is not None for v in hd) else None))
        distances = [x['hd95_mm'] for x in rows if x['hd95_mm'] is not None]
        summary[modality] = dict(dice=float(np.mean([x['dice'] for x in rows])),
            hd95_mm=float(np.mean(distances)) if distances else None, hd95_valid=len(distances),
            n=len(rows), empty_predictions=sum(x.get('empty_prediction', False) for x in rows),
            empty_targets=sum(x.get('empty_target', False) for x in rows))
    return summary
