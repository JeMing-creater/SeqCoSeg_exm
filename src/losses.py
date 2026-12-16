"""Training objectives on shared and native grids."""
import numpy as np
import torch
from torch.nn import functional as F

from model.seqcoseg import DEFAULT_LAMBDA_CO, forward_with_lscs
from model.layers import objective
from src.protocol import FEATURES, ROI
from src.spatial import physical_loss

def coverage_objective(joint_state_scores, lesion_logits, labels, coverage):
    """Compute the common-grid and weighted LSCS losses within FS annotation coverage."""
    observed = coverage.float()
    annotated_mass = F.avg_pool3d(observed, 2)
    foreground_mass = F.avg_pool3d(labels.float() * observed, 2)
    probability = lesion_logits.sigmoid()
    spatial = (2, 3, 4)
    intersection = (probability * foreground_mass).sum(spatial)
    denominator = (probability * annotated_mass + foreground_mass).sum(spatial)
    dice = 1 - (2 * intersection + 1) / (denominator + 1)
    crossentropy = (F.softplus(lesion_logits) * annotated_mass - lesion_logits * foreground_mass).sum(spatial)
    annotated = annotated_mass.sum(spatial)
    present = (annotated > 0).float()
    grid_loss = ((dice + crossentropy / annotated.clamp_min(1)) * present).sum() / present.sum().clamp_min(1)

    state_index = (4 * labels[:, 0] + 2 * labels[:, 1] + labels[:, 2]).long()
    complete = observed.amin(1, keepdim=True)
    local_state_frequencies = F.avg_pool3d(
        F.one_hot(state_index, 8).movedim(-1, 1).float() * complete, 2)
    log_probability = joint_state_scores.log_softmax(1)
    background, foreground = local_state_frequencies[:, :1], local_state_frequencies[:, 1:]
    weighted_cooccurrence_loss = -DEFAULT_LAMBDA_CO * (
        (background * log_probability[:, :1]).sum() / background.sum().clamp_min(1)
        + (foreground * log_probability[:, 1:]).sum() / foreground.sum().clamp_min(1))
    return grid_loss, weighted_cooccurrence_loss


def read_window(path, training):
    with np.load(path,allow_pickle=False) as item:
        features=[item[key] for key in FEATURES]
        raw=item['raw']
        if not training:
            return features,raw,item['affine']
        points=[(item[f'grid_{i}'],item[f'label_{i}']) for i in range(3)]
        return features,raw,item['target'],item['valid'],points

def gpu_sample(record,flipped):
    features,raw,labels,coverage,points=record
    features=[torch.from_numpy(x).cuda() for x in features]
    raw=torch.from_numpy(raw).cuda()
    labels=torch.from_numpy(labels).cuda()[None]
    coverage=torch.from_numpy(coverage).cuda()[None]
    native=[]
    for i,(grid,target) in enumerate(points):
        if not len(grid):
            continue
        locations=torch.from_numpy(grid).cuda()[None,:,None,None,:]
        if flipped:
            locations[...,2].neg_()
        native.append((i,locations,torch.from_numpy(target).cuda().float()))
    if flipped:
        features=[x.flip((-3,)) for x in features]
        raw=raw.flip((-3,));labels=labels.flip((-3,));coverage=coverage.flip((-3,))
    return features,raw,labels,coverage,native

def loss_parts(model, sample):
    features, raw, labels, coverage, native = sample
    with torch.autocast('cuda', dtype=torch.bfloat16):
        joint_state_scores = model.joint_state_scores(features, raw, 'coupled_state')
        lesion_logits = model.decode_lesion_logits(joint_state_scores)
    grid_loss, weighted_cooccurrence_loss = coverage_objective(
        joint_state_scores, lesion_logits, labels, coverage)
    if not native:
        total_loss = grid_loss + weighted_cooccurrence_loss
        return total_loss, grid_loss, grid_loss.new_zeros(()), weighted_cooccurrence_loss
    window_logits = F.interpolate(lesion_logits, size=tuple(ROI), mode='trilinear', align_corners=False)
    losses = []
    for channel, grid, target in native:
        prediction = F.grid_sample(window_logits[:, channel:channel+1], grid, mode='bilinear',
                                   padding_mode='border', align_corners=False).flatten()
        probability = prediction.sigmoid()
        dice = 1 - (2 * (probability * target).sum() + 1) / ((probability + target).sum() + 1)
        losses.append(dice + F.binary_cross_entropy_with_logits(prediction, target))
    native_loss = torch.stack(losses).mean()
    total_loss = .5 * (grid_loss + native_loss) + weighted_cooccurrence_loss
    return total_loss, grid_loss, native_loss, weighted_cooccurrence_loss


def train_step(model, optimizer, sample, arm, state_loss_weight=DEFAULT_LAMBDA_CO):
    features, raw, labels, points, flipped = sample
    device = next(model.parameters()).device
    features = [torch.as_tensor(x).to(device) for x in features]
    raw = torch.as_tensor(raw).to(device)
    if flipped:
        features = [x.flip((-3,)) for x in features]
        raw = raw.flip((-3,))
    target = torch.from_numpy(labels)[None].to(device)
    points = [(torch.from_numpy(g).to(device)[None, :, None, None, :],
               torch.from_numpy(y).to(device).float()[None]) for g, y in points]
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        lesion_logits, weighted_cooccurrence_loss = forward_with_lscs(
            model, features, raw, arm, target, lambda_co=state_loss_weight)
    window_logits = F.interpolate(lesion_logits, size=target.shape[2:],
                                  mode='trilinear', align_corners=False)
    grid_loss = objective(lesion_logits, target)
    native_loss = physical_loss(window_logits, points, 0)
    loss = .5 * (grid_loss + native_loss) + weighted_cooccurrence_loss
    if not torch.isfinite(loss).item():
        raise FloatingPointError('Nonfinite SeqCoSeg loss')
    loss.backward()
    optimizer.step()
    return loss.item()
