"""Training objectives on shared and native grids."""
import numpy as np
import torch
from torch.nn import functional as F

from model.seqcoseg import train_forward
from model.layers import objective
from src.protocol import FEATURES, ROI
from src.spatial import physical_loss

def coverage_objective(scores, logits, labels, coverage):
    """Same coarse occupancy/LSCS loss, restricted to observed annotations."""
    observed=coverage.float()
    annotated_mass=F.avg_pool3d(observed,2)
    foreground_mass=F.avg_pool3d(labels.float()*observed,2)
    probability=logits.sigmoid()
    spatial=(2,3,4)
    intersection=(probability*foreground_mass).sum(spatial)
    denominator=(probability*annotated_mass+foreground_mass).sum(spatial)
    dice=1-(2*intersection+1)/(denominator+1)
    crossentropy=(F.softplus(logits)*annotated_mass-logits*foreground_mass).sum(spatial)
    annotated=annotated_mass.sum(spatial)
    present=(annotated>0).float()
    coarse=((dice+crossentropy/annotated.clamp_min(1))*present).sum()/present.sum().clamp_min(1)
    state=(4*labels[:,0]+2*labels[:,1]+labels[:,2]).long()
    complete=observed.amin(1,keepdim=True)
    target=F.avg_pool3d(F.one_hot(state,8).movedim(-1,1).float()*complete,2)
    log_probability=scores.log_softmax(1)
    bg,fg=target[:,:1],target[:,1:]
    nll=-.075*((bg*log_probability[:,:1]).sum()/bg.sum().clamp_min(1)
               +(fg*log_probability[:,1:]).sum()/fg.sum().clamp_min(1))
    return coarse,nll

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

def loss_parts(model,sample):
    features,raw,labels,coverage,native=sample
    with torch.autocast('cuda',dtype=torch.bfloat16):
        energies=model.energies(features,raw,'coupled_state')
        logits=model.marginal_logits(energies)
    coarse,nll=coverage_objective(energies,logits,labels,coverage)
    if not native:
        return coarse+nll,coarse,coarse.new_zeros(()),nll
    full=F.interpolate(logits,size=tuple(ROI),mode='trilinear',align_corners=False)
    losses=[]
    for channel,grid,target in native:
        prediction=F.grid_sample(full[:,channel:channel+1],grid,mode='bilinear',
                                 padding_mode='border',align_corners=False).flatten()
        probability=prediction.sigmoid()
        dice=1-(2*(probability*target).sum()+1)/((probability+target).sum()+1)
        losses.append(dice+F.binary_cross_entropy_with_logits(prediction,target))
    native_loss=torch.stack(losses).mean()
    return .5*(coarse+native_loss)+nll,coarse,native_loss,nll


def train_step(model, optimizer, sample, arm, state_loss_weight=.075):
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
        coarse, auxiliary = train_forward(model, features, raw, arm, target, state_loss_weight)
    full = F.interpolate(coarse, size=target.shape[2:], mode='trilinear', align_corners=False)
    loss = .5 * (objective(coarse, target) + physical_loss(full, points, 0)) + auxiliary
    if not torch.isfinite(loss).item():
        raise FloatingPointError('Nonfinite SeqCoSeg loss')
    loss.backward()
    optimizer.step()
    return loss.item()
