"""Train a fresh SeqCoSeg decoder with the finalized dataset-specific schedule."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import fcntl
import json

import numpy as np
import torch

from model.seqcoseg import SequenceState
from src.evaluation import evaluate
from src.io import atomic_json, file_sha256
from src.losses import gpu_sample, loss_parts, train_step
from src.protocol import ARM, TRAIN


def save_checkpoint(path, state):
    temp = path.with_suffix('.partial')
    torch.save(state, temp)
    temp.replace(path)


def fit(data, cache, out, *, seed, smoke, resume):
    dataset = data['dataset']
    foshan = dataset == 'foshan'
    recipe = TRAIN[dataset]
    epochs = 1 if smoke else recipe['epochs']
    limit = (2 if foshan else 1) if smoke else None
    train, val = (data['splits'][key][:limit] for key in ('train', 'val'))
    cache.check(train, training=True)
    cache.check(val)
    identity = dict(dataset=dataset, seed=seed, smoke=smoke, epochs=epochs,
                    manifest_sha256=data['manifest_sha256'],
                    feature_cache=str(cache.root.resolve()),
                    fs_extra=str(cache.fs_extra.resolve()) if cache.fs_extra else None)
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        selection = out / 'selection.json'
        if selection.exists():
            previous = json.loads(selection.read_text())
            if previous['identity'] != identity:
                raise ValueError('Completed run has a different configuration')
            if file_sha256(out / previous['checkpoint']) != previous['checkpoint_sha256']:
                raise ValueError('Completed run checkpoint has changed')
            print(f'Completed selection: {selection}')
            return
        run_epochs(data, cache, out, identity, recipe, train, val, resume)


def run_epochs(data, cache, out, identity, recipe, train, val, resume):
    foshan = identity['dataset'] == 'foshan'
    seed, epochs, smoke = (identity[key] for key in ('seed', 'epochs', 'smoke'))
    torch.manual_seed(seed)
    model = SequenceState().cuda()
    ema = deepcopy(model).requires_grad_(False) if foshan else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe['lr'],
                                  weight_decay=recipe['weight_decay'], **({'fused': True} if foshan else {}))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=recipe['min_lr'])
    rng = np.random.default_rng(seed)
    latest = out / 'latest_train.pt'
    history, best = [], (-1., 0)
    if latest.exists() != resume:
        raise ValueError('Use --resume for an existing training checkpoint or a fresh --output.')
    if resume:
        state = torch.load(latest, map_location='cpu', weights_only=False)
        if state['identity'] != identity:
            raise ValueError('Resume configuration differs from the saved run')
        model.load_state_dict(state['state_dict'], strict=True)
        if ema is not None:
            ema.load_state_dict(state['ema'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        history, best = state['history'], tuple(state['best'])
        rng.bit_generator.state = state['rng']
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state(state['cuda_rng'])

    with ThreadPoolExecutor(max_workers=3) as pool:
        for epoch in range(len(history) + 1, epochs + 1):
            model.train()
            epoch_rng = np.random.default_rng(seed + epoch) if foshan else rng
            order = epoch_rng.permutation(len(train))
            windows = (epoch_rng.choice(5, len(train), p=recipe['window_probabilities'])
                       if foshan else (epoch - 1 + np.arange(len(train))) % 3)
            flips = epoch_rng.random(len(train)) < .5
            if foshan:
                decay = min(recipe['ema'], 1. - 1. / (1 + (epoch - 1) * len(train) + 40))

            def submit(position):
                index = order[position]
                return pool.submit(cache.read, train[index], windows[index], True, flips[index])

            pending = [submit(i) for i in range(min(4, len(train)))]
            losses = []
            for i, index in enumerate(order):
                sample = pending.pop(0).result()
                if i + 4 < len(train):
                    pending.append(submit(i + 4))
                if foshan:
                    optimizer.zero_grad(set_to_none=True)
                    parts = loss_parts(model, gpu_sample(sample, flips[index]))
                    if not all(bool(torch.isfinite(part)) for part in parts):
                        raise FloatingPointError('Nonfinite FS-NPC training loss')
                    parts[0].backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
                    optimizer.step()
                    with torch.no_grad():
                        torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1. - decay)
                    loss = float(parts[0].detach())
                else:
                    loss = train_step(model, optimizer, sample, ARM)
                losses.append(loss)
                if i == 0 or (i + 1) % 64 == 0 or i + 1 == len(train):
                    print(f'epoch {epoch}/{epochs} step {i + 1}/{len(train)} loss {loss:.6f}', flush=True)

            entry = dict(epoch=epoch, train_loss=float(np.mean(losses)), cases=len(losses))
            if epoch == epochs or epoch % recipe['validation_interval'] == 0 or (epoch == 1 and not foshan):
                current = ema if foshan else model
                result = evaluate(current, cache, val, data, hd95=not foshan and epoch == epochs)
                atomic_json(out / f'validation_epoch{epoch:03d}.json', result)
                entry['validation'] = result['metrics']
                score = result['metrics']['largest']['macro']['dice']
                if score > best[0]:
                    best = (score, epoch)
                    save_checkpoint(out / 'best.pt', dict(state_dict=current.state_dict(), epoch=epoch, score=score))
                print(f'epoch {epoch} validation LCC Dice {100*score:.4f}%', flush=True)
            scheduler.step()
            history.append(entry)
            save_checkpoint(latest, dict(identity=identity, state_dict=model.state_dict(),
                ema=ema.state_dict() if foshan else None, optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(), history=history, best=best, rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()))
            atomic_json(out / 'history.json', history)
    if foshan:
        selected, epoch, policy = out / 'best.pt', best[1], 'best_ema_validation_lcc_dice'
    else:
        selected, epoch, policy = out / 'locked.pt', epochs, 'fixed_epoch'
        save_checkpoint(selected, dict(state_dict=model.state_dict(), epoch=epoch, arm=ARM))
    atomic_json(out / 'selection.json', dict(identity=identity, smoke=smoke, checkpoint=selected.name,
                epoch=epoch, policy=policy, checkpoint_sha256=file_sha256(selected)))
