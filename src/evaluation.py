"""Run the fixed SeqCoSeg validation and test protocol."""
import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import torch

from model.seqcoseg import SequenceState
from src.io import atomic_json, file_sha256
from src.metrics import score_case, summarize
from src.protocol import MODALITIES


def evaluate(model, cache, rows, data, *, hd95=True, visual_dir=None, visuals=0):
    model.eval()
    records, pending = [], []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, row in enumerate(rows, 1):
            visual = None
            if i <= visuals:
                visual_dir.mkdir(parents=True, exist_ok=True)
                visual = visual_dir / f'{row["sample_id"]}.png'
            prediction = cache.predict(model, row)
            task = pool.submit(score_case, row, data, prediction, 0., visual, hd95)
            pending.append((row['sample_id'], task))
            if len(pending) == 3:
                sample, task = pending.pop(0)
                records.append(dict(sample_id=sample, **task.result()))
            if i == 1 or i % 32 == 0 or i == len(rows):
                print(f'{row["split"]}: {i}/{len(rows)}', flush=True)
        records.extend(dict(sample_id=sample, **task.result()) for sample, task in pending)
    return dict(cases=len(records), records=records,
                metrics={key: summarize(records, key) for key in ('raw', 'largest')})


def load_checkpoint(checkpoint, run, expected_sha):
    if run is not None:
        receipt = json.loads((run / 'selection.json').read_text())
        if receipt['smoke']:
            raise ValueError('For explicit evaluation of a smoke checkpoint, use --checkpoint.')
        path = Path(receipt['checkpoint'])
        if path.name != str(path):
            raise ValueError('Run checkpoint must be a local filename')
        checkpoint, expected_sha = run / path, receipt['checkpoint_sha256']
    digest = file_sha256(checkpoint)
    if expected_sha and digest != expected_sha:
        raise ValueError(f'Checkpoint SHA-256 mismatch: {checkpoint}')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = SequenceState().cuda().eval()
    model.load_state_dict(state['state_dict'], strict=True)
    return model, dict(checkpoint=str(checkpoint), checkpoint_sha256=digest,
                       epoch=state.get('epoch'))


def write_results(out, result):
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / 'metrics.json', result)
    rows = []
    for record in result['records']:
        for variant in ('raw', 'largest'):
            for sequence in MODALITIES:
                rows.append(dict(sample_id=record['sample_id'], policy=variant, sequence=sequence,
                                 **record[variant][sequence]))
    with (out / 'per_case.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    macro = result['metrics']['largest']['macro']
    print(f'{out}: LCC Dice {100*macro["dice"]:.4f}%, HD95 {macro["hd95_mm"]} mm', flush=True)
