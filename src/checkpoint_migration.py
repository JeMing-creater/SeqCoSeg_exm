"""Export an archived SeqCoSeg inference checkpoint with the current parameter names."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from model.checkpoint import DECODER_RENAMES, LOCALIZATION_RENAMES, rename_module_paths
from model.locator import LesionLocalizationHead
from model.seqcoseg import SequenceState


def migrate_checkpoint(source, destination, kind):
    model, renames = {
        'decoder': (SequenceState, DECODER_RENAMES),
        'localization': (LesionLocalizationHead, LOCALIZATION_RENAMES),
    }[kind]
    checkpoint = torch.load(source, map_location='cpu', weights_only=True)
    rename_module_paths(checkpoint['state_dict'], renames)
    model().load_state_dict(checkpoint['state_dict'], strict=True)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix='.partial') as stream:
        torch.save(checkpoint, stream)
        stream.flush()
        destination.hardlink_to(stream.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=('decoder', 'localization'), required=True)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    migrate_checkpoint(args.source, args.destination, args.kind)


if __name__ == '__main__':
    main()
