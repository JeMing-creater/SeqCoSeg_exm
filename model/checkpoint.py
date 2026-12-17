"""Migrate renamed module paths without changing checkpoint tensors."""

DECODER_RENAMES = (('head', 'unary_head'),)
LOCALIZATION_RENAMES = (('layers', 'heatmap_head'),)


def rename_module_paths(state_dict, renames, prefix=''):
    for old, new in renames:
        old_root, new_root = prefix + old, prefix + new
        for key in tuple(state_dict):
            if key.startswith(old_root + '.'):
                new_key = new_root + key[len(old_root):]
                if new_key in state_dict:
                    raise ValueError(f'Checkpoint contains both {key} and {new_key}')
                state_dict[new_key] = state_dict.pop(key)
        metadata = getattr(state_dict, '_metadata', {})
        for key in tuple(metadata):
            if key == old_root or key.startswith(old_root + '.'):
                metadata[new_root + key[len(old_root):]] = metadata.pop(key)
