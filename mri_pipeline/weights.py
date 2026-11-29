# Brain MRI Pipeline - Copyright (c) 2026 Nazim Badache
# MIT License - https://github.com/i710M3D/brain-mri-pipeline

"""Load the original checkpoints of the three projects into the pipeline models."""
import warnings
import torch

# Keys from training-only modules that have no weights in the pipeline models.
_DROP_PREFIXES = ("loss_fn.",)


def _read(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Lightning .ckpt files store hyper-parameters as Python objects, which
        # weights_only refuses. Only use this on checkpoints you trained yourself.
        warnings.warn(f"{path}: falling back to weights_only=False (Lightning checkpoint)")
        return torch.load(path, map_location="cpu", weights_only=False)


def extract_state_dict(obj, strip_prefix=None):
    state = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
    if strip_prefix is None:
        # Checkpoints from mri_pipeline.training wrap the network as `self.model`.
        kept = [k for k in state if not k.startswith(_DROP_PREFIXES)]
        if kept and all(k.startswith("model.") for k in kept):
            strip_prefix = "model."
    out = {}
    for k, v in state.items():
        if k.startswith(_DROP_PREFIXES):
            continue
        if strip_prefix and k.startswith(strip_prefix):
            k = k[len(strip_prefix):]
        out[k] = v
    return out


def load_weights(model, path, strip_prefix=None):
    """Load `path` into `model` (strict). Handles raw state_dicts and Lightning checkpoints."""
    state = extract_state_dict(_read(path), strip_prefix)
    model.load_state_dict(state, strict=True)
    return model
