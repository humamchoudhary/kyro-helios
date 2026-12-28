"""Helios weights <-> safetensors.

The LM head shares its matrix with the token embedding when
``architecture.tie_embeddings`` is on. safetensors refuses tensors that share
memory, so only ``embed.weight`` is written and the tie is restored on load.
"""

from itertools import chain
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

MODEL_FILE = "model.safetensors"
TIED_KEYS = ("head.weight",)


def _tied(model):
    return model.config.architecture.tie_embeddings


def save_weights(model, path):
    """Write every weight of ``model`` (on any devices) to ``path`` on the CPU."""
    state_dict = {k: v.detach().to("cpu").contiguous() for k, v in model.state_dict().items()}
    if _tied(model):
        for key in TIED_KEYS:
            state_dict.pop(key, None)
    save_file(state_dict, str(path), metadata={"format": "pt"})


def load_weights(model, path, dtype=None, assign=False):
    """Load a file written by ``save_weights`` into ``model``.

    ``dtype``  cast floating-point tensors one at a time while reading, so peak
               RAM is the model in ``dtype`` plus a single tensor.
    ``assign`` replace the module's tensors instead of copying into them (use for
               a model built on the meta device). Parameters end up on the CPU.
    """
    state_dict = {}
    with safe_open(str(Path(path)), framework="pt", device="cpu") as f:
        for key in f.keys():
            tensor = f.get_tensor(key)
            if dtype is not None and tensor.is_floating_point():
                tensor = tensor.to(dtype)
            state_dict[key] = tensor

    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=assign)
    allowed_missing = set(TIED_KEYS) if _tied(model) else set()
    missing = [k for k in missing if k not in allowed_missing]
    if missing or unexpected:
        raise RuntimeError(
            f"weights in {path} do not match the model: missing {missing[:8]}, unexpected {unexpected[:8]}"
        )

    model.tie_weights()

    if assign:
        still_meta = [n for n, t in chain(model.named_parameters(), model.named_buffers()) if t.is_meta]
        if still_meta:
            raise RuntimeError(f"tensors not found in {path}: {still_meta[:8]}")
    return model


def build_from_weights(cfg, path, dtype=torch.bfloat16):
    """Build Helios on the meta device (no init, no RAM) and fill it from ``path``.

    All weights end up on the CPU in ``dtype``; call ``model.place(...)`` next.
    """
    from helios.model.model import Helios

    with torch.device("meta"):
        model = Helios(cfg, device="meta", offload=False)
    return load_weights(model, path, dtype=dtype, assign=True)
