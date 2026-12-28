"""A trained Helios checkpoint loaded for text completion.

The architecture and tokenizer come from the checkpoint's own model_config.yaml.
Weights are read straight into a meta-device model in the requested dtype, so
CPU RAM peaks at about one copy of the model in that dtype. With offload on
(``offload.enabled`` in the model config, or ``offload=True``) only the
embedding, final norm and LM head live on the GPU; ``Helios.forward`` streams
the stages in, ``prefetch_stages`` ahead.
"""

import contextlib
import logging
from pathlib import Path

import torch

from helios.data.tokenizer import check_vocab, eos_token_id, load_tokenizer
from helios.inference.generate import generate
from helios.model.config import HeliosConfig
from helios.model.weights import MODEL_FILE, build_from_weights
from helios.train.checkpoint import (
    LATEST_FILE,
    MODEL_CONFIG_FILE,
    TRAIN_CONFIG_FILE,
    read_info,
    resolve_checkpoint,
)
from helios.utils.config import read_yaml, resolve_path

log = logging.getLogger(__name__)

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


# Checkpoint lookup


def newest_run(checkpoint_root):
    """Run folder under ``checkpoint_root`` whose latest checkpoint was written most recently."""
    root = Path(checkpoint_root)
    runs = [p for p in root.iterdir() if p.is_dir() and (p / LATEST_FILE).exists()] if root.exists() else []
    if not runs:
        raise FileNotFoundError(f"no training runs with checkpoints under {root}; pass --checkpoint")
    return max(runs, key=lambda p: (p / LATEST_FILE).stat().st_mtime)


def find_checkpoint(path=None, best=False, checkpoint_root="artifacts/checkpoints"):
    """``path`` (checkpoint / run folder / file / exported model) or the newest run's latest (or best/)."""
    path = resolve_path(path) if path is not None else newest_run(resolve_path(checkpoint_root))

    if best:
        run_dir = path if (path / "best").exists() else path.parent
        if not (run_dir / "best").exists():
            raise FileNotFoundError(f"no best/ checkpoint in {path} or {path.parent}")
        path = run_dir / "best"

    return resolve_checkpoint(path, require_state=False)


# Engine


class HeliosEngine:
    def __init__(self, ckpt_dir, device="cuda", dtype="bf16", offload=None, prefetch_stages=None):
        self.ckpt_dir = Path(ckpt_dir)
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("inference needs CUDA: the KDA layers use flash-linear-attention's CUDA kernels")

        try:
            self.model_config = HeliosConfig.from_dict(read_yaml(self.ckpt_dir / MODEL_CONFIG_FILE))
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(
                f"{self.ckpt_dir} was not written by this Helios version (its model_config.yaml does not load: {e})"
            ) from None
        cfg = self.model_config

        self.tokenizer = load_tokenizer(cfg.tokenizer)
        self.eos_id = eos_token_id(self.tokenizer, cfg.tokenizer)
        check_vocab(self.tokenizer, cfg)

        self.offload = cfg.offload.enabled if offload is None else offload
        prefetch = cfg.offload.prefetch_stages if prefetch_stages is None else prefetch_stages
        self.dtype = DTYPES[dtype]

        self.model = build_from_weights(cfg, self.ckpt_dir / MODEL_FILE, dtype=self.dtype)
        self.model.place(self.device, self.offload, prefetch)
        self.model.eval()

        self.info = read_info(self.ckpt_dir)
        self.train_seq_len = self.info.get("seq_len")
        train_cfg = self.ckpt_dir / TRAIN_CONFIG_FILE
        if self.train_seq_len is None and train_cfg.exists():
            self.train_seq_len = read_yaml(train_cfg).get("data", {}).get("seq_len")

    def autocast(self):
        # Weights already have the target dtype; fp32 runs the matmuls in bf16 like training did
        if self.dtype == torch.float32:
            return torch.autocast(self.device.type, dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def complete(self, prompt, max_new_tokens=100, temperature=0.8, top_k=50, top_p=None, seed=None, stream=None):
        """Return the generated continuation of ``prompt`` (without the prompt).

        ``stream(text)`` receives each new piece of text as it is generated.
        """
        ids = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        if ids.size(1) == 0:
            raise ValueError("prompt is empty after tokenization")

        if self.train_seq_len and ids.size(1) + max_new_tokens > self.train_seq_len:
            log.warning(
                "prompt (%d tokens) + max_new_tokens (%d) exceeds the training sequence length (%d); "
                "quality may drop past that point",
                ids.size(1), max_new_tokens, self.train_seq_len,
            )

        generator = torch.Generator(self.device).manual_seed(seed) if seed is not None else None

        generated = []
        printed = ""

        def on_token(token):
            nonlocal printed
            generated.append(token)
            if stream is None:
                return
            text = self.tokenizer.decode(generated, skip_special_tokens=True)
            # Hold back incomplete multi-byte characters until the next token completes them
            if text.endswith("\ufffd"):
                return
            stream(text[len(printed):])
            printed = text

        generate(
            self.model,
            ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=self.eos_id,
            valid_vocab_size=len(self.tokenizer),
            generator=generator,
            autocast=self.autocast,
            on_token=on_token,
        )

        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        if stream is not None and len(text) > len(printed):
            stream(text[len(printed):])
        return text
