"""Random fixed-length windows from a memory-mapped token file.

Batches are drawn from an RNG seeded with (seed, step, micro_step), so the data
order depends only on the step number. Resuming from a checkpoint gives exactly
the batches an uninterrupted run would have seen, with no sampler state to save.
"""

import json
from pathlib import Path

import numpy as np
import torch

from helios.data.prepare import META_FILE, TOKEN_DTYPE, TOKENS_FILE

EVAL_STREAM = 2**31 - 1  # RNG stream id reserved for the fixed eval batches


class TokenDataset:
    def __init__(self, split_dir, seq_len):
        path = Path(split_dir) / TOKENS_FILE
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run scripts/prepare_data.py first")

        # The token dtype (uint16 / uint32) is recorded in <processed_dir>/meta.json
        meta_path = path.parent.parent / META_FILE
        dtype = json.loads(meta_path.read_text()).get("dtype", TOKEN_DTYPE) if meta_path.exists() else TOKEN_DTYPE
        self.tokens = np.memmap(path, dtype=dtype, mode="r")
        self.seq_len = seq_len

        if len(self.tokens) <= seq_len + 1:
            raise ValueError(f"{path} has {len(self.tokens)} tokens, fewer than seq_len + 1 ({seq_len + 1})")

    def __len__(self):
        return len(self.tokens)

    def sample(self, batch_size, rng):
        """Return (inputs, targets), each int64 [batch_size, seq_len]; targets are inputs shifted by one."""
        starts = rng.integers(0, len(self.tokens) - self.seq_len - 1, size=batch_size)
        window = np.stack([self.tokens[s : s + self.seq_len + 1] for s in starts]).astype(np.int64)
        window = torch.from_numpy(window)
        return window[:, :-1], window[:, 1:]

    def train_batch(self, batch_size, seed, step, micro_step):
        return self.sample(batch_size, np.random.default_rng([seed, step, micro_step]))

    def eval_batches(self, batch_size, num_batches, seed):
        """The same fixed batches every call, so eval losses are comparable across steps."""
        rng = np.random.default_rng([seed, EVAL_STREAM])
        for _ in range(num_batches):
            yield self.sample(batch_size, rng)
