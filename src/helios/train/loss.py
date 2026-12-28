"""Cross-entropy without materializing the full [tokens, vocab] logits.

With a ~152k vocab, a 4 x 512 micro-batch has 2048 x 151680 logits: 1.2 GB in
fp32, plus as much again for their gradient. Here the LM head and the loss run
on ``chunk_size`` tokens at a time. Each chunk is checkpointed, so backward
recomputes its logits instead of storing them. Peak extra memory is about
chunk_size x vocab x 10 bytes, at the cost of one extra LM-head matmul.
"""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _chunk_loss_sum(hidden, weight, targets):
    logits = F.linear(hidden, weight).float()
    return F.cross_entropy(logits, targets, reduction="sum")


def chunked_cross_entropy(hidden, weight, targets, chunk_size):
    """Mean cross-entropy of ``hidden @ weight.T`` against ``targets``.

    hidden [..., D], weight [V, D], targets [...]. chunk_size <= 0 disables chunking.
    """
    hidden = hidden.reshape(-1, hidden.size(-1))
    targets = targets.reshape(-1)
    n = targets.numel()

    if chunk_size <= 0 or chunk_size >= n:
        return _chunk_loss_sum(hidden, weight, targets) / n

    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, n, chunk_size):
        h, t = hidden[start : start + chunk_size], targets[start : start + chunk_size]
        if torch.is_grad_enabled():
            total = total + checkpoint(_chunk_loss_sum, h, weight, t, use_reentrant=False)
        else:
            total = total + _chunk_loss_sum(h, weight, t)

    return total / n
