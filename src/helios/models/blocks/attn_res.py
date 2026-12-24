"""Block Attention Residuals (AttnRes, Kimi Team 2026, arXiv:2603.15031).

Instead of ``x = x + f(norm(x))``, every sublayer picks its input with a softmax
over depth:

    h_l = sum_i softmax_i(w_l . rmsnorm(v_i)) * v_i

Block AttnRes: the sources v_i are not every earlier sublayer output (that costs
O(L^2) memory traffic) but one summary per finished block (here: per stage, the
sum of its sublayer outputs), the embedding, and the running sum of the current
stage so far. So each mix sees at most n_stages + 2 sources, however deep the
model gets.

The residual state is a pair of lists, ``outs`` (raw v_i) and ``keys``
(v_i scaled to unit RMS). Each summary is normalized once when it is produced,
and each mixer's RMSNorm weight is folded into its query, since
q . (w * n(v)) = (q * w) . n(v). The mix runs under activation checkpointing,
so backward keeps only the sources and not a stacked copy per sublayer.
"""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


def rms_unit(x, eps=1e-6):
    """RMS-normalize the last dimension with no learned weight (computed in fp32)."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def _mix(query, n, *tensors):
    outs, keys = tensors[:n], tensors[n:]

    # Sources can be fp32 (the embedding) or bf16 (sublayer outputs under autocast).
    # Mix in the embedding's dtype so the residual path keeps full precision.
    dtype = outs[0].dtype

    # Already in the embedding's dtype: ResSublayer casts each output once on append
    V = torch.stack(outs)  # [N, B, T, D]
    K = torch.stack(keys)  # [N, B, T, D]

    logits = torch.einsum("d,nbtd->nbt", query.to(dtype), K)
    weights = logits.float().softmax(dim=0).to(dtype)

    return torch.einsum("nbt,nbtd->btd", weights, V)


class DepthMixer(nn.Module):
    """Softmax attention over depth, driven by one learned pseudo-query."""

    def __init__(self, dim, use_checkpoint=True):
        super().__init__()

        # Zero query gives uniform weights, so training starts from a plain average
        self.query = nn.Parameter(torch.zeros(dim))

        # This mixer's key-RMSNorm weight, folded into the query
        self.norm_weight = nn.Parameter(torch.ones(dim))

        self.query._no_weight_decay = True
        self.norm_weight._no_weight_decay = True

        self.use_checkpoint = use_checkpoint

    def depth_weights(self, keys):
        """Mixing weights over sources, [N, B, T]. For inspection and tests."""
        K = torch.stack([k.float() for k in keys])
        q = (self.query * self.norm_weight).float()
        return torch.einsum("d,nbtd->nbt", q, K).softmax(dim=0)

    def forward(self, outs, keys):
        q = self.query * self.norm_weight

        if self.use_checkpoint and torch.is_grad_enabled():
            return checkpoint(_mix, q, len(outs), *outs, *keys, use_reentrant=False)

        return _mix(q, len(outs), *outs, *keys)


class ResSublayer(nn.Module):
    """Depth mix, then PreNorm, then fn. Adds fn's output to the stage's running sum.

    ``fn`` is any plain ``f(x) -> y`` module (attention or MoE). It never sees
    the residual state. ``checkpoint_fn`` recomputes norm + fn in backward
    instead of storing their activations.
    """

    def __init__(self, dim, fn, use_checkpoint=True, checkpoint_fn=False):
        super().__init__()

        self.mixer = DepthMixer(dim, use_checkpoint=use_checkpoint)
        self.norm = nn.RMSNorm(dim)
        self.fn = fn
        self.checkpoint_fn = checkpoint_fn

    def _norm_fn(self, h):
        return self.fn(self.norm(h))

    def forward(self, outs, keys, partial=None):
        """``outs``/``keys``: finished block summaries. ``partial``: this stage's sum so far (None at stage start)."""
        if partial is None:
            h = self.mixer(outs, keys)
        else:
            h = self.mixer(outs + [partial], keys + [rms_unit(partial)])

        if self.checkpoint_fn and torch.is_grad_enabled():
            y = checkpoint(self._norm_fn, h, use_reentrant=False)
        else:
            y = self._norm_fn(h)

        # Keep the residual path in the embedding's dtype
        y = y.to(outs[0].dtype)
        return y if partial is None else partial + y
