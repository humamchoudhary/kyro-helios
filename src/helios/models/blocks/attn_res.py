"""Full Attention Residuals (AttnRes, Kimi Team 2026, arXiv:2603.15031).

Instead of ``x = x + f(norm(x))``, every sublayer picks its input with a softmax
over depth across all earlier outputs (the embedding plus each sublayer output):

    h_l = sum_i softmax_i(w_l . rmsnorm(v_i)) * v_i

The residual state is a pair of lists, ``outs`` (raw v_i) and ``keys``
(v_i scaled to unit RMS). Each output is normalized once when it is produced,
and each mixer's RMSNorm weight is folded into its query, since
q . (w * n(v)) = (q * w) . n(v). The mix runs under activation checkpointing,
so backward only keeps ``outs`` and ``keys`` (which stay alive anyway) and not
a stacked copy per sublayer. Without that, activation memory grows as O(L^2).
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
    """Depth mix, then PreNorm, then fn. Appends fn's output to the residual state.

    ``fn`` is any plain ``f(x) -> y`` module (attention or MoE). It never sees
    the residual state.
    """

    def __init__(self, dim, fn, use_checkpoint=True):
        super().__init__()

        self.mixer = DepthMixer(dim, use_checkpoint=use_checkpoint)
        self.norm = nn.RMSNorm(dim)
        self.fn = fn

    def forward(self, outs, keys):
        h = self.mixer(outs, keys)

        y = self.fn(self.norm(h))

        # Cast once here so the depth mix never re-casts earlier outputs
        y = y.to(outs[0].dtype)
        outs.append(y)
        keys.append(rms_unit(y))

        return outs, keys
