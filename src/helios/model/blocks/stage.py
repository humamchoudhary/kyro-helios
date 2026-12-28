import torch
import torch.nn as nn
from fla.layers import KimiDeltaAttention as KDA

from helios.model.blocks.moe import MoE
from helios.model.blocks.sdpa import SDPA
from helios.model.config import HeliosConfig


class Stage(nn.Module):
    """One stage: pre-norm attention (SDPA or KDA) + pre-norm MoE, each with a residual.

    Stage ``i`` uses SDPA when ``i % attention.sdpa_every == 0``, otherwise KDA.
    Every size comes from the model config.
    """

    def __init__(self, cfg: HeliosConfig, i):
        super().__init__()
        arch, moe, kda = cfg.architecture, cfg.moe, cfg.attention.kda
        dim = arch.dim

        self.moe = MoE(
            moe.num_experts,
            dim,
            moe.hidden_dim,
            moe.shared_hidden_dim,
            moe.shared_gate,
            top_k=moe.top_k,
        )
        self.i = i
        self.use_kda = i % cfg.attention.sdpa_every != 0
        if self.use_kda:
            self.attn = KDA(hidden_size=dim, head_dim=kda.head_dim, num_heads=cfg.kda_num_heads, mode=kda.mode)
        else:
            self.attn = SDPA(dim, eps=arch.norm_eps)
        self.norm1 = nn.RMSNorm(dim, eps=arch.norm_eps)
        self.norm2 = nn.RMSNorm(dim, eps=arch.norm_eps)

        # self.attn_res = AttnRes(dim)

    def forward(self, x):
        _x = torch.empty_like(x)
        _x.copy_(x)
        x = self.norm1(x)
        x = self.attn(x)
        if self.use_kda:  # fla returns (output, attentions, cache)
            x = x[0]

        x = x + _x
        _x.copy_(x)
        x = self.norm2(x)
        x = self.moe(x)
        x = x + _x
        return x
