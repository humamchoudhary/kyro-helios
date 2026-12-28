import torch
import torch.nn as nn
import torch.nn.functional as F
from fla.layers import KimiDeltaAttention as KDA

from helios.model.blocks.attn_res import AttnRes
from helios.model.blocks.moe import MoE
from helios.model.blocks.sdpa import SDPA


class Stage(nn.Module):
    def __init__(self, num_experts, dim, hidden_dim, i, top_k=2):
        super().__init__()

        self.moe = MoE(num_experts, dim, hidden_dim, top_k=2)
        self.i = i
        if i % 2 == 0:
            self.attn = SDPA(dim)
        else:
            self.attn = KDA(hidden_size=dim, head_dim=64, num_heads=dim // 64)
        self.norm1 = nn.RMSNorm(dim, eps=1e-6)
        self.norm2 = nn.RMSNorm(dim, eps=1e-6)

        # self.attn_res = AttnRes(dim)

    def forward(self, x):
        _x = torch.empty_like(x)
        _x.copy_(x)
        x = self.norm1(x)
        x = self.attn(x)
        if self.i % 2 != 0:
            x = x[0]

        x = x + _x
        _x.copy_(x)
        x = self.norm2(x)
        x = self.moe(x)
        x = x + _x
        return x

