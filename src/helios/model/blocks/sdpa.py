import torch
import torch.nn as nn
import torch.nn.functional as F


class SDPA(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.q, self.k, self.v = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.normQ = nn.RMSNorm(d, eps=eps)
        self.normK = nn.RMSNorm(d, eps=eps)
        self.normX = nn.RMSNorm(d, eps=eps)

    def forward(self, x):  # x: (B, T, d)
        Q, K, X = self.normQ(x), self.normK(x), torch.sigmoid(self.normX(x))
        x = F.scaled_dot_product_attention(
            self.q(Q), self.k(K), self.v(x), is_causal=True
        )
        x = x * X
        return x
