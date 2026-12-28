import torch
import torch.nn as nn
import torch.nn.functional as F


class AttnRes(nn.Module):
    """Mixes all earlier outputs with learned weights (the AttnRes part)."""
    def __init__(self, dim):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(dim))   # zeros: starts as a plain average
        self.norm = nn.RMSNorm(dim, eps=1e-6)
 
    def forward(self, history):                       # list of (B, T, d)
        v = torch.stack(history)                      # (L, B, T, d)
        scores = self.norm(v) @ self.query            # (L, B, T): one score per earlier output
        weights = scores.softmax(dim=0)               # over depth, sums to 1
        return (weights.unsqueeze(-1) * v).sum(0)     # (B, T, d)
 
