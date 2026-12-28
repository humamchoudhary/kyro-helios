import torch
import torch.nn as nn
import torch.nn.functional as F


class FFN(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.gate = nn.Linear(dim, hidden_dim, bias=False)
        self.up = nn.Linear(dim, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MoE(nn.Module):
    def __init__(self, num_experts, dim, hidden_dim, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.router = nn.Linear(dim, num_experts, bias=False)  # NEW
        self.w1 = nn.Parameter(torch.randn(num_experts, dim, hidden_dim) / dim**0.5)
        self.w2 = nn.Parameter(
            torch.randn(num_experts, hidden_dim, dim) / hidden_dim**0.5
        )

        self.shared = FFN(dim, hidden_dim)

    def forward(self, x):  # only x now
        B, T, D = x.shape
        x_flat = x.reshape(-1, D)

        # NEW: the router scores every expert, then we keep the best top_k
        probs = self.router(x_flat).softmax(-1)
        weights, chosen = probs.topk(self.top_k, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)  # sum to 1

        # group tokens by expert
        sorted_expert_ids, perm = torch.sort(chosen.reshape(-1))
        token_indices = perm // self.top_k
        x_sorted = x_flat[token_indices]
        w_sorted = weights.reshape(-1)[perm]

        counts = torch.bincount(sorted_expert_ids, minlength=self.num_experts)
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)

        # run all experts
        h = F.gelu(F.grouped_mm(x_sorted, self.w1, offs=offsets))
        expert_out = F.grouped_mm(h, self.w2, offs=offsets)

        # weight the results and add them back to each token
        out = torch.zeros_like(x_flat)
        out.index_add_(0, token_indices, expert_out * w_sorted[:, None])
        return out.view(B, T, D)
