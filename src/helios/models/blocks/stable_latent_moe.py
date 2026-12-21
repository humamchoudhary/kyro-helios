import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class LatentExpert(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()

        self.gate = nn.Linear(dim, hidden_dim)
        self.up = nn.Linear(dim, hidden_dim)
        self.down = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class StableLatentMoE(nn.Module):
    def __init__(self, dim=256, latent_dim=128, hidden_dim=256, num_experts=8, top_k=2):
        super().__init__()

        self.num_experts = num_experts
        self.top_k = top_k

        # Latent compression
        self.down_proj = nn.Linear(dim, latent_dim)

        # Router
        self.router = nn.Linear(latent_dim, num_experts, bias=False)

        # Experts operate in latent space
        self.experts = nn.ModuleList(
            [LatentExpert(latent_dim, hidden_dim) for _ in range(num_experts)]
        )

        # Stabilize aggregated expert output
        self.norm = RMSNorm(latent_dim)

        # Expand back to model dimension
        self.up_proj = nn.Linear(latent_dim, dim)

    def forward(self, x):

        B, T, D = x.shape

        # Compress
        z = self.down_proj(x)

        # Routing probabilities
        scores = self.router(z)
        probs = F.softmax(scores, dim=-1)

        # Select top-k experts
        weights, indices = torch.topk(probs, self.top_k, dim=-1)

        weights = weights / weights.sum(dim=-1, keepdim=True)

        # Calculate expert outputs
        output = torch.zeros_like(z)

        for i, expert in enumerate(self.experts):
            # Find tokens assigned to this expert
            token_indices = (indices == i).nonzero(as_tuple=True)

            if token_indices[0].numel() == 0:
                continue

            b, t, k = token_indices

            selected = z[b, t]
            expert_out = expert(selected)

            routing_weights = weights[b, t, k]

            output[b, t] += routing_weights.unsqueeze(-1) * expert_out

        # Normalize before expansion
        output = self.norm(output)

        # Expand
        return self.up_proj(output)
