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

        # Calculate expert outputs. Sort the (token, slot) pairs by expert once, so the
        # loop below needs a single GPU->CPU sync per layer instead of one per expert.
        z_flat = z.reshape(B * T, -1)
        output = torch.zeros_like(z_flat)

        flat_experts = indices.reshape(-1)  # [B*T*top_k]
        flat_weights = weights.reshape(-1)
        order = flat_experts.argsort()
        counts = torch.bincount(flat_experts, minlength=self.num_experts).tolist()

        for expert, slots in zip(self.experts, order.split(counts)):
            if slots.numel() == 0:
                continue

            tokens = slots // self.top_k
            expert_out = expert(z_flat[tokens])

            output.index_add_(
                0, tokens, (flat_weights[slots].unsqueeze(-1) * expert_out).to(output.dtype)
            )

        # Normalize before expansion
        output = self.norm(output.view(B, T, -1))

        # Expand
        return self.up_proj(output)
