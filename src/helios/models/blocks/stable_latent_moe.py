import math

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
    def __init__(self, dim=256, latent_dim=128, hidden_dim=256, num_experts=8, top_k=2, capacity_factor=2.0):
        super().__init__()

        self.num_experts = num_experts
        self.top_k = top_k
        self.capacity_factor = capacity_factor

        # Latent compression
        self.down_proj = nn.Linear(dim, latent_dim)

        # Router
        self.router = nn.Linear(latent_dim, num_experts, bias=False)

        # Experts operate in latent space. All experts' SwiGLU weights are stacked
        # [E, in, out] so they run as one batched matmul instead of a Python loop.
        def weight(n_in, n_out):
            bound = 1 / math.sqrt(n_in)  # same init as nn.Linear
            return nn.Parameter(torch.empty(num_experts, n_in, n_out).uniform_(-bound, bound))

        def bias(n_in, n_out):
            bound = 1 / math.sqrt(n_in)
            p = nn.Parameter(torch.empty(num_experts, n_out).uniform_(-bound, bound))
            p._no_weight_decay = True  # 2-D, but still a bias
            return p

        self.w_gate, self.b_gate = weight(latent_dim, hidden_dim), bias(latent_dim, hidden_dim)
        self.w_up, self.b_up = weight(latent_dim, hidden_dim), bias(latent_dim, hidden_dim)
        self.w_down, self.b_down = weight(hidden_dim, latent_dim), bias(hidden_dim, latent_dim)

        # Always-on shared expert: absorbs common computation so routed experts
        # can specialize instead of re-learning the average token
        self.shared = LatentExpert(latent_dim, hidden_dim)

        # Stabilize aggregated expert output
        self.norm = RMSNorm(latent_dim)

        # Expand back to model dimension
        self.up_proj = nn.Linear(latent_dim, dim)

        # Load-balancing loss from the last forward (None before the first call)
        self.last_aux = None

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

        # Calculate expert outputs: dispatch every (token, k) slot into a fixed-size
        # [E, capacity, latent] buffer, run all experts with batched matmuls, gather back.
        # No GPU->CPU syncs. In training, slots past an expert's capacity are dropped
        # (output 0 for that slot; the token still gets the shared expert and the
        # residual path). Outside training the capacity is B*T (an expert can get each
        # token at most once), so nothing is dropped and a token's output never
        # depends on what else is in the batch.
        E, K = self.num_experts, self.top_k
        z_flat = z.reshape(B * T, -1)
        L = z_flat.size(-1)
        S = B * T * K
        if self.training:
            capacity = min(B * T, max(1, math.ceil(self.capacity_factor * S / E)))
        else:
            capacity = B * T

        flat_experts = indices.reshape(-1)  # [S]
        one_hot = F.one_hot(flat_experts, E)  # [S, E]

        # Switch-style load-balancing loss: E * sum(f_i * p_i). Equals ~1 when
        # slots are spread evenly over experts and grows toward E as the router
        # collapses. Computed in fp32; picked up by HybridTransformer.hidden_states.
        f = one_hot.float().mean(0)          # fraction of slots per expert [E]
        p = probs.float().mean(dim=(0, 1))   # mean router prob per expert  [E]
        self.last_aux = E * (f * p).sum()

        position = (one_hot.cumsum(0) * one_hot).sum(-1) - 1  # slot's position within its expert
        keep = position < capacity

        # Dropped slots all write to one extra dummy row, which is discarded
        dest = torch.where(keep, flat_experts * capacity + position, E * capacity)
        src = z_flat.repeat_interleave(K, dim=0)  # slot s belongs to token s // K
        buffer = z_flat.new_zeros(E * capacity + 1, L).index_copy(0, dest, src)
        h = buffer[:-1].view(E, capacity, L)

        gate = torch.baddbmm(self.b_gate.unsqueeze(1), h, self.w_gate)
        up = torch.baddbmm(self.b_up.unsqueeze(1), h, self.w_up)
        expert_out = torch.baddbmm(self.b_down.unsqueeze(1), F.silu(gate) * up, self.w_down)

        slot_out = expert_out.reshape(E * capacity, L)[dest.clamp(max=E * capacity - 1)]
        slot_weights = (weights.reshape(-1) * keep).unsqueeze(-1)
        output = (slot_out * slot_weights).view(B * T, K, L).sum(1).view(B, T, -1)

        # Add the shared expert's output, then normalize before expansion
        output = self.norm(output + self.shared(z))

        # Expand
        return self.up_proj(output)
